import inspect
import os
import traceback
from functools import wraps
from threading import RLock
from uuid import uuid4
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import soundfile as sf
import torch
import torchaudio
from pydub import AudioSegment

from voicegit_core import (
    normalize_audio,
    parse_time_range,
    parse_timestamp_seconds,
    segment_signature,
    segment_is_current,
    write_segment_metadata,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
SEGMENTS_DIR = OUTPUT_DIR / "segments"
REF_CACHE_DIR = OUTPUT_DIR / "prepared_refs"

for directory in (OUTPUT_DIR, SEGMENTS_DIR, REF_CACHE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

MAX_SEGMENTS = 10

MOOD_CHOICES = [
    "1) Confident & Energetic",
    "2) Calm & Conversational",
    "3) Curious / Questioning",
]

DELIVERY_PRESETS: Dict[str, Dict[str, object]] = {
    "Custom / Manual": {
        "note": "Custom pacing and emotion settings.",
        "exaggeration": None,
        "cfg_weight": None,
    },
    "Confident": {
        "note": "Confident, authoritative hook energy with crisp articulation.",
        "exaggeration": 0.70,
        "cfg_weight": 0.45,
    },
    "Smiling/Warm": {
        "note": "Warm, friendly, smiling conversational tone.",
        "exaggeration": 0.50,
        "cfg_weight": 0.50,
    },
    "Emphasized": {
        "note": "Strong emphasis on key words and dramatic pauses.",
        "exaggeration": 0.80,
        "cfg_weight": 0.35,
    },
    "Curious": {
        "note": "Inquisitive, intrigued tone with rising inflection.",
        "exaggeration": 0.65,
        "cfg_weight": 0.40,
    },
    "Fast-paced": {
        "note": "Brisk, energetic storytelling tempo without rushing clarity.",
        "exaggeration": 0.55,
        "cfg_weight": 0.60,
    },
}

DEFAULT_SEGMENTS: List[Dict[str, object]] = [
    {
        "time_range": "00:00–00:08.2",
        "text": "क्या आप जानते हैं कि अठारह सौ उनचास में सिर्फ एक छोटी सी discovery ने पूरी दुनिया की economy बदल दी थी?",
        "mood": "1) Confident & Energetic",
        "style_preset": "Confident",
        "style_note": "Strong opening hook; punch clearly on 'अठारह सौ उनचास' and 'economy'.",
        "exaggeration": 0.70,
        "cfg_weight": 0.45,
        "pause": 0.4,
    },
    {
        "time_range": "00:08.2–00:15.0",
        "text": "सुनने में ये किसी movie का plot लगता है, लेकिन ये hundred percent real history है।",
        "mood": "2) Calm & Conversational",
        "style_preset": "Smiling/Warm",
        "style_note": "Relatable, grounded conversational bridge right after the hook.",
        "exaggeration": 0.50,
        "cfg_weight": 0.50,
        "pause": 0.3,
    },
    {
        "time_range": "00:15.0–00:23.5",
        "text": "सोचिए, जब लोगों के पास ना internet था और ना कोई fast transport, तब हजारों लोग अपना सब कुछ छोड़कर एक ही जगह क्यों भागे?",
        "mood": "3) Curious / Questioning",
        "style_preset": "Curious",
        "style_note": "Build mystery and lift intonation naturally on 'क्यों भागे?'.",
        "exaggeration": 0.65,
        "cfg_weight": 0.40,
        "pause": 0.5,
    },
    {
        "time_range": "00:23.5–00:31.0",
        "text": "असल में, California की एक नदी में किसी को चमकता हुआ gold मिला, और देखते ही देखते पूरा system ओवरलोड हो गया।",
        "mood": "1) Confident & Energetic",
        "style_preset": "Emphasized",
        "style_note": "Emphasize 'gold' and 'ओवरलोड' with vivid storytelling energy.",
        "exaggeration": 0.75,
        "cfg_weight": 0.40,
        "pause": 0.4,
    },
    {
        "time_range": "00:31.0–00:38.5",
        "text": "अगले दो मिनट में हम समझेंगे कि उस एक event ने आज के modern startup mindset को कैसे जन्म दिया।",
        "mood": "2) Calm & Conversational",
        "style_preset": "Fast-paced",
        "style_note": "Smooth, upbeat transition leading into the main story.",
        "exaggeration": 0.55,
        "cfg_weight": 0.55,
        "pause": 0.0,
    },
]


# ---------------------------------------------------------------------------
# Hardware Detection & Model Manager
# ---------------------------------------------------------------------------
def detect_hardware() -> Tuple[str, str]:
    """Detect best available compute device (CUDA, Apple MPS, or CPU)."""
    try:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            return "cuda", f"CUDA GPU Active — {gpu_name} ({vram_gb:.1f} GB VRAM)"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", "Apple Silicon MPS Active — Hardware Acceleration Enabled"
    except Exception:
        pass
    cpu_cores = os.cpu_count() or 1
    return "cpu", f"CPU Mode ({cpu_cores} threads) — Slower than GPU, local inference after initial model downloads"


MODEL_LOCK = RLock()


def _with_model_lock(method):
    """One model operation at a time, including nested lazy initialization."""
    @wraps(method)
    def locked(*args, **kwargs):
        with MODEL_LOCK:
            return method(*args, **kwargs)
    return locked


class ChatterboxEngine:
    """Lazy-loading singleton wrapper around ChatterboxMultilingualTTS."""

    def __init__(self) -> None:
        self.device, self.hardware_label = detect_hardware()
        self.model = None
        self.sample_rate: int = 24000

    @_with_model_lock
    def load_model(self) -> str:
        if self.model is not None:
            return f"Model ready on `{self.device.upper()}` (Sample Rate: {self.sample_rate} Hz)."

        try:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        except ImportError as exc:
            raise RuntimeError(
                "chatterbox-tts is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            self.model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
            self.sample_rate = int(getattr(self.model, "sr", 24000))
            return f"Chatterbox Multilingual loaded on `{self.device.upper()}` ({self.sample_rate} Hz)."
        except Exception as exc:
            # Fall back when MPS model initialization fails.
            if self.device == "mps":
                try:
                    self.device = "cpu"
                    self.hardware_label = "CPU Fallback (MPS initialization fallback)"
                    self.model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
                    self.sample_rate = int(getattr(self.model, "sr", 24000))
                    return (
                        f"Loaded on CPU fallback after MPS issue ({exc}). "
                        f"Sample Rate: {self.sample_rate} Hz."
                    )
                except Exception as cpu_exc:
                    raise RuntimeError(f"Failed to load Chatterbox model: {cpu_exc}") from cpu_exc
            raise RuntimeError(f"Failed to load Chatterbox model: {exc}") from exc

    @_with_model_lock
    def synthesize(
        self,
        text: str,
        audio_prompt_path: str,
        exaggeration: float,
        cfg_weight: float,
    ) -> Tuple[np.ndarray, int]:
        if self.model is None:
            self.load_model()

        assert self.model is not None
        gen_sig = inspect.signature(self.model.generate)
        accepted = set(gen_sig.parameters.keys())

        kwargs = {
            "text": text.strip(),
            "language_id": "hi",
            "audio_prompt_path": audio_prompt_path,
            "exaggeration": float(exaggeration),
            "cfg_weight": float(cfg_weight),
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in accepted}

        with torch.inference_mode():
            if "text" in accepted:
                wav_tensor = self.model.generate(**filtered_kwargs)
            else:
                text_val = kwargs["text"]
                wav_tensor = self.model.generate(text_val, **filtered_kwargs)

        if isinstance(wav_tensor, torch.Tensor):
            wav_np = wav_tensor.detach().cpu().float().numpy()
        else:
            wav_np = np.asarray(wav_tensor, dtype=np.float32)

        wav_np = np.squeeze(wav_np)
        if wav_np.ndim > 1:
            wav_np = np.mean(wav_np, axis=0)

        if self.device == "cuda":
            torch.cuda.empty_cache()

        return normalize_audio(wav_np), self.sample_rate


ENGINE = ChatterboxEngine()


# ---------------------------------------------------------------------------
# Audio & Timing Utilities
# ---------------------------------------------------------------------------
def format_duration_comparison(target_sec: Optional[float], actual_sec: float) -> str:
    if target_sec is None:
        return f"Actual: {actual_sec:.2f}s (Target range not parsed)"
    delta = actual_sec - target_sec
    sign = "+" if delta >= 0 else ""
    pace_hint = "On target" if abs(delta) <= 0.6 else ("Slightly long" if delta > 0 else "Slightly short")
    return f"Target: {target_sec:.2f}s | Actual: {actual_sec:.2f}s ({sign}{delta:.2f}s · {pace_hint})"


def prepare_reference_audio(file_path: Optional[str], slot_slug: str) -> Tuple[Optional[str], str]:
    """Convert uploaded .wav/.mp3 into a clean mono 24kHz WAV for voice cloning."""
    if not file_path or not Path(file_path).exists():
        return None, "No voice clip uploaded yet."

    src_path = Path(file_path)
    out_wav = REF_CACHE_DIR / f"{slot_slug}_{uuid4().hex}.wav"

    try:
        ext = src_path.suffix.lower()
        if ext in {".wav", ".flac", ".ogg"}:
            data, sr = sf.read(str(src_path), always_2d=True, dtype="float32")
            mono = np.mean(data, axis=1)
        else:
            # Handles .mp3, .m4a, .aac, etc. via pydub (requires ffmpeg in PATH)
            seg = AudioSegment.from_file(str(src_path))
            sr = seg.frame_rate
            samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
            if seg.channels > 1:
                samples = samples.reshape((-1, seg.channels)).mean(axis=1)
            scale = float(1 << (8 * seg.sample_width - 1))
            mono = samples / max(scale, 1.0)

        duration_sec = len(mono) / float(sr)
        if duration_sec < 1.0:
            return None, f"Clip too short ({duration_sec:.1f}s). Please upload 6–10 seconds."

        # Resample to 24000 Hz for consistent reference conditioning
        target_sr = 24000
        if sr != target_sr:
            tensor_mono = torch.from_numpy(mono).unsqueeze(0)
            resampled = torchaudio.functional.resample(tensor_mono, orig_freq=sr, new_freq=target_sr)
            mono = resampled.squeeze(0).numpy()

        if not np.isfinite(mono).all() or float(np.max(np.abs(mono - np.mean(mono)))) < 1e-5:
            return None, "Clip is silent or invalid. Please record audible speech."
        mono = normalize_audio(mono, peak_db=-1.5)
        sf.write(str(out_wav), mono, target_sr, subtype="PCM_16")

        if duration_sec < 5.0:
            quality_note = "Short clip (<5s) — works, but 6–10s gives stronger cloning."
        elif duration_sec <= 12.0:
            quality_note = "Optimal 6–10s reference length."
        else:
            quality_note = "Long clip (>12s) — works, though 6–10s is ideal."

        return str(out_wav), f"Ready: {src_path.name} · {duration_sec:.2f}s · {quality_note}"
    except Exception as exc:
        err_msg = str(exc)
        if "ffmpeg" in err_msg.lower() or "ffprobe" in err_msg.lower() or src_path.suffix.lower() == ".mp3":
            return (
                None,
                f"Could not decode {src_path.name}. For .mp3 files, install FFmpeg or upload a .wav file. ({err_msg})",
            )
        return None, f"Error reading {src_path.name}: {err_msg}"


def inspect_reference_upload(file_path: Optional[str], slot_name: str) -> str:
    _, msg = prepare_reference_audio(file_path, slot_name)
    return msg


def resolve_reference_for_mood(
    selected_mood: str,
    ref_confident: Optional[str],
    ref_calm: Optional[str],
    ref_curious: Optional[str],
) -> Tuple[str, str]:
    """Return prepared WAV path for chosen mood, with graceful fallback notice if needed."""
    mapping = {
        MOOD_CHOICES[0]: ("ref_confident", ref_confident),
        MOOD_CHOICES[1]: ("ref_calm", ref_calm),
        MOOD_CHOICES[2]: ("ref_curious", ref_curious),
    }
    slug, raw_path = mapping.get(selected_mood, ("ref_confident", ref_confident))
    prepared, msg = prepare_reference_audio(raw_path, slug)
    if prepared:
        return prepared, ""

    # Check if user uploaded at least one other mood clip we can fall back to
    for alt_mood, (alt_slug, alt_raw) in mapping.items():
        if alt_raw:
            alt_prepared, _ = prepare_reference_audio(alt_raw, alt_slug)
            if alt_prepared:
                return alt_prepared, f"Note: '{selected_mood}' clip missing; temporarily used '{alt_mood}' clip."

    raise gr.Error(
        "Please upload at least one reference voice clip (.wav or .mp3, 6–10s) in Step 1 before generating."
    )


# ---------------------------------------------------------------------------
# Segment & Stitching Workflows
# ---------------------------------------------------------------------------
def build_summary_rows(
    active_count: int,
    time_ranges: List[str],
    moods: List[str],
    style_presets: List[str],
    pauses: List[float],
    audio_paths: List[Optional[str]],
) -> List[List[object]]:
    rows: List[List[object]] = []
    for idx in range(active_count):
        target_sec = parse_time_range(time_ranges[idx])
        target_str = f"{target_sec:.2f}s" if target_sec is not None else "—"
        audio_p = audio_paths[idx]
        if audio_p and Path(audio_p).exists():
            try:
                info = sf.info(audio_p)
                actual_sec = float(info.duration)
                actual_str = f"{actual_sec:.2f}s"
                if target_sec is not None:
                    delta = actual_sec - target_sec
                    delta_str = f"{'+' if delta >= 0 else ''}{delta:.2f}s"
                else:
                    delta_str = "—"
                status = "Generated"
            except Exception:
                actual_str, delta_str, status = "Error", "—", "Read Error"
        else:
            actual_str, delta_str, status = "—", "—", "Pending"

        rows.append(
            [
                idx + 1,
                time_ranges[idx] or "—",
                target_str,
                actual_str,
                delta_str,
                moods[idx],
                style_presets[idx],
                round(float(pauses[idx]), 2),
                status,
            ]
        )
    return rows


def generate_single_segment(
    seg_idx: int,
    ref_confident: Optional[str],
    ref_calm: Optional[str],
    ref_curious: Optional[str],
    time_range: str,
    script_text: str,
    mood: str,
    exaggeration: float,
    cfg_weight: float,
) -> Tuple[Optional[str], str, str]:
    if not script_text or not script_text.strip():
        raise gr.Error(f"Segment {seg_idx + 1} script text is empty.")

    try:
        signature = segment_signature(
            script_text, mood, exaggeration, cfg_weight,
            (ref_confident, ref_calm, ref_curious),
        )
        ref_wav, fallback_note = resolve_reference_for_mood(
            mood, ref_confident, ref_calm, ref_curious
        )
        wav_np, sr = ENGINE.synthesize(
            text=script_text,
            audio_prompt_path=ref_wav,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
        )

        out_path = SEGMENTS_DIR / f"segment_{seg_idx + 1:02d}_{uuid4().hex}.wav"
        sf.write(str(out_path), wav_np, sr, subtype="PCM_16")
        write_segment_metadata(out_path, signature)

        actual_sec = len(wav_np) / float(sr)
        target_sec = parse_time_range(time_range)
        timing_msg = format_duration_comparison(target_sec, actual_sec)
        status_msg = f"Segment {seg_idx + 1} generated on {ENGINE.device.upper()}."
        if fallback_note:
            status_msg = f"{status_msg} {fallback_note}"
        return str(out_path), timing_msg, status_msg
    except gr.Error:
        raise
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"Segment {seg_idx + 1} generation failed: {exc}")


def stitch_audio_files(
    active_count: int,
    audio_paths: List[Optional[str]],
    pauses: List[float],
    time_ranges: List[str],
    moods: List[str],
    style_presets: List[str],
    signatures: List[str],
) -> Tuple[Optional[str], List[List[object]], str]:
    chunks: List[np.ndarray] = []
    target_sr: Optional[int] = None
    missing_indices: List[int] = []

    for idx in range(active_count):
        p = audio_paths[idx]
        if not p or not segment_is_current(p, signatures[idx]):
            missing_indices.append(idx + 1)

    if missing_indices:
        raise gr.Error(
            f"Cannot stitch yet — missing or outdated audio for segment(s): {', '.join(map(str, missing_indices))}. "
            "Click 'Generate All & Stitch Final WAV' or generate the missing segment(s) first."
        )

    for idx in range(active_count):
        data, sr = sf.read(str(audio_paths[idx]), always_2d=False, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if target_sr is None:
            target_sr = sr
        elif sr != target_sr:
            tensor_d = torch.from_numpy(data).unsqueeze(0)
            data = torchaudio.functional.resample(tensor_d, sr, target_sr).squeeze(0).numpy()

        chunks.append(data)
        pause_sec = max(0.0, float(pauses[idx]))
        if idx < active_count - 1 and pause_sec > 0.0:
            chunks.append(np.zeros(int(round(pause_sec * target_sr)), dtype=np.float32))

    if not chunks or target_sr is None:
        raise gr.Error("No audio segments available to stitch.")

    stitched = normalize_audio(np.concatenate(chunks), peak_db=-1.0)
    out_file = OUTPUT_DIR / f"voicegit_voiceover_{uuid4().hex}.wav"
    sf.write(str(out_file), stitched, target_sr, subtype="PCM_16")

    total_dur = len(stitched) / float(target_sr)
    summary_rows = build_summary_rows(
        active_count, time_ranges, moods, style_presets, pauses, audio_paths
    )
    return (
        str(out_file),
        summary_rows,
        f"Stitched {active_count} segments successfully! Total duration: {total_dur:.2f}s · Saved to {out_file.name}",
    )


# ---------------------------------------------------------------------------
# Dynamic Segment Controls Helpers
# ---------------------------------------------------------------------------
def apply_style_preset(preset_name: str, current_note: str, current_exag: float, current_cfg: float):
    preset = DELIVERY_PRESETS.get(preset_name)
    if not preset or preset_name == "Custom / Manual":
        return current_note, current_exag, current_cfg
    new_note = str(preset["note"])
    new_exag = float(preset["exaggeration"]) if preset["exaggeration"] is not None else current_exag
    new_cfg = float(preset["cfg_weight"]) if preset["cfg_weight"] is not None else current_cfg
    return new_note, new_exag, new_cfg


def update_visible_segments(new_count: int):
    new_count = max(1, min(MAX_SEGMENTS, int(new_count)))
    updates = [gr.update(visible=(i < new_count)) for i in range(MAX_SEGMENTS)]
    return [new_count, f"Active Segments: **{new_count} / {MAX_SEGMENTS}**"] + updates


def add_segment(current_count: int):
    return update_visible_segments(current_count + 1)


def remove_segment(current_count: int):
    return update_visible_segments(current_count - 1)


def reset_sample_script():
    outputs: List[object] = [len(DEFAULT_SEGMENTS), f"Active Segments: **{len(DEFAULT_SEGMENTS)} / {MAX_SEGMENTS}**"]
    for i in range(MAX_SEGMENTS):
        outputs.append(gr.update(visible=(i < len(DEFAULT_SEGMENTS))))
    for i in range(MAX_SEGMENTS):
        if i < len(DEFAULT_SEGMENTS):
            seg = DEFAULT_SEGMENTS[i]
            outputs.extend(
                [
                    seg["time_range"],
                    seg["text"],
                    seg["mood"],
                    seg["style_preset"],
                    seg["style_note"],
                    seg["exaggeration"],
                    seg["cfg_weight"],
                    seg["pause"],
                    None,
                    None,
                    "Not generated yet.",
                ]
            )
        else:
            outputs.extend(
                [
                    "",
                    "",
                    MOOD_CHOICES[0],
                    "Custom / Manual",
                    "",
                    0.55,
                    0.50,
                    0.4,
                    None,
                    None,
                    "Not generated yet.",
                ]
            )
    outputs.extend(["Sample 5-part Hinglish hook script restored.", None, []])
    return outputs


# ---------------------------------------------------------------------------
# Gradio Interface
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
.hardware-banner {
    padding: 12px 16px;
    border-radius: 10px;
    border: 1px solid #334155;
    background: #0f172a;
    color: #f8fafc;
    font-size: 14px;
}
.segment-card {
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 8px;
}
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="VoiceGit — Hinglish Voiceover Studio", analytics_enabled=False) as demo:
        gr.Markdown(
            "# VoiceGit — Hinglish Voiceover Studio\n"
            "Powered by **Resemble AI Chatterbox Multilingual (`hi`)** — Local voiceovers with your own multi-tone voice library. "
            "Initial setup downloads model assets; cached inference runs on your computer. "
            "Target time ranges are for comparison and do not automatically fit or align speech."
        )

        with gr.Row():
            gr.HTML(
                f"<div class='hardware-banner'><strong>Hardware Auto-Detection:</strong> {ENGINE.hardware_label}</div>"
            )
            init_model_btn = gr.Button("Initialize / Pre-load Model", variant="secondary", scale=0)

        global_status = gr.Markdown("Status: Ready. Upload your reference voice clips and click Generate.")
        active_count_state = gr.State(value=len(DEFAULT_SEGMENTS))

        # ------------------------------------------------------------------
        # Step 1: Multi-Tone Voice Reference Library
        # ------------------------------------------------------------------
        with gr.Group():
            gr.Markdown("## Step 1: Multi-Tone Voice Reference Library (Upload 6–10s `.wav` or `.mp3` clips)")
            with gr.Row():
                with gr.Column():
                    ref_confident = gr.Audio(
                        label="1) Confident & Energetic Voice Clip",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )
                    ref_confident_info = gr.Markdown("No voice clip uploaded yet.")

                with gr.Column():
                    ref_calm = gr.Audio(
                        label="2) Calm & Conversational Voice Clip",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )
                    ref_calm_info = gr.Markdown("No voice clip uploaded yet.")

                with gr.Column():
                    ref_curious = gr.Audio(
                        label="3) Curious / Questioning Voice Clip",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )
                    ref_curious_info = gr.Markdown("No voice clip uploaded yet.")

        ref_confident.change(
            fn=lambda p: inspect_reference_upload(p, "ref_confident"),
            inputs=[ref_confident],
            outputs=[ref_confident_info],
        )
        ref_calm.change(
            fn=lambda p: inspect_reference_upload(p, "ref_calm"),
            inputs=[ref_calm],
            outputs=[ref_calm_info],
        )
        ref_curious.change(
            fn=lambda p: inspect_reference_upload(p, "ref_curious"),
            inputs=[ref_curious],
            outputs=[ref_curious_info],
        )

        # ------------------------------------------------------------------
        # Step 2: Segment-by-Segment Script Builder
        # ------------------------------------------------------------------
        gr.Markdown(
            "## Step 2: Segment-by-Segment Script Builder\n"
            "Edit the pre-loaded 5-part Hinglish sample script (with numbers in words like `अठारह सौ उनचास`) or add your own lines. "
            "You can regenerate any single segment without re-running the others."
        )

        with gr.Row():
            active_count_md = gr.Markdown(f"Active Segments: **{len(DEFAULT_SEGMENTS)} / {MAX_SEGMENTS}**")
            add_seg_btn = gr.Button("+ Add Segment", size="sm")
            rem_seg_btn = gr.Button("- Remove Last Segment", size="sm")
            reset_sample_btn = gr.Button("Reset to 5-Part Sample Script", size="sm")

        segment_accordions: List[gr.Accordion] = []
        time_inputs: List[gr.Textbox] = []
        text_inputs: List[gr.Textbox] = []
        mood_inputs: List[gr.Dropdown] = []
        style_preset_inputs: List[gr.Dropdown] = []
        style_note_inputs: List[gr.Textbox] = []
        exag_inputs: List[gr.Slider] = []
        cfg_inputs: List[gr.Slider] = []
        pause_inputs: List[gr.Slider] = []
        seg_audio_outputs: List[gr.Audio] = []
        # Keep original paths separate: Audio components may return cached copies.
        seg_path_states: List[gr.State] = []
        seg_timing_outputs: List[gr.Markdown] = []

        for idx in range(MAX_SEGMENTS):
            defaults = (
                DEFAULT_SEGMENTS[idx]
                if idx < len(DEFAULT_SEGMENTS)
                else {
                    "time_range": "",
                    "text": "",
                    "mood": MOOD_CHOICES[0],
                    "style_preset": "Custom / Manual",
                    "style_note": "",
                    "exaggeration": 0.55,
                    "cfg_weight": 0.50,
                    "pause": 0.4,
                }
            )
            is_visible = idx < len(DEFAULT_SEGMENTS)

            with gr.Accordion(
                label=f"Segment {idx + 1}",
                open=(idx < 5),
                visible=is_visible,
            ) as acc:
                segment_accordions.append(acc)

                with gr.Row():
                    time_tb = gr.Textbox(
                        label="Target time range (comparison only)",
                        value=str(defaults["time_range"]),
                        placeholder="00:00–00:08.2",
                        scale=1,
                    )
                    mood_dd = gr.Dropdown(
                        label="Voice Mood Preset (Reference Clip)",
                        choices=MOOD_CHOICES,
                        value=str(defaults["mood"]),
                        scale=2,
                    )
                    style_dd = gr.Dropdown(
                        label="Delivery Style Preset",
                        choices=list(DELIVERY_PRESETS.keys()),
                        value=str(defaults["style_preset"]),
                        scale=1,
                    )
                    style_note_tb = gr.Textbox(
                        label="Planning note (not sent to model)",
                        value=str(defaults["style_note"]),
                        placeholder="e.g., Warm smile, emphasize key Hindi numbers",
                        scale=2,
                    )

                script_tb = gr.Textbox(
                    label="Script Text (Hinglish: Devanagari + English loanwords)",
                    value=str(defaults["text"]),
                    lines=2,
                    placeholder="यहाँ अपनी Hinglish लाइन लिखें (numbers words में लिखें)...",
                )

                with gr.Row():
                    exag_sl = gr.Slider(
                        label="Emotion / Exaggeration",
                        minimum=0.2,
                        maximum=1.0,
                        step=0.05,
                        value=float(defaults["exaggeration"]),
                    )
                    cfg_sl = gr.Slider(
                        label="Pacing / CFG Weight (lower = slower/calmer)",
                        minimum=0.2,
                        maximum=0.8,
                        step=0.05,
                        value=float(defaults["cfg_weight"]),
                    )
                    pause_sl = gr.Slider(
                        label="Pause After Segment (seconds)",
                        minimum=0.0,
                        maximum=2.0,
                        step=0.1,
                        value=float(defaults["pause"]),
                    )

                with gr.Row():
                    gen_one_btn = gr.Button(f"Generate / Regenerate Segment {idx + 1}", variant="secondary", scale=1)
                    seg_audio = gr.Audio(label=f"Segment {idx + 1} Audio", type="filepath", interactive=False, scale=2)
                    seg_timing = gr.Markdown("Not generated yet.")
                    seg_path = gr.State(value=None)

                # Wire style preset auto-fill for this segment
                style_dd.change(
                    fn=apply_style_preset,
                    inputs=[style_dd, style_note_tb, exag_sl, cfg_sl],
                    outputs=[style_note_tb, exag_sl, cfg_sl],
                )

                # Wire individual segment generation
                def _make_single_handler(segment_index: int):
                    def _handler(
                        rc, rca, rcu, tr, st, md, ex, cf,
                        active_cnt,
                        *all_table_args,
                    ):
                        audio_p, timing_txt, status_txt = generate_single_segment(
                            segment_index, rc, rca, rcu, tr, st, md, ex, cf
                        )
                        n = MAX_SEGMENTS
                        trs = list(all_table_args[0:n])
                        mds = list(all_table_args[n:2 * n])
                        sps = list(all_table_args[2 * n:3 * n])
                        pss = list(all_table_args[3 * n:4 * n])
                        aps = list(all_table_args[4 * n:5 * n])
                        aps[segment_index] = audio_p
                        summary = build_summary_rows(int(active_cnt), trs, mds, sps, pss, aps)
                        return audio_p, audio_p, timing_txt, summary, status_txt, None

                    return _handler

                time_inputs.append(time_tb)
                text_inputs.append(script_tb)
                mood_inputs.append(mood_dd)
                style_preset_inputs.append(style_dd)
                style_note_inputs.append(style_note_tb)
                exag_inputs.append(exag_sl)
                cfg_inputs.append(cfg_sl)
                pause_inputs.append(pause_sl)
                seg_audio_outputs.append(seg_audio)
                seg_path_states.append(seg_path)
                seg_timing_outputs.append(seg_timing)

                # Store button for post-loop wiring once all lists are populated
                acc._gen_btn = gen_one_btn  # type: ignore[attr-defined]
                acc._seg_audio = seg_audio  # type: ignore[attr-defined]
                acc._seg_timing = seg_timing  # type: ignore[attr-defined]

        # ------------------------------------------------------------------
        # Step 3: Final Master Output & Timing Comparison
        # ------------------------------------------------------------------
        with gr.Group():
            gr.Markdown("## Step 3: Master Audio Generation & Duration Audit")
            with gr.Row():
                gen_all_btn = gr.Button("Generate Changed / Missing & Stitch Final WAV", variant="primary")
                regen_all_btn = gr.Button("Force Regenerate ALL Segments & Stitch", variant="secondary")
                stitch_only_btn = gr.Button("Stitch Current Segments Only", variant="secondary")

            final_audio_out = gr.Audio(
                label="Final Stitched Hinglish Voiceover (.wav)",
                type="filepath",
                interactive=False,
            )
            summary_table = gr.Dataframe(
                label="Segment Timing Audit (Target vs Actual Generated Duration)",
                headers=[
                    "Seg #",
                    "Target Range",
                    "Target Dur",
                    "Actual Dur",
                    "Delta",
                    "Voice Mood",
                    "Style",
                    "Pause (s)",
                    "Status",
                ],
                value=build_summary_rows(
                    len(DEFAULT_SEGMENTS),
                    [str(s["time_range"]) for s in DEFAULT_SEGMENTS] + [""] * (MAX_SEGMENTS - len(DEFAULT_SEGMENTS)),
                    [str(s["mood"]) for s in DEFAULT_SEGMENTS] + [MOOD_CHOICES[0]] * (MAX_SEGMENTS - len(DEFAULT_SEGMENTS)),
                    [str(s["style_preset"]) for s in DEFAULT_SEGMENTS] + ["Custom / Manual"] * (MAX_SEGMENTS - len(DEFAULT_SEGMENTS)),
                    [float(s["pause"]) for s in DEFAULT_SEGMENTS] + [0.4] * (MAX_SEGMENTS - len(DEFAULT_SEGMENTS)),
                    [None] * MAX_SEGMENTS,
                ),
                interactive=False,
            )

        # Wire single-segment buttons now that all segment component lists exist
        all_summary_inputs = time_inputs + mood_inputs + style_preset_inputs + pause_inputs + seg_path_states
        for idx, acc in enumerate(segment_accordions):
            acc._gen_btn.click(  # type: ignore[attr-defined]
                fn=_make_single_handler(idx),
                inputs=[
                    ref_confident,
                    ref_calm,
                    ref_curious,
                    time_inputs[idx],
                    text_inputs[idx],
                    mood_inputs[idx],
                    exag_inputs[idx],
                    cfg_inputs[idx],
                    active_count_state,
                    *all_summary_inputs,
                ],
                outputs=[
                    acc._seg_audio,  # type: ignore[attr-defined]
                    seg_path_states[idx],
                    acc._seg_timing,  # type: ignore[attr-defined]
                    summary_table,
                    global_status,
                    final_audio_out,
                ],
            )

        # Wire add / remove / reset buttons
        add_seg_btn.click(
            fn=add_segment,
            inputs=[active_count_state],
            outputs=[active_count_state, active_count_md, *segment_accordions],
        )
        rem_seg_btn.click(
            fn=remove_segment,
            inputs=[active_count_state],
            outputs=[active_count_state, active_count_md, *segment_accordions],
        )

        interleaved_reset_outputs: List[gr.components.Component] = [active_count_state, active_count_md, *segment_accordions]
        for idx in range(MAX_SEGMENTS):
            interleaved_reset_outputs.extend(
                [
                    time_inputs[idx],
                    text_inputs[idx],
                    mood_inputs[idx],
                    style_preset_inputs[idx],
                    style_note_inputs[idx],
                    exag_inputs[idx],
                    cfg_inputs[idx],
                    pause_inputs[idx],
                    seg_audio_outputs[idx],
                    seg_path_states[idx],
                    seg_timing_outputs[idx],
                ]
            )
        interleaved_reset_outputs.extend([global_status, final_audio_out, summary_table])
        reset_sample_btn.click(fn=reset_sample_script, inputs=[], outputs=interleaved_reset_outputs)

        # Wire model init button
        def _init_model():
            try:
                return ENGINE.load_model()
            except Exception as exc:
                raise gr.Error(str(exc))

        init_model_btn.click(fn=_init_model, inputs=[], outputs=[global_status])

        # Wire batch generate & stitch handlers
        def _batch_generate(force_regenerate: bool):
            def _runner(active_cnt, rc, rca, rcu, *all_fields):
                n = MAX_SEGMENTS
                trs = list(all_fields[0:n])
                txts = list(all_fields[n:2 * n])
                mds = list(all_fields[2 * n:3 * n])
                sps = list(all_fields[3 * n:4 * n])
                exs = list(all_fields[4 * n:5 * n])
                cfs = list(all_fields[5 * n:6 * n])
                pss = list(all_fields[6 * n:7 * n])
                aps = list(all_fields[7 * n:8 * n])
                timings = list(all_fields[8 * n:9 * n])

                active_cnt = int(active_cnt)
                for i in range(active_cnt):
                    if not txts[i] or not txts[i].strip():
                        raise gr.Error(f"Segment {i + 1} script text is empty.")
                signatures = [
                    segment_signature(txts[i], mds[i], exs[i], cfs[i], (rc, rca, rcu))
                    for i in range(active_cnt)
                ]
                for i in range(active_cnt):
                    existing = aps[i]
                    if force_regenerate or not existing or not segment_is_current(existing, signatures[i]):
                        audio_p, timing_txt, _ = generate_single_segment(
                            i, rc, rca, rcu, trs[i], txts[i], mds[i], exs[i], cfs[i]
                        )
                        aps[i] = audio_p
                        timings[i] = timing_txt
                    else:
                        timings[i] = format_duration_comparison(
                            parse_time_range(trs[i]), float(sf.info(existing).duration)
                        )

                final_wav, summary_rows, stitch_msg = stitch_audio_files(
                    active_cnt, aps, pss, trs, mds, sps, signatures
                )
                return [*aps, *aps, *timings, final_wav, summary_rows, stitch_msg]

            return _runner

        batch_inputs = [
            active_count_state,
            ref_confident,
            ref_calm,
            ref_curious,
            *time_inputs,
            *text_inputs,
            *mood_inputs,
            *style_preset_inputs,
            *exag_inputs,
            *cfg_inputs,
            *pause_inputs,
            *seg_path_states,
            *seg_timing_outputs,
        ]
        batch_outputs = [*seg_audio_outputs, *seg_path_states, *seg_timing_outputs, final_audio_out, summary_table, global_status]

        gen_all_btn.click(fn=_batch_generate(False), inputs=batch_inputs, outputs=batch_outputs)
        regen_all_btn.click(fn=_batch_generate(True), inputs=batch_inputs, outputs=batch_outputs)

        def _stitch_only(active_cnt, rc, rca, rcu, *all_fields):
            n = MAX_SEGMENTS
            trs = list(all_fields[0:n])
            txts = list(all_fields[n:2 * n])
            mds = list(all_fields[2 * n:3 * n])
            sps = list(all_fields[3 * n:4 * n])
            exs = list(all_fields[4 * n:5 * n])
            cfs = list(all_fields[5 * n:6 * n])
            pss = list(all_fields[6 * n:7 * n])
            aps = list(all_fields[7 * n:8 * n])
            signatures = [
                segment_signature(txts[i], mds[i], exs[i], cfs[i], (rc, rca, rcu))
                for i in range(int(active_cnt))
            ]
            return stitch_audio_files(int(active_cnt), aps, pss, trs, mds, sps, signatures)

        stitch_only_btn.click(
            fn=_stitch_only,
            inputs=batch_inputs[:-MAX_SEGMENTS],
            outputs=[final_audio_out, summary_table, global_status],
        )

        # Any edit makes the previous final master outdated. Conditioning edits
        # additionally clear the affected segment; signatures remain the backend guard.
        def _clear_master():
            return None, []

        def _clear_segment():
            return None, None, "Settings changed — regenerate this segment.", None, []

        for i in range(MAX_SEGMENTS):
            for component in (text_inputs[i], mood_inputs[i], exag_inputs[i], cfg_inputs[i]):
                component.change(
                    fn=_clear_segment, inputs=[],
                    outputs=[seg_audio_outputs[i], seg_path_states[i], seg_timing_outputs[i], final_audio_out, summary_table],
                )
            for component in (time_inputs[i], pause_inputs[i], style_preset_inputs[i]):
                component.change(fn=_clear_master, inputs=[], outputs=[final_audio_out, summary_table])

        def _clear_references():
            return [*[None] * MAX_SEGMENTS, *[None] * MAX_SEGMENTS,
                    *["Reference changed — regenerate this segment."] * MAX_SEGMENTS,
                    None, []]

        for reference in (ref_confident, ref_calm, ref_curious):
            reference.change(
                fn=_clear_references, inputs=[],
                outputs=[*seg_audio_outputs, *seg_path_states, *seg_timing_outputs, final_audio_out, summary_table],
            )

        for button in (add_seg_btn, rem_seg_btn):
            button.click(fn=_clear_master, inputs=[], outputs=[final_audio_out, summary_table])

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.queue()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        css=CUSTOM_CSS,
    )
