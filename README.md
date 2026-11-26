# VoiceGit

**A local Hinglish voiceover studio for creators who need to fix one line without rerecording the whole script.**

VoiceGit wraps [Resemble AI's Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) in a Gradio editor. Keep separate voice references for three delivery moods, generate up to ten script segments, regenerate changed lines, and stitch takes into a WAV with pauses.

Chatterbox is the speech model; VoiceGit adds the editing workflow. The name does not imply Git commands or Git-style revision history.

## What it does

- Three reference slots: confident, conversational, and curious.
- Up to ten editable segments with emotion/CFG presets and pauses.
- Generate one segment, regenerate changed/missing segments, or force a fresh full take.
- Fingerprints of text, settings, and reference-file contents prevent stale speech reuse after an edit.
- Canonical take state stays separate from Gradio player-cache filenames.
- Target-versus-actual duration audit, individual previews, and final stitched WAV.
- Unique output filenames, serialized model access, and automated core regression tests.

The workflow suits creators making tutorials, explainers, and short narrated videos with their own voice or a recording they have permission to use.

Target time ranges are duration references: the app concatenates audio and pauses, without time stretching or absolute timeline alignment. Delivery notes are planning notes and are not passed to the model. Presets adjust numerical controls; a particular emotion or speed is not guaranteed.

## Quick start

Use **Python 3.11** for the full application.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

On Windows use `py -3.11 -m venv .venv`, then `.venv\Scripts\activate`. See [SETUP_GUIDE.md](SETUP_GUIDE.md) for exact CPU/CUDA setup and Apple Silicon notes.

Open `http://127.0.0.1:7860`. Upload a short reference recording, edit the sample script, and initialize the model or generate a segment. The first model load needs internet access and disk space for downloaded assets. `sample_recording_lines.txt` contains optional recording prompts; adjust their length to your natural delivery. Start with WAV; other formats may require FFmpeg.

## Local files and offline use

Takes, final WAVs, fingerprints, and prepared references are saved under `outputs/`. They remain on disk until you delete them; clearing the UI does not remove recordings. That folder and common audio/model formats are excluded from Git.

Inference runs locally. First-use downloads contact upstream hosts. After a successful generation has populated every required cache, you can try:

```bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 python app.py
```

Missing assets cause an error. `HF_HUB_OFFLINE` prevents Hugging Face Hub requests, not every possible network request by every dependency. Gradio analytics are disabled.

## Tests without speech model downloads

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m py_compile app.py voicegit_core.py
```

The core tests cover timestamps, audio math, changed synthesis inputs, replacement recordings at the same path, and missing/corrupt fingerprint metadata. They do not evaluate cloned-voice quality.

Optional integration tests use real Gradio and WAV I/O with a mocked speech backend:

```bash
python -m pip install -r requirements-ui-test.txt
python -m unittest discover -s tests -v
```

They exercise UI output contracts, unchanged-take reuse, single-line regeneration, stale-stitch rejection, reference isolation, and exact pause lengths. CI defines both suites without downloading speech models. A green local run does not assert that GitHub-hosted CI or real TTS has already passed.

## Current limits

- Experimental local application; real TTS inference needs validation with an actual recording on your hardware.
- Dependencies have a direct version baseline, not a complete transitive lock. Model assets can change upstream.
- CPU inference may be slow. MPS initialization fallback exists, but successful inference is not guaranteed.
- A batch failure may leave completed takes on disk before the UI receives results.
- Saved project sessions, resumable batches, and a take-history viewer are future work.

## Credits and license

Built on Chatterbox Multilingual by Resemble AI, Gradio, PyTorch, TorchAudio, NumPy, SoundFile, and pydub. This repository distributes no model weights or voice recordings. Upstream model behavior and licensing remain applicable.

Application code is available under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for focused improvements.
