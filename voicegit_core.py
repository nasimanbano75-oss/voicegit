"""Small, model-independent helpers for VoiceGit.

This module deliberately imports no UI, model, or audio-decoder dependencies.
It can be tested with NumPy alone, without downloading speech model weights.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Optional, Sequence

import numpy as np


def normalize_audio(audio: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    """Remove DC offset and peak-normalize finite mono audio, preserving silence."""
    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1:
        raise ValueError("Audio must be a one-dimensional mono waveform.")
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains NaN or infinite samples.")
    if not math.isfinite(peak_db) or peak_db > 0:
        raise ValueError("The target peak must be finite and at or below 0 dBFS.")
    if samples.size == 0:
        return samples.astype(np.float32)
    # Scaling first prevents overflow when summing unusually large finite inputs.
    scale = float(np.max(np.abs(samples)))
    if scale == 0:
        return np.zeros(samples.shape, dtype=np.float32)
    centered = samples / scale
    centered -= float(np.mean(centered))
    peak = float(np.max(np.abs(centered)))
    if peak == 0:
        return np.zeros(samples.shape, dtype=np.float32)
    target = 10.0 ** (peak_db / 20.0)
    return (centered / peak * target).astype(np.float32)


def parse_timestamp_seconds(token: str) -> Optional[float]:
    """Parse nonnegative SS[.s], MM:SS[.s], or HH:MM:SS[.s].

    In colon-separated values seconds must be below 60; minutes in HH:MM:SS
    must also be below 60. A single value can be any finite nonnegative seconds.
    """
    token = token.strip()
    parts = token.split(":")
    if not 1 <= len(parts) <= 3:
        return None
    if not re.fullmatch(r"\d+(?:\.\d+)?", parts[-1]):
        return None
    if any(not re.fullmatch(r"\d+", part) for part in parts[:-1]):
        return None
    try:
        numbers = [float(part) for part in parts]
        if not all(math.isfinite(number) for number in numbers):
            return None
        if len(numbers) >= 2 and numbers[-1] >= 60:
            return None
        if len(numbers) == 3 and numbers[-2] >= 60:
            return None
        seconds = sum(number * (60 ** index) for index, number in enumerate(reversed(numbers)))
    except (ValueError, OverflowError):
        return None
    return seconds if math.isfinite(seconds) else None


def parse_time_range(time_range: str) -> Optional[float]:
    """Return a positive target duration; ranges do not schedule or stretch audio."""
    if not time_range or not time_range.strip():
        return None
    parts = re.split(r"[–—-]", time_range.strip())
    if len(parts) != 2:
        return None
    start, end = (parse_timestamp_seconds(part) for part in parts)
    if start is None or end is None or end <= start:
        return None
    duration = round(end - start, 3)
    return duration if duration > 0 else None


def _reference_digest(path: str | None) -> str | None:
    """Hash content, so replacing a recording at the same path marks audio stale."""
    if not path:
        return None
    source = Path(path)
    if not source.is_file():
        return None
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def segment_signature(
    text: str,
    mood: str,
    exaggeration: float,
    cfg_weight: float,
    reference_paths: Sequence[str | None],
) -> str:
    """Fingerprint every synthesis input; excludes target timings and stitch pauses.

    All three recordings are included because a missing/invalid selected mood
    can fall back to another reference. Reference paths themselves are not stored.
    """
    if not text or not text.strip():
        raise ValueError("Segment script text is empty.")
    values = (float(exaggeration), float(cfg_weight))
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("Exaggeration and CFG weight must be finite numbers from 0 to 1.")
    payload = {
        "schema_version": 1,
        "model": "chatterbox-multilingual-hi",
        "text": text.strip(),
        "mood": mood,
        "exaggeration": values[0],
        "cfg_weight": values[1],
        "references": [_reference_digest(path) for path in reference_paths],
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_segment_metadata(audio_path: str | Path, signature: str) -> None:
    """Save the fingerprint beside an immutable generated take; no voice path stored."""
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not re.fullmatch(r"[0-9a-f]{64}", signature):
        raise ValueError("Invalid segment fingerprint.")
    path.with_suffix(path.suffix + ".json").write_text(
        json.dumps({"schema_version": 1, "signature": signature}, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def segment_is_current(audio_path: str | Path | None, signature: str) -> bool:
    """Reuse only generated takes whose recorded synthesis inputs still match."""
    if not audio_path:
        return False
    path = Path(audio_path)
    if not path.is_file():
        return False
    try:
        metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(metadata, dict)
        and metadata.get("schema_version") == 1
        and metadata.get("signature") == signature
    )
