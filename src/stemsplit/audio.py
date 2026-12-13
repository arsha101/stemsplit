"""Reading and writing audio files.

Inside stemsplit, audio is always a ``float32`` NumPy array shaped
``(channels, samples)`` with values roughly in ``[-1, 1]``.

Loading uses `soundfile` (WAV, FLAC, OGG, MP3 with libsndfile >= 1.1). If that
fails (for example for M4A/AAC), it falls back to the ``ffmpeg`` program when it
is installed.
"""

from __future__ import annotations

import shutil
import subprocess
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SUPPORTED_OUTPUT_FORMATS = ("wav", "flac")


def load_audio(path: str | Path, sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load an audio file as ``(channels, samples)`` float32 plus its sample rate.

    Args:
        path: File to read.
        sr: If given, resample to this rate.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        data, file_sr = sf.read(path, dtype="float32", always_2d=True)
        audio = data.T  # soundfile gives (samples, channels)
    except (sf.LibsndfileError, RuntimeError, TypeError) as err:
        audio, file_sr = _load_with_ffmpeg(path, err)

    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if sr is not None and sr != file_sr:
        audio = resample(audio, file_sr, sr)
        file_sr = sr
    return audio, int(file_sr)


def _load_with_ffmpeg(path: Path, original_error: Exception) -> tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"Could not read {path.name} ({original_error}). "
            "Install ffmpeg to read this format, or convert the file to WAV/FLAC first."
        ) from original_error

    probe_sr = 44100
    channels = 2
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        str(channels),
        "-ar",
        str(probe_sr),
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode != 0:
        msg = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg could not decode {path.name}: {msg}") from original_error
    samples = np.frombuffer(result.stdout, dtype=np.float32)
    return samples.reshape(-1, channels).T, probe_sr


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample ``(channels, samples)`` audio with a polyphase filter."""
    if orig_sr == target_sr:
        return audio
    g = gcd(int(orig_sr), int(target_sr))
    up, down = int(target_sr) // g, int(orig_sr) // g
    return resample_poly(audio, up, down, axis=-1).astype(np.float32)


def save_audio(path: str | Path, audio: np.ndarray, sr: int, fmt: str = "wav") -> Path:
    """Write ``(channels, samples)`` audio as 32-bit float WAV or 24-bit FLAC.

    The extension is set from ``fmt`` and parent folders are created. WAV keeps
    every sample exactly, even peaks above 1.0 (editing programs handle those).
    FLAC cannot store such peaks, so its samples are clipped to ``[-1, 1]``.
    """
    fmt = fmt.lower()
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}; use one of {SUPPORTED_OUTPUT_FORMATS}")
    path = Path(path).with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)

    audio = np.atleast_2d(np.asarray(audio, dtype=np.float32))
    if fmt == "wav":
        sf.write(path, audio.T, int(sr), subtype="FLOAT", format="WAV")
    else:
        sf.write(path, np.clip(audio, -1.0, 1.0).T, int(sr), subtype="PCM_24", format="FLAC")
    return path
