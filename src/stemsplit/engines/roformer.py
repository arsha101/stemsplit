"""Best-quality AI engine: Roformer models, run with the ``audio-separator`` package.

* Music & voice (2 stems): **MelBand Roformer** by Kimberley Jensen, one of the
  best free voice models (about 12.6 dB vocal SDR on the MUSDB18 benchmark,
  against about 9.9 dB for Demucs ``htdemucs``). ``music`` is the song minus the
  voice, so the two stems always add up to the original exactly.
* Four stems: **BS-Roformer SW** by jarredou, a six-part model (vocals, drums,
  bass, guitar, piano, other). Guitar and piano are added to ``other``.

Install with ``stemsplit-install-ai``. The first run downloads the model
(about 0.9 GB for the voice model, 0.7 GB for the four-stem model) into
``~/.stemsplit/models``.

stemsplit keeps the original volume: audio-separator's automatic level changes
are switched off, so the stems keep their balance in an editing project.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from stemsplit.audio import resample
from stemsplit.engines import EngineUnavailableError, ProgressFn
from stemsplit.separator import FOUR_STEMS, TWO_STEMS

MODELS = {2: "vocals_mel_band_roformer.ckpt", 4: "BS-Roformer-SW.ckpt"}
MODEL_LABELS = {2: "MelBand Roformer (voice)", 4: "BS-Roformer SW (4 stems)"}
MODEL_RATE = 44100
NO_LEVEL_CHANGE = 1e9  # audio-separator only rescales audio louder than this

INSTALL_HINT = (
    "The best-quality AI engine is not installed. Install it with:  stemsplit-install-ai  "
    "(or: python -m stemsplit.install_ai). Until then use --engine demucs or dsp."
)

# One loaded model at a time: two would not fit in a 4 GB laptop GPU.
_loaded: dict[str, object] = {"model": None, "separator": None}


def model_dir() -> Path:
    """Where model files are kept (``STEMSPLIT_MODEL_DIR`` or ``~/.stemsplit/models``)."""
    env = os.environ.get("STEMSPLIT_MODEL_DIR", "").strip()
    return Path(env) if env else Path.home() / ".stemsplit" / "models"


def outputs_to_stems(
    outputs: dict[str, np.ndarray], mix: np.ndarray, stems: int
) -> dict[str, np.ndarray]:
    """Turn the model's outputs (``(channels, samples)`` each, names in any case) into stems.

    Two stems: ``vocals`` and ``music`` = mix - vocals (adds up exactly).
    Four stems: ``vocals``, ``drums``, ``bass`` and ``other`` (everything else added in).
    """
    parts = {name.lower(): np.asarray(audio, dtype=np.float32) for name, audio in outputs.items()}
    if "vocals" not in parts:
        raise RuntimeError(f"The AI model gave no vocals (it gave: {', '.join(parts)})")
    vocals = parts["vocals"]
    if stems == 2:
        return dict(zip(TWO_STEMS, (vocals, (mix - vocals).astype(np.float32)), strict=True))
    for needed in ("drums", "bass"):
        if needed not in parts:
            raise RuntimeError(f"The AI model gave no {needed} (it gave: {', '.join(parts)})")
    rest = [a for n, a in parts.items() if n not in ("vocals", "drums", "bass", "instrumental")]
    other = np.sum(rest, axis=0) if rest else np.zeros_like(vocals)
    result = {"vocals": vocals, "drums": parts["drums"], "bass": parts["bass"], "other": other}
    return {name: result[name].astype(np.float32) for name in FOUR_STEMS}


def _run_model(separator, frames: np.ndarray) -> dict[str, np.ndarray]:
    """Separate ``(samples, 2)`` float32 audio at 44.1 kHz in memory."""
    try:
        import diffq  # noqa: F401
    except ImportError:
        # separate_numpy() imports audio-separator's own Demucs code just for a
        # type check, and that code needs diffq, which does not install on
        # Windows with Python 3.14. Our audio is already exactly what
        # separate_numpy() would hand to this method after its checks.
        return separator._separate_file(frames, return_numpy=True)
    return separator.separate_numpy(frames, MODEL_RATE)


def _fit(audio: np.ndarray, length: int) -> np.ndarray:
    audio = audio[..., :length]
    if audio.shape[-1] < length:
        audio = np.pad(audio, ((0, 0), (0, length - audio.shape[-1])))
    return audio


class RoformerEngine:
    name = "roformer"

    def __init__(self, models: dict[int, str] | None = None, half_precision: bool = True):
        self.models = {**MODELS, **(models or {})}
        self.half_precision = half_precision

    def _separator(self, model: str):
        try:
            import torch
            from audio_separator.separator import Separator
        except ImportError as err:
            raise EngineUnavailableError(INSTALL_HINT) from err
        if _loaded["model"] != model:
            _loaded["model"], _loaded["separator"] = None, None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            folder = model_dir()
            folder.mkdir(parents=True, exist_ok=True)
            separator = Separator(
                log_level=logging.WARNING,
                model_file_dir=str(folder),
                sample_rate=MODEL_RATE,
                use_autocast=self.half_precision and torch.cuda.is_available(),
            )
            # audio-separator turns down any song or stem louder than this
            # threshold. It only accepts values up to 1.0 when created, and hands
            # the value to the model at load_model(), so raise it in between.
            separator.normalization_threshold = NO_LEVEL_CHANGE
            separator.load_model(model)
            _loaded["model"], _loaded["separator"] = model, separator
        return _loaded["separator"], torch

    def prepare(self) -> None:
        """Download (if needed) and load every model once, e.g. at the start of the notebook."""
        for stems in sorted(self.models):
            self._separator(self.models[stems])

    def separate(
        self, audio: np.ndarray, sr: int, stems: int = 4, progress: ProgressFn | None = None
    ) -> dict[str, np.ndarray]:
        if stems not in (2, 4):
            raise ValueError(f"stems must be 2 or 4, got {stems!r}")
        report = progress or (lambda _f, _m: None)
        audio = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        channels, length = audio.shape
        stereo = np.repeat(audio, 2, axis=0) if channels == 1 else audio[:2]
        stereo = resample(stereo, sr, MODEL_RATE)

        model = self.models[stems]
        report(0.05, "Loading the AI model (the first time downloads it, under 1 GB)")
        separator, torch = self._separator(model)
        device = getattr(separator, "torch_device", "cpu")
        minutes = stereo.shape[-1] / MODEL_RATE / 60
        report(
            0.15,
            f"Separating with {MODEL_LABELS.get(stems, model)} on {device} "
            f"({minutes:.1f} min of audio; on a laptop GPU this takes about 1-2x as long)",
        )
        try:
            outputs = _run_model(separator, np.ascontiguousarray(stereo.T))
        except torch.cuda.OutOfMemoryError as err:
            _loaded["model"], _loaded["separator"] = None, None
            torch.cuda.empty_cache()
            raise EngineUnavailableError(
                "Not enough GPU memory for the best-quality AI model "
                "(close other programs that use the GPU, or use Colab)"
            ) from err

        report(0.9, "Preparing the stems")
        parts = {}
        for name, frames in outputs.items():
            part = resample(np.asarray(frames, dtype=np.float32).T, MODEL_RATE, sr)
            parts[name] = _fit(part, length)
        mix = _fit(np.repeat(audio, 2, axis=0) if channels == 1 else audio[:2], length)
        result = outputs_to_stems(parts, mix, stems)
        if channels == 1:
            result = {name: a.mean(axis=0, keepdims=True) for name, a in result.items()}
        report(1.0, "Done")
        return result
