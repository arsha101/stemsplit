"""Best-quality AI engine: Roformer models, run with the ``audio-separator`` package.

* Music & voice (2 stems): **MelBand Roformer Kim FT2 Bleedless** by unwa, a
  version of Kimberley Jensen's MelBand Roformer (about 12.6 dB vocal SDR on the
  MUSDB18 benchmark, against about 9.9 dB for Demucs ``htdemucs``) trained
  further to keep music out of the voice. Picked by ear over the original, a
  fuller-voice model and a de-reverbed voice. ``music`` is the song minus the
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

MODELS = {2: "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt", 4: "BS-Roformer-SW.ckpt"}
MODEL_LABELS = {2: "MelBand Roformer Kim FT2 Bleedless (voice)", 4: "BS-Roformer SW (4 stems)"}
MODEL_RATE = 44100
QUALITIES = ("normal", "max")
# Maximum quality: voice models whose results are averaged. Only the voice
# model: blending in another model (BS-Roformer ep 368) brought some music back
# into the voice, and the Bleedless model alone sounded cleaner.
MAX_VOICE_MODELS = (MODELS[2],)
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
    """Roformer models; ``quality="max"`` trades time for cleaner stems.

    Maximum quality:

    * every model runs twice, on the song and on a copy with left and right
      swapped (then swapped back), and the two are averaged: errors that differ
      between the runs partly cancel out;
    * for four stems, the voice is taken out first and BS-Roformer SW splits
      only the music into drums, bass and other (less voice leaking into them).
    """

    name = "roformer"

    def __init__(
        self,
        models: dict[int, str] | None = None,
        half_precision: bool = True,
        quality: str = "normal",
    ):
        if quality not in QUALITIES:
            raise ValueError(f"quality must be one of {', '.join(QUALITIES)}, got {quality!r}")
        self.models = {**MODELS, **(models or {})}
        self.half_precision = half_precision
        self.quality = quality

    def _separator(self, model: str, overlap: int | None = None):
        try:
            import torch
            from audio_separator.separator import Separator
        except ImportError as err:
            raise EngineUnavailableError(INSTALL_HINT) from err
        key = f"{model}|{overlap}"
        if _loaded["model"] != key:
            _loaded["model"], _loaded["separator"] = None, None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            folder = model_dir()
            folder.mkdir(parents=True, exist_ok=True)
            options = {}
            if overlap is not None:
                options["mdxc_params"] = {
                    "segment_size": 256,
                    "override_model_segment_size": False,
                    "batch_size": None,
                    "overlap": overlap,
                    "pitch_shift": 0,
                }
            separator = Separator(
                log_level=logging.WARNING,
                model_file_dir=str(folder),
                sample_rate=MODEL_RATE,
                use_autocast=self.half_precision and torch.cuda.is_available(),
                **options,
            )
            # audio-separator turns down any song or stem louder than this
            # threshold. It only accepts values up to 1.0 when created, and hands
            # the value to the model at load_model(), so raise it in between.
            separator.normalization_threshold = NO_LEVEL_CHANGE
            separator.load_model(model)
            _loaded["model"], _loaded["separator"] = key, separator
        return _loaded["separator"], torch

    def prepare(self) -> None:
        """Download (if needed) every model this quality uses, e.g. at the start of the notebook."""
        names = list(self.models.values())
        if self.quality == "max":
            names += list(MAX_VOICE_MODELS)
        for model in dict.fromkeys(names):
            self._separator(model)

    def _run(self, model: str, overlap: int | None, stereo: np.ndarray) -> dict[str, np.ndarray]:
        """One model on ``(2, samples)`` audio at 44.1 kHz; returns lower-case names."""
        separator, _ = self._separator(model, overlap)
        out = _run_model(separator, np.ascontiguousarray(stereo.T))
        return {n.lower(): np.asarray(a, dtype=np.float32).T for n, a in out.items()}

    def _run_both_ways(self, model, overlap, stereo) -> dict[str, np.ndarray]:
        """Average of the song and its left/right-swapped copy (swapped back)."""
        first = self._run(model, overlap, stereo)
        swapped = self._run(model, overlap, np.ascontiguousarray(stereo[::-1]))
        length = min(a.shape[-1] for a in [*first.values(), *swapped.values()])
        return {
            name: (first[name][:, :length] + swapped[name][::-1, :length]) / 2
            for name in first
            if name in swapped
        }

    def _plan(self, stems: int) -> list[str]:
        if self.quality == "normal":
            return [MODEL_LABELS[stems]]
        steps = [
            f"the voice, pass with model {i + 1} of {len(MAX_VOICE_MODELS)}"
            if len(MAX_VOICE_MODELS) > 1
            else "the voice (two passes)"
            for i in range(len(MAX_VOICE_MODELS))
        ]
        return steps + (["drums, bass and other from the music"] if stems == 4 else [])

    def _separate_model_rate(self, stereo: np.ndarray, stems: int, report) -> dict:
        steps = self._plan(stems)
        minutes = stereo.shape[-1] / MODEL_RATE / 60

        def step(i: int) -> None:
            report(
                0.1 + 0.8 * i / len(steps),
                f"Step {i + 1} of {len(steps)}: {steps[i]} ({minutes:.1f} min of audio)",
            )

        if self.quality == "normal":
            step(0)
            return self._run(self.models[stems], None, stereo)

        voices = []
        for i, model in enumerate(MAX_VOICE_MODELS):
            step(i)
            voices.append(self._run_both_ways(model, None, stereo)["vocals"])
        length = min(v.shape[-1] for v in voices)
        vocals = np.mean([v[:, :length] for v in voices], axis=0)
        if stems == 2:
            return {"vocals": vocals}
        step(len(MAX_VOICE_MODELS))
        music = stereo[:, :length] - vocals
        parts = self._run_both_ways(self.models[4], None, music)
        # Whatever the four-stem model still calls "voice" in the music is
        # left-over sound the voice models rejected: keep it in "other".
        leftover_voice = parts.pop("vocals", None)
        if leftover_voice is not None:
            parts["other_leftover"] = leftover_voice
        return {"vocals": vocals, **parts}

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

        report(0.05, "Loading the AI model (the first time downloads it, under 1 GB)")
        separator, torch = self._separator(
            self.models[stems] if self.quality == "normal" else MAX_VOICE_MODELS[0]
        )
        try:
            outputs = self._separate_model_rate(stereo, stems, report)
        except torch.cuda.OutOfMemoryError as err:
            _loaded["model"], _loaded["separator"] = None, None
            torch.cuda.empty_cache()
            raise EngineUnavailableError(
                "Not enough GPU memory for the best-quality AI model "
                "(close other programs that use the GPU, or use Colab)"
            ) from err

        report(0.92, "Preparing the stems")
        parts = {}
        for name, frames in outputs.items():
            parts[name] = _fit(resample(frames, MODEL_RATE, sr), length)
        mix = _fit(np.repeat(audio, 2, axis=0) if channels == 1 else audio[:2], length)
        result = outputs_to_stems(parts, mix, stems)
        if channels == 1:
            result = {name: a.mean(axis=0, keepdims=True) for name, a in result.items()}
        report(1.0, "Done")
        return result
