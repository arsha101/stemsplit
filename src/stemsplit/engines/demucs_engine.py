"""Optional AI engine using Demucs (https://github.com/adefossez/demucs).

Demucs is a neural network trained on thousands of songs. It is much cleaner
than the DSP engine, but needs PyTorch (a large download) and is slow without a
GPU. Install it with ``pip install "stemsplit[ai]"``.
"""

from __future__ import annotations

import random

import numpy as np

from stemsplit.audio import resample
from stemsplit.engines import EngineUnavailableError, ProgressFn
from stemsplit.separator import FOUR_STEMS, TWO_STEMS

INSTALL_HINT = (
    'The Demucs engine is not installed. Install it with:  pip install "stemsplit[ai]"  '
    "(downloads PyTorch, about 2 GB), or use the default engine: --engine dsp"
)


def sources_to_stems(
    sources: np.ndarray, names: list[str], stems: int, channels: int
) -> dict[str, np.ndarray]:
    """Map Demucs outputs ``(sources, 2, samples)`` to stemsplit's stem names.

    Extra Demucs sources (e.g. guitar/piano in 6-source models) go into ``other``.
    For the Music & voice mode everything except vocals is summed into ``music``.
    """
    by_name = dict(zip(names, sources, strict=True))
    vocals = by_name["vocals"]
    if stems == 2:
        music = sum(v for k, v in by_name.items() if k != "vocals")
        out = {"vocals": vocals, "music": music}
        order = TWO_STEMS
    else:
        other = sum(v for k, v in by_name.items() if k not in ("vocals", "drums", "bass"))
        out = {"vocals": vocals, "drums": by_name["drums"], "bass": by_name["bass"], "other": other}
        order = FOUR_STEMS
    result = {}
    for name in order:
        audio = np.asarray(out[name], dtype=np.float32)
        if channels == 1:
            audio = audio.mean(axis=0, keepdims=True)
        result[name] = audio
    return result


class DemucsEngine:
    name = "demucs"

    def __init__(self, model: str = "htdemucs", device: str | None = None, shifts: int = 1):
        self.model_name = model
        self.device = device
        self.shifts = shifts
        self._model = None

    def _load(self):
        try:
            import torch
            from demucs.apply import apply_model
            from demucs.pretrained import get_model
        except ImportError as err:
            raise EngineUnavailableError(INSTALL_HINT) from err
        if self._model is None:
            self._model = get_model(self.model_name)
            self._model.eval()
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        return torch, apply_model, device

    def separate(
        self, audio: np.ndarray, sr: int, stems: int = 4, progress: ProgressFn | None = None
    ) -> dict[str, np.ndarray]:
        if stems not in (2, 4):
            raise ValueError(f"stems must be 2 or 4, got {stems!r}")
        report = progress or (lambda _f, _m: None)
        audio = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        channels, length = audio.shape

        report(0.0, "Loading Demucs model (first run downloads it)")
        torch, apply_model, device = self._load()
        model = self._model
        model_sr = int(model.samplerate)

        stereo = np.repeat(audio, 2, axis=0) if channels == 1 else audio[:2]
        stereo = resample(stereo, sr, model_sr)
        wav = torch.from_numpy(np.ascontiguousarray(stereo))
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        wav = (wav - mean) / std

        report(0.1, f"Separating with Demucs on {device}")

        def run(on: str):
            with torch.no_grad():
                return apply_model(
                    model,
                    wav[None],
                    device=on,
                    shifts=self.shifts,
                    split=True,
                    overlap=0.25,
                    progress=False,
                )[0]

        # Demucs shifts the song by a random amount; a fixed seed makes every run
        # give the same result (on Colab and on the laptop alike).
        state = random.getstate()
        random.seed(0)
        try:
            sources = run(device)
        except torch.cuda.OutOfMemoryError:
            # Small laptop GPUs (e.g. 4 GB) can run out of memory: use the CPU.
            torch.cuda.empty_cache()
            report(0.1, "GPU memory full - continuing on the processor (slower)")
            random.seed(0)
            sources = run("cpu")
        finally:
            random.setstate(state)
        sources = (sources * std + mean).cpu().numpy()

        report(0.9, "Resampling stems")
        sources = np.stack([resample(s, model_sr, sr) for s in sources])
        sources = sources[..., :length]
        if sources.shape[-1] < length:
            sources = np.pad(sources, ((0, 0), (0, 0), (0, length - sources.shape[-1])))
        result = sources_to_stems(sources, list(model.sources), stems, channels)
        report(1.0, "Done")
        return result
