"""The default engine: classical DSP (see :mod:`stemsplit.separator`)."""

from __future__ import annotations

import numpy as np

from stemsplit.separator import ProgressFn, separate


class DSPEngine:
    name = "dsp"

    def __init__(self, **settings: float) -> None:
        self.settings = settings  # e.g. bass_cutoff=150

    def separate(
        self, audio: np.ndarray, sr: int, stems: int = 4, progress: ProgressFn | None = None
    ) -> dict[str, np.ndarray]:
        return separate(audio, sr, stems=stems, progress=progress, **self.settings)
