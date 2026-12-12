"""Stereo centre cue.

Lead vocals (and usually bass and kick) are mixed in the centre: the same
signal, at the same level, in the left and right channels. Other instruments are
often panned to one side. For each time-frequency bin we measure how alike the
two channels are:

    c = 2 * Re(L * conj(R)) / (|L|^2 + |R|^2)

``c`` is 1 when L and R are identical, 0 when one side is silent, and negative
when they are out of phase. It is the classic idea behind "karaoke" vocal
removers (which subtract L - R), but used here as a soft mask instead.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d


def centre_mask(X: np.ndarray, width: float = 0.5, smooth: int = 3) -> np.ndarray:
    """How "centred" each bin of a ``(channels, freqs, frames)`` STFT is (0..1).

    Args:
        X: Complex STFT. Mono input (one channel) returns all ones, since every
            mono sound is by definition "in the centre".
        width: Bins with similarity ``c`` below ``1 - width`` get 0, rising
            linearly to 1 at ``c = 1``. Smaller is stricter.
        smooth: Average the statistics over this many frames to reduce noise.
    """
    X = np.asarray(X)
    if X.shape[0] < 2:
        return np.ones(X.shape[1:], dtype=np.float32)
    left, right = X[0], X[1]
    cross = 2.0 * np.real(left * np.conj(right)).astype(np.float64)
    power = (np.abs(left) ** 2 + np.abs(right) ** 2).astype(np.float64)
    if smooth > 1:
        cross = uniform_filter1d(cross, smooth, axis=-1)
        power = uniform_filter1d(power, smooth, axis=-1)
    peak = max(float(power.max(initial=0.0)), 1e-20)
    similarity = np.where(power > peak * 1e-12, cross / np.maximum(power, 1e-30), 0.0)
    mask = np.clip((similarity - (1.0 - width)) / width, 0.0, 1.0)
    return mask.astype(np.float32)
