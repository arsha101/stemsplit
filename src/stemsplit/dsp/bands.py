"""Smooth frequency crossovers.

A hard cut at, say, 200 Hz would sound harsh, so these masks fade over a
transition band with a raised-cosine curve (like a crossover in a speaker).
"""

from __future__ import annotations

import numpy as np


def lowpass_mask(freqs: np.ndarray, cutoff: float, slope_hz: float | None = None) -> np.ndarray:
    """1 below ``cutoff``, fading to 0 above it. Returns shape ``(freqs, 1)``.

    ``slope_hz`` is the width of the fade, centred on the cutoff
    (default: half the cutoff frequency).
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    width = float(slope_hz) if slope_hz else 0.5 * float(cutoff)
    lo = cutoff - width / 2
    pos = np.clip((freqs - lo) / max(width, 1e-9), 0.0, 1.0)
    mask = 0.5 * (1.0 + np.cos(np.pi * pos))
    return mask.astype(np.float32)[:, None]


def bandpass_mask(
    freqs: np.ndarray, low: float, high: float, slope_hz: float | None = None
) -> np.ndarray:
    """1 between ``low`` and ``high`` Hz with smooth edges. Shape ``(freqs, 1)``."""
    return lowpass_mask(freqs, high, slope_hz) * (1.0 - lowpass_mask(freqs, low, slope_hz))
