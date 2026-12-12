"""Harmonic / percussive source separation (HPSS).

Idea (Fitzgerald, 2010): on a spectrogram, sustained notes form *horizontal*
lines (steady in time), while drum hits form *vertical* lines (short, but
spread over many frequencies). A median filter along time keeps the horizontal
lines and removes the vertical ones; a median filter along frequency does the
opposite. Comparing the two gives a mask for each part.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from stemsplit.dsp.masks import softmask


def hpss_masks(
    mag: np.ndarray,
    kernel_harm: int = 31,
    kernel_perc: int = 31,
    power: float = 2.0,
    harmonic_bias: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(harmonic_mask, percussive_mask)`` for a ``(freqs, frames)`` magnitude.

    Args:
        mag: Magnitude spectrogram.
        kernel_harm: Median filter length along time, in frames.
        kernel_perc: Median filter length along frequency, in bins.
        power: Mask sharpness (2 = Wiener-like).
        harmonic_bias: Above 1, unclear bins lean towards harmonic, so only
            clearly percussive sound reaches the drums.

    The two masks always add up to 1.
    """
    mag = np.asarray(mag, dtype=np.float32)
    harm = median_filter(mag, size=(1, kernel_harm), mode="reflect")
    perc = median_filter(mag, size=(kernel_perc, 1), mode="reflect")
    h_mask = softmask(harmonic_bias * harm, perc, power=power, zero=0.5)
    return h_mask, (1.0 - h_mask).astype(np.float32)


def transient_mask(
    mag: np.ndarray, kernel: int, margin: float = 1.0, power: float = 2.0
) -> np.ndarray:
    """Mask for sudden bursts of energy (e.g. a kick drum) against a steady level.

    In the bass range a kick drum only covers a few frequency bins, so the
    frequency-direction median of :func:`hpss_masks` misses it. Instead, compare
    each bin with its own long-term median over ``kernel`` frames: a kick jumps
    well above it, a held bass note does not.
    """
    mag = np.asarray(mag, dtype=np.float32)
    steady = median_filter(mag, size=(1, kernel), mode="reflect")
    burst = np.maximum(mag - steady, 0.0)
    return softmask(burst, margin * steady, power=power, zero=0.0)
