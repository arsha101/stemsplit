"""Simple quality measure for separated stems."""

from __future__ import annotations

import numpy as np


def sdr(reference: np.ndarray, estimate: np.ndarray, eps: float = 1e-10) -> float:
    """Signal-to-distortion ratio in dB (higher is better).

    ``10 * log10(|reference|^2 / |reference - estimate|^2)``. 0 dB means the error
    is as loud as the stem itself; each +3 dB halves the error energy. Returning
    silence gives 0 dB, so a useful estimate must score above 0.
    """
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    n = min(ref.shape[-1], est.shape[-1])
    ref, est = ref[..., :n], est[..., :n]
    num = np.sum(ref**2)
    den = np.sum((ref - est) ** 2)
    return float(10 * np.log10((num + eps) / (den + eps)))
