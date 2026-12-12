"""Soft (Wiener-style) masks."""

from __future__ import annotations

import numpy as np

_TINY = 1e-12


def softmask(x: np.ndarray, ref: np.ndarray, power: float = 2.0, zero: float = 0.5) -> np.ndarray:
    """Share of ``x`` in ``x + ref``, computed as ``x**p / (x**p + ref**p)``.

    A higher ``power`` makes the decision harder (closer to 0 or 1). Bins where
    both inputs are zero (silence) get the value ``zero`` instead of NaN.
    """
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    ref = np.maximum(np.asarray(ref, dtype=np.float64), 0.0)
    scale = max(float(x.max(initial=0.0)), float(ref.max(initial=0.0)), _TINY)
    xp = (x / scale) ** power
    rp = (ref / scale) ** power
    den = xp + rp
    out = np.where(den > _TINY, xp / np.maximum(den, _TINY), zero)
    return out.astype(np.float32)
