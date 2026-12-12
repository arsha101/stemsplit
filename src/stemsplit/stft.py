"""Short-time Fourier transform (STFT) helpers.

A spectrogram cuts the signal into short overlapping frames and takes the
spectrum of each one, giving an array shaped ``(channels, freqs, frames)``.
All separation in stemsplit happens by scaling the bins of this array (masking)
and turning it back into sound with the inverse STFT.

The inverse uses weighted overlap-add, so ``istft(stft(x))`` gives back ``x``
(up to float rounding) for any window and hop that overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import get_window


@dataclass(frozen=True)
class STFTConfig:
    """Frame size (``n_fft``), step between frames (``hop``) and window name."""

    n_fft: int = 2048
    hop: int = 512
    window: str = "hann"

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1


def _window(cfg: STFTConfig) -> np.ndarray:
    return get_window(cfg.window, cfg.n_fft, fftbins=True).astype(np.float32)


def frequencies(sr: int, cfg: STFTConfig = STFTConfig()) -> np.ndarray:
    """Centre frequency in Hz of each STFT bin."""
    return np.fft.rfftfreq(cfg.n_fft, d=1.0 / sr)


def stft(x: np.ndarray, cfg: STFTConfig = STFTConfig()) -> np.ndarray:
    """STFT of ``(channels, samples)`` audio -> complex ``(channels, freqs, frames)``."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    pad = cfg.n_fft // 2
    n = x.shape[-1] + 2 * pad
    n_frames = max(1, int(np.ceil((n - cfg.n_fft) / cfg.hop)) + 1)
    total = (n_frames - 1) * cfg.hop + cfg.n_fft
    padded = np.pad(x, ((0, 0), (pad, total - x.shape[-1] - pad)))

    frames = sliding_window_view(padded, cfg.n_fft, axis=-1)[:, :: cfg.hop, :]
    spec = np.fft.rfft(frames * _window(cfg), axis=-1)  # (C, T, F)
    return np.ascontiguousarray(spec.transpose(0, 2, 1)).astype(np.complex64)


def istft(X: np.ndarray, length: int, cfg: STFTConfig = STFTConfig()) -> np.ndarray:
    """Inverse of :func:`stft`; returns ``(channels, length)`` float32 audio."""
    X = np.asarray(X)
    if X.ndim == 2:
        X = X[None]
    channels, _, n_frames = X.shape
    win = _window(cfg)
    frames = np.fft.irfft(X.transpose(0, 2, 1), n=cfg.n_fft, axis=-1) * win  # (C, T, n_fft)

    total = (n_frames - 1) * cfg.hop + cfg.n_fft
    out = np.zeros((channels, total), dtype=np.float64)
    norm = np.zeros(total, dtype=np.float64)
    win_sq = win.astype(np.float64) ** 2
    for i in range(n_frames):
        start = i * cfg.hop
        out[:, start : start + cfg.n_fft] += frames[:, i, :]
        norm[start : start + cfg.n_fft] += win_sq
    out /= np.where(norm > 1e-8, norm, 1.0)

    pad = cfg.n_fft // 2
    y = out[:, pad : pad + length]
    if y.shape[-1] < length:
        y = np.pad(y, ((0, 0), (0, length - y.shape[-1])))
    return y.astype(np.float32)
