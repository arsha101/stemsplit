"""REPET-SIM: separate what repeats (backing music) from what does not (voice).

Idea (Rafii & Pardo, 2012): most songs repeat their backing music (the same
chords and beats come back again and again), while the lead voice changes. For
every frame of the spectrogram, find the frames that look most similar to it
somewhere else in the song, and take their *median*. The median keeps what they
have in common (the repeating music) and drops what is different (the voice).
Whatever the median cannot explain is marked as foreground.
"""

from __future__ import annotations

import numpy as np

from stemsplit.dsp.masks import softmask

_FEATURE_BANDS = 128
_BLOCK = 256


def _pooled_features(mag: np.ndarray) -> np.ndarray:
    """Down-sample the frequency axis for a cheaper similarity search, then L2-normalise."""
    n_freqs, n_frames = mag.shape
    group = max(1, n_freqs // _FEATURE_BANDS)
    usable = (n_freqs // group) * group
    feats = mag[:usable].reshape(-1, group, n_frames).sum(axis=1)
    feats = np.sqrt(feats)  # compress loud bins so quiet parts still count
    norms = np.linalg.norm(feats, axis=0, keepdims=True)
    return (feats / np.maximum(norms, 1e-10)).astype(np.float32)


def repeating_model(
    mag: np.ndarray,
    sr: int,
    hop: int,
    k: int = 20,
    min_dist_s: float = 1.0,
    features: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate the repeating background magnitude (same shape as ``mag``).

    ``features`` (same shape as ``mag``) is what gets compared to find similar
    frames; by default ``mag`` itself. Passing a version where the voice is
    turned down (for example the off-centre part of a stereo mix) stops a sung
    note from "repeating" just because the same note is sung again later.
    """
    mag = np.asarray(mag, dtype=np.float32)
    _, n_frames = mag.shape
    min_dist = int(round(min_dist_s * sr / hop))
    min_dist = max(1, min(min_dist, n_frames // 4))
    k_eff = min(k, n_frames - (2 * min_dist - 1))
    if k_eff < 1:
        return mag.copy()  # too short to find repeats: treat everything as background

    feats = _pooled_features(mag if features is None else np.asarray(features, np.float32))
    mag_t = mag.T  # (frames, freqs) for fast gathering
    model = np.empty_like(mag)
    frame_idx = np.arange(n_frames)
    for start in range(0, n_frames, _BLOCK):
        stop = min(start + _BLOCK, n_frames)
        sims = feats[:, start:stop].T @ feats  # (block, frames)
        too_close = np.abs(frame_idx[start:stop, None] - frame_idx[None, :]) < min_dist
        sims[too_close] = -np.inf
        nearest = np.argpartition(-sims, k_eff - 1, axis=1)[:, :k_eff]  # (block, k)
        model[:, start:stop] = np.median(mag_t[nearest], axis=1).T
    return np.minimum(model, mag)


def repet_sim_mask(
    mag: np.ndarray,
    sr: int,
    hop: int,
    k: int = 20,
    min_dist_s: float = 1.0,
    margin: float = 1.0,
    power: float = 2.0,
    features: np.ndarray | None = None,
) -> np.ndarray:
    """Foreground (non-repeating) soft mask for a ``(freqs, frames)`` magnitude.

    Args:
        mag: Magnitude spectrogram.
        sr: Sample rate in Hz.
        hop: STFT hop size in samples.
        k: Number of similar frames to take the median over.
        min_dist_s: Similar frames must be at least this many seconds away,
            so a sustained note is not "repeated" by its own neighbours.
        margin: Larger values make the foreground mask stricter.
        power: Mask sharpness.
        features: Optional spectrogram used only to find similar frames
            (see :func:`repeating_model`).
    """
    background = repeating_model(mag, sr, hop, k=k, min_dist_s=min_dist_s, features=features)
    residual = np.maximum(np.asarray(mag, dtype=np.float32) - background, 0.0)
    return softmask(residual, margin * background, power=power, zero=0.0)
