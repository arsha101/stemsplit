"""Combine the DSP masks into stems.

Recipe (all masks are between 0 and 1, one value per time-frequency bin):

1. ``V``  vocal-likeness = REPET-SIM foreground (does not repeat)
          x stereo centre cue (mixed in the centre)
          x vocal band (about 120 Hz - 8 kHz)
2. ``H``, ``P``  harmonic / percussive split from HPSS
3. Everything that is not vocals (``1 - V``) is divided between:

   - drums = (1 - V) x P
   - bass  = (1 - V) x H x low-pass(bass cutoff)
   - other = (1 - V) x H x (1 - low-pass)

The masks add up to exactly 1 in every bin, so the stems always add up to the
original mix: nothing is lost, it is only redistributed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from stemsplit.dsp import (
    bandpass_mask,
    centre_mask,
    hpss_masks,
    lowpass_mask,
    repet_sim_mask,
    transient_mask,
)
from stemsplit.stft import STFTConfig, frequencies, istft, stft

FOUR_STEMS = ("vocals", "drums", "bass", "other")
TWO_STEMS = ("vocals", "music")

ProgressFn = Callable[[float, str], None]


@dataclass(frozen=True)
class Settings:
    """Tuning knobs for the DSP separator. The defaults suit most pop/rock songs."""

    n_fft: int | None = None  # None = 2048 at >= 32 kHz, 1024 below
    hop: int | None = None  # None = n_fft // 4
    bass_cutoff: float = 200.0
    vocal_low: float = 120.0
    vocal_high: float = 8000.0
    hpss_kernel: int = 31
    hpss_harmonic_bias: float = 1.0
    kick_crossover: float = 300.0  # below this, drums are found by sudden energy bursts
    kick_window: float = 1.0  # seconds of "steady level" a kick is compared with
    repet_k: int = 20
    repet_min_dist: float = 1.0
    repet_margin: float = 0.5
    centre_width: float = 0.5
    mask_power: float = 2.0

    def stft_config(self, sr: int) -> STFTConfig:
        n_fft = self.n_fft or (2048 if sr >= 32000 else 1024)
        return STFTConfig(n_fft=n_fft, hop=self.hop or n_fft // 4)


def _noop(_frac: float, _msg: str) -> None:
    pass


def compute_masks(
    X: np.ndarray,
    sr: int,
    cfg: STFTConfig,
    settings: Settings,
    stems: int,
    progress: ProgressFn = _noop,
) -> dict[str, np.ndarray]:
    """Return one ``(freqs, frames)`` mask per stem; the masks sum to 1."""
    mag = np.mean(np.abs(X), axis=0)
    freqs = frequencies(sr, cfg)

    band = bandpass_mask(freqs, settings.vocal_low, settings.vocal_high)
    progress(0.1, "Measuring stereo position")
    centre = centre_mask(X, width=settings.centre_width)
    # Look for repeats in the backing, not the voice: turn down what is
    # centred in the vocal band before comparing frames (stereo only).
    features = mag * (1.0 - 0.9 * centre * band) if X.shape[0] > 1 else None

    progress(0.2, "Finding repeating patterns (REPET-SIM)")
    foreground = repet_sim_mask(
        mag,
        sr,
        cfg.hop,
        k=settings.repet_k,
        min_dist_s=settings.repet_min_dist,
        margin=settings.repet_margin,
        power=settings.mask_power,
        features=features,
    )
    vocals = (foreground * centre * band).astype(np.float32)
    rest = 1.0 - vocals

    if stems == 2:
        return {"vocals": vocals, "music": rest}

    progress(0.55, "Splitting drums from tonal sounds (HPSS)")
    harmonic, percussive = hpss_masks(
        mag,
        kernel_harm=settings.hpss_kernel,
        kernel_perc=settings.hpss_kernel,
        power=settings.mask_power,
        harmonic_bias=settings.hpss_harmonic_bias,
    )
    # In the bass range, find the kick drum by its sudden bursts instead.
    # Only the low bins need this (a long median filter is slow), so skip the rest.
    kick_frames = max(3, int(settings.kick_window * sr / cfg.hop) | 1)
    below = lowpass_mask(freqs, settings.kick_crossover)
    n_low = int(np.count_nonzero(below[:, 0] > 0))
    kick = np.zeros_like(percussive)
    kick[:n_low] = transient_mask(mag[:n_low], kick_frames, power=settings.mask_power)
    percussive = percussive * (1.0 - below) + kick * below
    harmonic = 1.0 - percussive
    low = lowpass_mask(freqs, settings.bass_cutoff)
    return {
        "vocals": vocals,
        "drums": rest * percussive,
        "bass": rest * harmonic * low,
        "other": rest * harmonic * (1.0 - low),
    }


def separate(
    audio: np.ndarray,
    sr: int,
    stems: int = 4,
    settings: Settings | None = None,
    progress: ProgressFn | None = None,
    **overrides: float,
) -> dict[str, np.ndarray]:
    """Split ``audio`` into stems with classical DSP.

    Args:
        audio: ``(channels, samples)`` or ``(samples,)`` float array.
        sr: Sample rate in Hz.
        stems: 4 (vocals, drums, bass, other) or 2 (vocals, music) - the "Music & voice" mode.
        settings: Optional :class:`Settings`.
        progress: Optional callback ``progress(fraction, message)``.
        **overrides: Shortcut to change single settings, e.g. ``bass_cutoff=150``.

    Returns:
        ``{stem_name: (channels, samples) float32 array}``, in a fixed order.
    """
    if stems not in (2, 4):
        raise ValueError(f"stems must be 2 or 4, got {stems!r}")
    settings = replace(settings or Settings(), **overrides)
    report = progress or _noop

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[None]
    length = audio.shape[-1]
    cfg = settings.stft_config(sr)

    report(0.0, "Computing spectrogram")
    X = stft(audio, cfg)
    masks = compute_masks(X, sr, cfg, settings, stems, report)

    report(0.85, "Rebuilding audio for each stem")
    out = {name: istft(X * mask[None], length, cfg) for name, mask in masks.items()}
    report(1.0, "Done")
    return out
