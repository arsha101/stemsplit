import numpy as np
from helpers import CFG, _clicks, _energy, _sine

from stemsplit.dsp.hpss import hpss_masks
from stemsplit.stft import stft

# --- HPSS -------------------------------------------------------------------


def test_hpss_separates_sine_from_clicks():
    sine = _sine(1000)
    clicks = _clicks()
    X_mix = stft((sine + clicks)[None], CFG)[0]
    H, P = hpss_masks(np.abs(X_mix))
    assert np.allclose(H + P, 1.0)

    X_sine = stft(sine[None], CFG)[0]
    X_click = stft(clicks[None], CFG)[0]
    sine_in_h = _energy(X_sine, H) / _energy(X_sine, 1.0)
    click_in_p = _energy(X_click, P) / _energy(X_click, 1.0)
    assert sine_in_h > 0.8
    assert click_in_p > 0.6


def test_transient_mask_finds_kick_over_held_bass():
    from stemsplit.dsp.hpss import transient_mask

    sr, seconds = 22050, 4.0
    t = np.arange(int(sr * seconds)) / sr
    bass = 0.3 * np.sin(2 * np.pi * 55 * t)
    kick = np.zeros_like(t)
    kick_len = int(0.2 * sr)
    tk = np.arange(kick_len) / sr
    hit = 0.8 * np.sin(2 * np.pi * 60 * tk) * np.exp(-tk * 20)
    for start in range(0, len(t) - kick_len, sr):  # one kick per second
        kick[start : start + kick_len] += hit
    X_mix = stft((bass + kick)[None], CFG)[0]
    mask = transient_mask(np.abs(X_mix), kernel=87)
    kick_share = _energy(stft(kick[None], CFG)[0], mask) / _energy(stft(kick[None], CFG)[0], 1.0)
    bass_share = _energy(stft(bass[None], CFG)[0], mask) / _energy(stft(bass[None], CFG)[0], 1.0)
    assert kick_share > 0.4
    assert bass_share < 0.15


def test_hpss_harmonic_bias_shrinks_percussive_mask():
    mag = np.abs(stft((_sine(1000) + _clicks())[None], CFG)[0])
    _, p1 = hpss_masks(mag)
    _, p2 = hpss_masks(mag, harmonic_bias=2.0)
    assert p2.sum() < p1.sum()


def test_hpss_silence_has_no_nans():
    H, P = hpss_masks(np.zeros((65, 40)))
    assert not np.isnan(H).any() and not np.isnan(P).any()
    assert np.allclose(H + P, 1.0)
