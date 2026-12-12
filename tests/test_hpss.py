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


def test_hpss_silence_has_no_nans():
    H, P = hpss_masks(np.zeros((65, 40)))
    assert not np.isnan(H).any() and not np.isnan(P).any()
    assert np.allclose(H + P, 1.0)
