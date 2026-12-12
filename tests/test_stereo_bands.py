import numpy as np
from helpers import CFG, SR, _sine

from stemsplit.dsp.bands import bandpass_mask, lowpass_mask
from stemsplit.dsp.stereo import centre_mask
from stemsplit.stft import frequencies, stft

# --- Stereo centre cue -------------------------------------------------------


def test_centre_mask_detects_centre_and_side():
    s = _sine(500, seconds=0.5)
    centred = stft(np.stack([s, s]), CFG)
    left_only = stft(np.stack([s, np.zeros_like(s)]), CFG)
    active = np.abs(centred[0]) > np.abs(centred[0]).max() * 0.1
    assert centre_mask(centred)[active].mean() > 0.95
    assert centre_mask(left_only)[active].mean() < 0.05


def test_centre_mask_mono_is_all_ones():
    X = stft(_sine(500, seconds=0.2)[None], CFG)
    assert np.all(centre_mask(X) == 1.0)


def test_centre_mask_silence_is_finite():
    X = np.zeros((2, 65, 10), dtype=np.complex64)
    assert np.isfinite(centre_mask(X)).all()


# --- Frequency bands ----------------------------------------------------------


def test_lowpass_mask_shape_and_values():
    f = frequencies(SR, CFG)
    m = lowpass_mask(f, cutoff=200.0)
    assert m.shape == (len(f), 1)
    assert m[np.argmin(np.abs(f - 50)), 0] > 0.99
    assert m[np.argmin(np.abs(f - 1000)), 0] < 0.01


def test_bandpass_mask():
    f = frequencies(SR, CFG)
    m = bandpass_mask(f, 100.0, 8000.0)
    assert m[np.argmin(np.abs(f - 1000)), 0] > 0.99
    assert m[np.argmin(np.abs(f - 20)), 0] < 0.01
    assert m[np.argmin(np.abs(f - 10000)), 0] < 0.01
