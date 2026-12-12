import numpy as np
from helpers import CFG, SR, _energy, _sine

from stemsplit.dsp.repet import repet_sim_mask
from stemsplit.stft import stft

# --- REPET-SIM ---------------------------------------------------------------


def test_repet_marks_non_repeating_part_as_foreground():
    # Background: a 0.5 s chord pattern repeated 8 times.
    sr = SR
    seconds = 4.0
    t = np.arange(int(sr * 0.5)) / sr
    bar = 0.2 * (
        np.sin(2 * np.pi * 220 * t) * (t < 0.25) + np.sin(2 * np.pi * 330 * t) * (t >= 0.25)
    )
    background = np.tile(bar, int(seconds / 0.5))
    # Foreground: a gliding "voice" that never repeats.
    tt = np.arange(len(background)) / sr
    voice = 0.2 * np.sin(2 * np.pi * (600 * tt + 60 * tt**2))

    X_mix = stft((background + voice)[None], CFG)[0]
    fg = repet_sim_mask(np.abs(X_mix), sr=sr, hop=CFG.hop, min_dist_s=0.4)
    assert fg.shape == X_mix.shape
    assert 0.0 <= fg.min() and fg.max() <= 1.0

    X_voice = stft(voice[None], CFG)[0]
    X_bg = stft(background[None], CFG)[0]
    voice_in_fg = _energy(X_voice, fg) / _energy(X_voice, 1.0)
    bg_in_fg = _energy(X_bg, fg) / _energy(X_bg, 1.0)
    assert voice_in_fg > 0.6
    assert bg_in_fg < 0.3


def test_repet_short_input_and_silence():
    fg = repet_sim_mask(np.abs(stft(_sine(300, seconds=0.05)[None], CFG)[0]), sr=SR, hop=CFG.hop)
    assert np.isfinite(fg).all()
    fg0 = repet_sim_mask(np.zeros((513, 30)), sr=SR, hop=CFG.hop)
    assert np.isfinite(fg0).all()
