import numpy as np
import pytest

from stemsplit.demo import STEM_NAMES, make_demo_song
from stemsplit.metrics import sdr
from stemsplit.separator import FOUR_STEMS, TWO_STEMS, separate

SR = 22050


@pytest.fixture(scope="module")
def demo():
    mix, truth = make_demo_song(sr=SR, seconds=12.0, seed=1)
    return mix, truth


@pytest.fixture(scope="module")
def four(demo):
    mix, _ = demo
    return separate(mix, SR, stems=4)


def test_demo_song_stems_sum_to_mix(demo):
    mix, truth = demo
    assert set(truth) == set(STEM_NAMES)
    assert np.allclose(sum(truth.values()), mix, atol=1e-5)


def test_stem_names(four, demo):
    assert tuple(four) == FOUR_STEMS == ("vocals", "drums", "bass", "other")
    two = separate(demo[0][:, : SR * 3], SR, stems=2)
    assert tuple(two) == TWO_STEMS == ("vocals", "music")


def test_stems_sum_back_to_mix(four, demo):
    mix, _ = demo
    for stem in four.values():
        assert stem.shape == mix.shape and stem.dtype == np.float32
    assert np.allclose(sum(four.values()), mix, atol=1e-3)


# Minimum SDR (dB) per stem on the demo song: a guard against quality regressions.
# Typical scores are about vocals 5, drums 5.5, bass 10, other 1.
MIN_SDR = {"vocals": 3.0, "drums": 4.0, "bass": 8.0, "other": 0.0}


def test_each_stem_beats_silence_and_the_raw_mix(four, demo):
    """Every estimated stem must be closer to the truth than silence (0 dB),
    clearly better than returning the whole mix, and not regress."""
    mix, truth = demo
    for name in FOUR_STEMS:
        score = sdr(truth[name], four[name])
        raw_mix = sdr(truth[name], mix)
        assert score > 0.0, f"{name}: {score:.1f} dB is worse than silence"
        assert score > raw_mix + 5.0, f"{name}: {score:.1f} dB vs raw mix {raw_mix:.1f} dB"
        assert score > MIN_SDR[name], f"{name}: {score:.1f} dB < {MIN_SDR[name]} dB"


def test_two_stem_vocals_match_four_stem_vocals(demo):
    mix = demo[0][:, : SR * 4]
    two = separate(mix, SR, stems=2)
    four = separate(mix, SR, stems=4)
    assert np.allclose(two["vocals"], four["vocals"], atol=1e-5)
    assert np.allclose(two["music"], mix - two["vocals"], atol=1e-3)


def test_bass_cutoff_moves_energy(demo):
    mix = demo[0][:, : SR * 4]
    low = separate(mix, SR, bass_cutoff=100.0)
    high = separate(mix, SR, bass_cutoff=400.0)
    assert np.sum(high["bass"] ** 2) > np.sum(low["bass"] ** 2)


def test_mono_input():
    mix, _ = make_demo_song(sr=SR, seconds=3.0)
    mono = mix[:1]
    out = separate(mono, SR)
    assert all(s.shape == mono.shape for s in out.values())
    assert np.allclose(sum(out.values()), mono, atol=1e-3)


def test_very_short_input():
    x = np.random.default_rng(0).standard_normal((2, 1000)).astype(np.float32) * 0.1
    out = separate(x, SR)
    assert all(s.shape == (2, 1000) for s in out.values())
    assert np.allclose(sum(out.values()), x, atol=1e-3)


def test_silence_gives_silence_and_no_nans():
    x = np.zeros((2, SR), dtype=np.float32)
    out = separate(x, SR)
    for s in out.values():
        assert np.isfinite(s).all()
        assert np.abs(s).max() == 0.0


def test_one_dimensional_input_is_treated_as_mono():
    x = np.zeros(SR // 2, dtype=np.float32)
    out = separate(x, SR)
    assert out["vocals"].shape == (1, SR // 2)


def test_progress_callback_reaches_one(demo):
    seen = []
    separate(demo[0][:, :SR], SR, progress=lambda frac, msg: seen.append(frac))
    assert seen and seen[-1] == pytest.approx(1.0)
    assert seen == sorted(seen)


def test_invalid_stem_count(demo):
    with pytest.raises(ValueError):
        separate(demo[0][:, :SR], SR, stems=3)
