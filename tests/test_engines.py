import numpy as np
import pytest
from helpers import hide_packages

from stemsplit.engines import ENGINES, EngineUnavailableError, get_engine
from stemsplit.engines.demucs_engine import sources_to_stems


def test_engine_names():
    assert ENGINES == ("auto", "colab", "roformer", "demucs", "dsp")


def test_unknown_engine():
    with pytest.raises(ValueError):
        get_engine("magic")


def test_dsp_engine_matches_separator():
    from stemsplit.separator import separate

    x = np.random.default_rng(0).standard_normal((2, 8000)).astype(np.float32) * 0.1
    a = get_engine("dsp").separate(x, 16000, stems=2)
    b = separate(x, 16000, stems=2)
    assert a.keys() == b.keys()
    assert np.allclose(a["vocals"], b["vocals"])


def test_demucs_missing_raises_friendly_error(monkeypatch):
    hide_packages(monkeypatch, "demucs")
    with pytest.raises(EngineUnavailableError, match=r'pip install "stemsplit\[ai\]"'):
        get_engine("demucs").separate(np.zeros((2, 100), np.float32), 44100, stems=4)


def test_sources_to_stems_four_and_two():
    names = ["drums", "bass", "other", "vocals"]
    sources = np.stack([np.full((2, 10), i + 1.0, dtype=np.float32) for i in range(4)])
    four = sources_to_stems(sources, names, stems=4, channels=2)
    assert tuple(four) == ("vocals", "drums", "bass", "other")
    assert four["vocals"][0, 0] == 4.0 and four["drums"][0, 0] == 1.0
    two = sources_to_stems(sources, names, stems=2, channels=2)
    assert tuple(two) == ("vocals", "music")
    assert two["music"][0, 0] == 1.0 + 2.0 + 3.0


def test_sources_to_stems_mono_output():
    sources = np.ones((4, 2, 10), dtype=np.float32)
    out = sources_to_stems(sources, ["drums", "bass", "other", "vocals"], stems=4, channels=1)
    assert out["vocals"].shape == (1, 10)


def test_demucs_gives_the_same_result_every_run():
    pytest.importorskip("demucs")
    from stemsplit.demo import make_demo_song

    mix, _ = make_demo_song(sr=44100, seconds=4.0)
    engine = get_engine("demucs")
    first = engine.separate(mix, 44100, stems=2)
    second = engine.separate(mix, 44100, stems=2)
    for name in first:
        assert np.allclose(first[name], second[name], atol=1e-5)
