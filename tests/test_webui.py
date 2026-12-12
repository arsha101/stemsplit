import importlib.util
import sys

import numpy as np
import pytest

from stemsplit.audio import load_audio, save_audio
from stemsplit.demo import make_demo_song
from stemsplit.webui import MODE_LABELS, run_separation

SR = 22050


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    mix, _ = make_demo_song(sr=SR, seconds=3.0)
    return save_audio(tmp_path_factory.mktemp("in") / "track.wav", mix, SR)


def test_mode_labels_include_music_and_voice():
    assert MODE_LABELS == {
        "Vocals, drums, bass, other (4 stems)": 4,
        "Music & voice (2 stems)": 2,
    }


def test_run_separation_four(song, tmp_path):
    paths = run_separation(song, "Vocals, drums, bass, other (4 stems)", "dsp", tmp_path)
    assert [p.stem for p in paths] == ["vocals", "drums", "bass", "other"]
    assert all(p.exists() for p in paths)


def test_run_separation_music_voice(song, tmp_path):
    paths = run_separation(song, "Music & voice (2 stems)", "dsp", tmp_path)
    assert [p.stem for p in paths] == ["vocals", "music"]
    mix, _ = load_audio(song)
    total = sum(load_audio(p)[0] for p in paths)
    assert np.allclose(total, mix, atol=2e-3)


def test_run_separation_needs_a_file(tmp_path):
    with pytest.raises(ValueError, match="upload"):
        run_separation(None, "Music & voice (2 stems)", "dsp", tmp_path)


def test_build_app_without_gradio_gives_hint(monkeypatch):
    from stemsplit import webui

    monkeypatch.setitem(sys.modules, "gradio", None)
    with pytest.raises(ImportError, match=r'pip install "stemsplit\[ui\]"'):
        webui.build_app()


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="gradio not installed")
def test_build_app_with_gradio():
    from stemsplit import webui

    app = webui.build_app()
    assert app is not None
