import importlib.util
import socket

import numpy as np
import pytest
from helpers import hide_packages

from stemsplit import config
from stemsplit.demo import make_demo_song
from stemsplit.engines import ENGINES, get_engine
from stemsplit.engines.remote import (
    AutoEngine,
    ColabEngine,
    RemoteBusyError,
    RemoteUnavailableError,
    too_busy,
)
from stemsplit.metrics import sdr
from stemsplit.separator import separate

SR = 22050
needs_gradio = pytest.mark.skipif(
    importlib.util.find_spec("gradio") is None, reason="gradio not installed"
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def song():
    mix, _ = make_demo_song(sr=SR, seconds=3.0)
    return mix


@pytest.fixture(scope="module")
def fake_colab():
    """A real stemsplit web page on this computer, standing in for Colab."""
    pytest.importorskip("gradio")
    from stemsplit.webui import build_app

    app = build_app()
    port = _free_port()
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        prevent_thread_lock=True,
        quiet=True,
        show_error=True,
    )
    yield f"http://127.0.0.1:{port}/"
    app.close()


# --- settings ------------------------------------------------------------------


def test_colab_link_is_saved_and_cleaned(monkeypatch):
    assert config.get_colab_url() == ""
    assert config.set_colab_url("  abc123.gradio.live ") == "https://abc123.gradio.live/"
    assert config.get_colab_url() == "https://abc123.gradio.live/"
    monkeypatch.setenv("STEMSPLIT_COLAB_URL", "http://other.example:7860")
    assert config.get_colab_url() == "http://other.example:7860/"
    monkeypatch.delenv("STEMSPLIT_COLAB_URL")
    config.set_colab_url("")
    assert config.get_colab_url() == ""


# --- Colab engine ------------------------------------------------------------------


def test_engine_names_include_colab_and_auto():
    assert ENGINES == ("auto", "colab", "roformer", "demucs", "dsp")
    assert isinstance(get_engine("colab"), ColabEngine)
    assert isinstance(get_engine("auto"), AutoEngine)


def test_colab_without_link_explains_what_to_do(song):
    with pytest.raises(RemoteUnavailableError, match="Colab link"):
        ColabEngine().separate(song, SR)


def test_colab_unreachable_fails_fast(song):
    engine = ColabEngine(url=f"http://127.0.0.1:{_free_port()}/", connect_timeout=5)
    with pytest.raises(RemoteUnavailableError, match="reach"):
        engine.separate(song, SR)


@pytest.mark.parametrize(
    ("rank", "queue_size", "max_queue", "expected"),
    [(None, None, 1, False), (0, 1, 1, False), (1, 2, 1, True), (3, 4, 5, False)],
)
def test_too_busy(rank, queue_size, max_queue, expected):
    assert too_busy(rank, queue_size, max_queue) is expected


@needs_gradio
def test_colab_engine_round_trip(fake_colab, song):
    engine = ColabEngine(url=fake_colab, remote_engine="dsp")
    seen = []
    out = engine.separate(song, SR, stems=2, progress=lambda f, m: seen.append(m))
    assert tuple(out) == ("vocals", "music")
    local = separate(song, SR, stems=2)
    for name in out:
        assert out[name].shape == song.shape
        # Uploading rounds the song very slightly, so compare by agreement (SDR).
        assert sdr(local[name], out[name]) > 40.0
    assert any("Colab" in m for m in seen)
    assert len(seen) == len(set(seen)), "progress messages should not repeat"


@needs_gradio
def test_colab_engine_four_stems(fake_colab, song):
    out = ColabEngine(url=fake_colab, remote_engine="dsp").separate(song, SR, stems=4)
    assert tuple(out) == ("vocals", "drums", "bass", "other")


# --- Auto engine -------------------------------------------------------------------


def test_auto_uses_laptop_when_no_colab_link(song):
    engine = AutoEngine(fallback="dsp")
    messages = []
    out = engine.separate(song, SR, stems=2, progress=lambda f, m: messages.append(m))
    assert engine.used == "laptop (dsp)"
    assert np.allclose(out["vocals"], separate(song, SR, stems=2)["vocals"])
    assert any("this laptop" in m for m in messages)


def test_auto_falls_back_when_colab_is_busy(song, monkeypatch):
    def busy(self, *args, **kwargs):
        raise RemoteBusyError("Colab queue is full")

    monkeypatch.setattr(ColabEngine, "separate", busy)
    engine = AutoEngine(url="https://example.gradio.live/", fallback="dsp")
    engine.separate(song, SR)
    assert engine.used == "laptop (dsp)"
    assert "busy" in engine.note.lower() or "full" in engine.note.lower()


@needs_gradio
def test_auto_prefers_colab_when_available(fake_colab, song):
    engine = AutoEngine(url=fake_colab, fallback="dsp", remote_engine="dsp")
    engine.separate(song, SR, stems=2)
    assert engine.used == "colab"


def test_auto_without_ai_packages_ends_with_dsp(song, monkeypatch):

    hide_packages(monkeypatch, "audio_separator", "demucs")
    engine = AutoEngine()  # no Colab link, neither AI package "installed"
    out = engine.separate(song, SR, stems=2)
    assert engine.used == "laptop (dsp)"
    assert set(out) == {"vocals", "music"}


@needs_gradio
def test_auto_uses_laptop_while_colab_is_busy_with_another_song(fake_colab):
    """A second song that would have to wait for Colab goes to the laptop."""
    import threading

    long_song, _ = make_demo_song(sr=SR, seconds=90.0)  # keeps the fake Colab busy
    first = threading.Thread(
        target=ColabEngine(url=fake_colab, remote_engine="dsp").separate,
        args=(long_song, SR, 4),
    )
    first.start()
    try:
        import time

        time.sleep(2.0)  # the first song is now being separated
        second = AutoEngine(url=fake_colab, fallback="dsp", remote_engine="dsp", queue_wait=1.0)
        second.separate(long_song[:, : SR * 3], SR, stems=2)
        assert second.used == "laptop (dsp)"
        assert "busy" in second.note
    finally:
        first.join()


NOTEBOOK_PAGE = (
    "https://colab.research.google.com/github/arsha101/stemsplit/blob/main/"
    "notebooks/stemsplit_colab.ipynb"
)


@pytest.mark.parametrize(
    "url",
    [
        NOTEBOOK_PAGE,
        "colab.research.google.com/drive/abc",
        "https://github.com/arsha101/stemsplit/blob/main/notebooks/stemsplit_colab.ipynb",
    ],
)
def test_notebook_address_is_refused_with_a_hint(url):
    from stemsplit.config import get_colab_url, is_notebook_url, set_colab_url

    assert is_notebook_url(url)
    with pytest.raises(ValueError, match="gradio.live"):
        set_colab_url(url)
    assert get_colab_url() == ""


def test_real_links_are_not_mistaken_for_the_notebook():
    from stemsplit.config import is_notebook_url

    assert not is_notebook_url("https://0123abcd.gradio.live")
    assert not is_notebook_url("http://127.0.0.1:7860")


def test_a_notebook_address_saved_earlier_is_ignored(tmp_path):
    import json

    from stemsplit.config import config_path, get_colab_url

    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text(json.dumps({"colab_url": NOTEBOOK_PAGE + "/"}))
    assert get_colab_url() == ""


def test_colab_engine_explains_a_notebook_address():
    mix, _ = make_demo_song(sr=SR, seconds=1.0)
    with pytest.raises(RemoteUnavailableError, match="gradio.live"):
        ColabEngine(url=NOTEBOOK_PAGE).separate(mix, SR, stems=2)


def test_auto_with_a_notebook_address_uses_the_laptop():
    mix, _ = make_demo_song(sr=SR, seconds=1.0)
    engine = AutoEngine(url=NOTEBOOK_PAGE, fallback="dsp")
    engine.separate(mix, SR, stems=2)
    assert engine.used == "laptop (dsp)"
    assert "gradio.live" in engine.note


@needs_gradio
def test_colab_keeps_peaks_louder_than_full_scale(fake_colab, song):
    """FLAC can't hold peaks above 1.0, so the trip to Colab must not cut them off."""
    loud = song * (1.6 / np.abs(song).max())
    out = ColabEngine(url=fake_colab, remote_engine="dsp").separate(loud, SR, stems=2)
    total = out["vocals"] + out["music"]
    assert np.abs(total).max() > 1.5
    assert sdr(loud, total) > 40.0
