import importlib.util
import socket

import numpy as np
import pytest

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
    app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True)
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
    assert ENGINES == ("auto", "colab", "demucs", "dsp")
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


def test_auto_without_demucs_ends_with_dsp(song, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "demucs", None)
    engine = AutoEngine()  # no Colab link, Demucs "not installed"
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
