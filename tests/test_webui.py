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


@pytest.fixture
def fake_server():
    """A tiny local HTTP server whose /config returns a chosen title."""
    import http.server
    import json
    import threading

    state = {"title": "stemsplit"}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"title": state["title"]}).encode()
            self.send_response(200 if self.path == "/config" else 404)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], state
    server.shutdown()


def test_parser_defaults_open_the_browser():
    from stemsplit import webui

    args = webui.build_parser().parse_args([])
    assert args.port == 7860 and args.host == "127.0.0.1" and not args.no_browser
    assert webui.build_parser().parse_args(["--no-browser"]).no_browser


def test_detects_running_stemsplit(fake_server):
    from stemsplit import webui

    port, state = fake_server
    assert webui.is_stemsplit_running("127.0.0.1", port)
    state["title"] = "some other app"
    assert not webui.is_stemsplit_running("127.0.0.1", port)


def test_nothing_running_on_a_free_port():
    import socket

    from stemsplit import webui

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert not webui.is_stemsplit_running("127.0.0.1", port)


def test_main_opens_existing_page_instead_of_crashing(fake_server, monkeypatch, capsys):
    from stemsplit import webui

    port, _ = fake_server
    opened = []
    monkeypatch.setattr(webui.webbrowser, "open", opened.append)
    monkeypatch.setattr(webui, "build_app", lambda: pytest.fail("must not start a second copy"))
    assert webui.main(["--port", str(port)]) == 0
    assert opened == [f"http://127.0.0.1:{port}/"]
    assert "already running" in capsys.readouterr().out


def test_main_uses_another_port_when_taken_by_other_app(fake_server, monkeypatch):
    from stemsplit import webui

    port, state = fake_server
    state["title"] = "some other app"
    launched = {}

    class FakeApp:
        def launch(self, **kwargs):
            launched.update(kwargs)

    monkeypatch.setattr(webui, "build_app", FakeApp)
    assert webui.main(["--port", str(port), "--no-browser"]) == 0
    assert launched["server_port"] != port
    assert launched["inbrowser"] is False


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="gradio not installed")
def test_build_app_with_gradio():
    from stemsplit import webui

    app = webui.build_app()
    assert app is not None


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="gradio not installed")
def test_page_uses_a_blue_theme():
    from stemsplit import webui

    theme = webui.build_app().stemsplit_theme
    blue_500 = "#3b82f6"
    assert theme.primary_500 == blue_500
    assert theme.secondary_500 == blue_500


def test_main_passes_theme_to_launch_when_supported(monkeypatch):
    from stemsplit import webui

    launched = {}

    class FakeApp:
        stemsplit_theme = "blue-theme"

        def launch(self, server_name, server_port, share, inbrowser, theme=None):
            launched["theme"] = theme

    monkeypatch.setattr(webui, "build_app", FakeApp)
    monkeypatch.setattr(webui, "is_stemsplit_running", lambda host, port: False)
    monkeypatch.setattr(webui, "_port_is_free", lambda host, port: True)
    assert webui.main(["--no-browser"]) == 0
    assert launched["theme"] == "blue-theme"


def test_notebook_options_are_accepted():
    """The Colab notebook starts the page with these options; they must all exist."""
    import json
    import re
    from pathlib import Path

    from stemsplit.webui import build_parser

    notebook = Path(__file__).parents[1] / "notebooks" / "stemsplit_colab.ipynb"
    code = "".join(
        "".join(cell["source"])
        for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        if cell["cell_type"] == "code"
    )
    calls = re.findall(r"main\((\[.*?\])\)", code)
    assert calls, "the notebook should call stemsplit.webui.main"
    for call in calls:
        args = build_parser().parse_args(json.loads(call))
        assert args.share and args.no_browser and args.debug


def test_debug_is_passed_to_launch(monkeypatch):
    from stemsplit import webui

    launched = {}

    class FakeApp:
        def launch(self, **kwargs):
            launched.update(kwargs)

    monkeypatch.setattr(webui, "build_app", lambda: FakeApp())
    monkeypatch.setattr(webui, "is_stemsplit_running", lambda *a, **k: False)
    monkeypatch.setattr(webui, "_port_is_free", lambda *a, **k: True)
    assert webui.main(["--no-browser", "--debug", "--port", "7999"]) == 0
    assert launched["debug"] is True
    launched.clear()
    assert webui.main(["--no-browser", "--port", "7999"]) == 0
    assert "debug" not in launched
