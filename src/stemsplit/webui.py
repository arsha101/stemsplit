"""A small local web page for stemsplit (built with Gradio).

Start it with ``stemsplit-ui`` and open the address it prints (normally
http://127.0.0.1:7860). Upload a song, pick "4 stems" or "Music & voice", and
listen to or download each stem. Everything runs on your own computer.

Needs the ``ui`` extra: ``pip install "stemsplit[ui]"``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import socket
import tempfile
import urllib.request
import webbrowser
from pathlib import Path

from stemsplit.audio import load_audio, save_audio
from stemsplit.engines import ENGINES, EngineUnavailableError, get_engine
from stemsplit.separator import FOUR_STEMS, TWO_STEMS

MODE_LABELS = {
    "Vocals, drums, bass, other (4 stems)": 4,
    "Music & voice (2 stems)": 2,
}
ENGINE_LABELS = {
    "Classical DSP (no AI, default)": "dsp",
    "Demucs AI (optional, needs stemsplit[ai])": "demucs",
}
ALL_STEMS = ("vocals", "drums", "bass", "other", "music")

UI_INSTALL_HINT = 'The web page needs Gradio. Install it with:  pip install "stemsplit[ui]"'


def run_separation(
    audio_path: str | Path | None,
    mode_label: str,
    engine_name: str,
    out_root: str | Path,
    progress=None,
) -> list[Path]:
    """Separate one file and save the stems under ``out_root``; return their paths."""
    if not audio_path:
        raise ValueError("Please upload a song first.")
    stems = MODE_LABELS[mode_label]
    engine_name = ENGINE_LABELS.get(engine_name, engine_name)
    if engine_name not in ENGINES:
        raise ValueError(f"Unknown engine {engine_name!r}")

    audio, sr = load_audio(audio_path)
    result = get_engine(engine_name).separate(audio, sr, stems=stems, progress=progress)
    folder = Path(out_root) / Path(audio_path).stem
    return [save_audio(folder / name, stem, sr) for name, stem in result.items()]


def build_app():
    """Create the Gradio app (does not start it)."""
    try:
        import gradio as gr
    except ImportError as err:
        raise ImportError(UI_INSTALL_HINT) from err

    def on_separate(audio_path, mode_label, engine_label, progress=gr.Progress()):  # noqa: B008 (Gradio pattern)
        def report(fraction: float, message: str) -> None:
            progress(fraction, desc=message)

        out_root = tempfile.mkdtemp(prefix="stemsplit-")
        try:
            paths = run_separation(audio_path, mode_label, engine_label, out_root, report)
        except (ValueError, EngineUnavailableError, RuntimeError) as err:
            raise gr.Error(str(err)) from err
        by_name = {p.stem: str(p) for p in paths}
        players = [
            gr.update(value=by_name.get(name), visible=name in by_name) for name in ALL_STEMS
        ]
        return [*players, [str(p) for p in paths]]

    # Blue accents (buttons, selected options, progress bars).
    theme = gr.themes.Default(primary_hue="blue", secondary_hue="blue")
    blocks_options = {"title": "stemsplit"}
    if _accepts(gr.Blocks.__init__, "theme"):  # Gradio < 6 sets the theme here
        blocks_options["theme"] = theme

    with gr.Blocks(**blocks_options) as app:
        gr.Markdown(
            "# stemsplit\n"
            "Split a song into **vocals, drums, bass and other**, or into "
            "**music & voice**. The default engine uses classical signal "
            "processing (no AI), so expect some bleed between stems. "
            "Your audio never leaves this computer."
        )
        with gr.Row():
            with gr.Column():
                song = gr.Audio(label="Song", type="filepath", sources=["upload"])
                mode = gr.Radio(
                    list(MODE_LABELS), value=next(iter(MODE_LABELS)), label="What to split into"
                )
                engine = gr.Radio(
                    list(ENGINE_LABELS), value=next(iter(ENGINE_LABELS)), label="Engine"
                )
                button = gr.Button("Separate", variant="primary")
            with gr.Column():
                players = [
                    gr.Audio(
                        label=name.capitalize(),
                        type="filepath",
                        interactive=False,
                        visible=name in FOUR_STEMS,
                    )
                    for name in ALL_STEMS
                ]
                files = gr.File(label="Download all stems", file_count="multiple")

        def show_players(mode_label):
            wanted = FOUR_STEMS if MODE_LABELS[mode_label] == 4 else TWO_STEMS
            return [gr.update(visible=name in wanted) for name in ALL_STEMS]

        mode.change(show_players, inputs=mode, outputs=players)
        button.click(on_separate, inputs=[song, mode, engine], outputs=[*players, files])
    app.stemsplit_theme = theme
    return app


def _accepts(func, name: str) -> bool:
    """True if ``func`` has a parameter called ``name``."""
    return name in inspect.signature(func).parameters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stemsplit-ui", description="Open the stemsplit web page."
    )
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=7860, help="port (default 7860)")
    parser.add_argument(
        "--no-browser", action="store_true", help="don't open the page in a browser"
    )
    parser.add_argument(
        "--share", action="store_true", help="also create a temporary public Gradio link"
    )
    return parser


def _url(host: str, port: int) -> str:
    shown = "127.0.0.1" if host in ("0.0.0.0", "") else host
    return f"http://{shown}:{port}/"


def is_stemsplit_running(host: str, port: int) -> bool:
    """True if a stemsplit page is already being served at ``host:port``."""
    try:
        with urllib.request.urlopen(_url(host, port) + "config", timeout=2) as resp:
            return json.loads(resp.read().decode("utf-8", "replace")).get("title") == "stemsplit"
    except (OSError, ValueError):
        return False


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def _free_port(host: str) -> int:
    with socket.socket() as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    port = args.port

    if is_stemsplit_running(args.host, port):
        url = _url(args.host, port)
        print(f"stemsplit is already running at {url} - opening it in your browser.")
        if not args.no_browser:
            webbrowser.open(url)
        return 0
    if not _port_is_free(args.host, port):
        port = _free_port(args.host)
        print(f"Port {args.port} is used by another program; using port {port} instead.")

    try:
        app = build_app()
    except ImportError as err:
        print(err)
        return 2
    print(
        f"Starting stemsplit at {_url(args.host, port)}\n"
        "Keep this window open while you use the page. Close it to stop stemsplit."
    )
    launch_options = {}
    theme = getattr(app, "stemsplit_theme", None)
    if theme is not None and _accepts(app.launch, "theme"):  # Gradio 6+ sets it here
        launch_options["theme"] = theme
    app.launch(
        server_name=args.host,
        server_port=port,
        share=args.share,
        inbrowser=not args.no_browser,
        **launch_options,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
