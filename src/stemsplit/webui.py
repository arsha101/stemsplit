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
import os
import socket
import urllib.request
import webbrowser
from pathlib import Path

from stemsplit.audio import load_audio, save_audio
from stemsplit.cleanup import DEFAULT_KEEP_HOURS, clean_old, new_result_folder, uploads_dir
from stemsplit.config import get_colab_url, set_colab_url
from stemsplit.engines import ENGINES, EngineUnavailableError, get_engine
from stemsplit.separator import FOUR_STEMS, TWO_STEMS

MODE_LABELS = {
    "Vocals, drums, bass, other (4 stems)": 4,
    "Music & voice (2 stems)": 2,
}
ENGINE_LABELS = {
    "Auto: best AI on Google Colab, else on this laptop": "auto",
    "Google Colab only (best AI, fastest)": "colab",
    "This laptop only (best AI, slower than Colab)": "roformer",
    "This laptop, quick AI (Demucs, lower quality)": "demucs",
    "Classical DSP (no AI, rough)": "dsp",
}
QUALITY_LABELS = {
    "Normal": "normal",
    "Maximum (several passes, about 1.5-3x slower: best on Colab Pro)": "max",
}
ALL_STEMS = ("vocals", "drums", "bass", "other", "music")
COLAB_NOTEBOOK = (
    "https://colab.research.google.com/github/arsha101/stemsplit/blob/main/"
    "notebooks/stemsplit_colab.ipynb"
)
WHERE = {
    "colab": "Google Colab's GPU (best AI)",
    "laptop (roformer)": "this laptop (best AI)",
    "roformer": "this laptop (best AI)",
    "laptop (demucs)": "this laptop (Demucs AI)",
    "laptop (dsp)": "this laptop (classical DSP, rough)",
    "demucs": "this laptop (Demucs AI)",
    "dsp": "this laptop (classical DSP, rough)",
}

_settings = {"keep_hours": DEFAULT_KEEP_HOURS}

UI_INSTALL_HINT = 'The web page needs Gradio. Install it with:  pip install "stemsplit[ui]"'


def run_separation(
    audio_path: str | Path | None,
    mode_label: str,
    engine_name: str,
    out_root: str | Path,
    progress=None,
    fmt: str = "wav",
    info: dict | None = None,
    quality: str = "normal",
) -> list[Path]:
    """Separate one file and save the stems under ``out_root``; return their paths.

    If ``info`` is a dict, ``info["used"]`` and ``info["note"]`` tell where the
    song was separated and why Colab was skipped (for the Auto engine).
    """
    if not audio_path:
        raise ValueError("Please upload a song first.")
    stems = MODE_LABELS[mode_label] if mode_label in MODE_LABELS else int(mode_label)
    engine_name = ENGINE_LABELS.get(engine_name, engine_name)
    if engine_name not in ENGINES:
        raise ValueError(f"Unknown engine {engine_name!r}")

    audio, sr = load_audio(audio_path)
    quality = QUALITY_LABELS.get(quality, quality)
    engine = get_engine(engine_name, quality=quality)
    result = engine.separate(audio, sr, stems=stems, progress=progress)
    if info is not None:
        info["used"] = getattr(engine, "used", "") or engine_name
        info["note"] = getattr(engine, "note", "")
    folder = Path(out_root) / Path(audio_path).stem
    return [save_audio(folder / name, stem, sr, fmt=fmt) for name, stem in result.items()]


def api_separate(audio_file, stems, engine_name="roformer", quality="normal") -> list[str]:
    """The ``/separate`` endpoint that a computer calls when it uses this page on Colab.

    Runs only on the machine serving the page (``auto``/``colab`` are mapped to
    ``roformer`` so a Colab page never forwards songs elsewhere) and returns
    FLAC files, which are about half the size of WAV to download.
    """
    engine_name = str(engine_name or "roformer")
    if engine_name not in ("roformer", "demucs", "dsp"):
        engine_name = "roformer"
    out_root = new_result_folder("api-")
    path = audio_file if isinstance(audio_file, str) else getattr(audio_file, "name", audio_file)
    quality = quality if quality in QUALITY_LABELS.values() else "normal"
    paths = run_separation(
        path, str(int(stems)), engine_name, out_root, fmt="flac", quality=quality
    )
    return [str(p) for p in paths]


def colab_status(url: str) -> str:
    """Human-readable check of a Colab link."""
    if not url:
        return "No Colab link saved. Songs are separated on this laptop."
    if _page_title(url) == "stemsplit":
        return f"Connected to Colab at {url}"
    return (
        f"Saved {url}, but it does not answer right now. Is the Colab notebook running? "
        "Songs will be separated on this laptop until it does."
    )


def _page_title(url: str) -> str:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/config", timeout=8) as resp:
            return json.loads(resp.read().decode("utf-8", "replace")).get("title", "")
    except (OSError, ValueError):
        return ""


def build_app():
    """Create the Gradio app (does not start it)."""
    try:
        import gradio as gr
    except ImportError as err:
        raise ImportError(UI_INSTALL_HINT) from err

    def on_separate(audio_path, mode_label, engine_label, quality_label, progress=gr.Progress()):  # noqa: B008 (Gradio pattern)
        def report(fraction: float, message: str) -> None:
            progress(fraction, desc=message)

        clean_old(_settings["keep_hours"])
        out_root = new_result_folder()
        info: dict = {}
        try:
            paths = run_separation(
                audio_path,
                mode_label,
                engine_label,
                out_root,
                report,
                info=info,
                quality=quality_label,
            )
        except (ValueError, EngineUnavailableError, RuntimeError) as err:
            message = str(err)
            if ENGINE_LABELS.get(engine_label, engine_label) == "colab":
                message += ' Tip: choose "Auto" to use this laptop whenever Colab is not available.'
            raise gr.Error(message) from err
        by_name = {p.stem: str(p) for p in paths}
        players = [
            gr.update(value=by_name.get(name), visible=name in by_name) for name in ALL_STEMS
        ]
        where = WHERE.get(info.get("used", ""), info.get("used", ""))
        status = f"Separated on **{where}**."
        if info.get("note") and info.get("used") != "colab":
            status += f" (Colab was not used: {info['note']}.)"
        return [*players, [str(p) for p in paths], status]

    def on_save_link(url):
        try:
            saved = set_colab_url(url or "")
        except ValueError as err:  # e.g. the notebook's own address was pasted
            return gr.update(value=get_colab_url()), f"**Not saved.** {err}"
        return gr.update(value=saved), colab_status(saved)

    # Blue accents (buttons, selected options, progress bars).
    theme = gr.themes.Default(primary_hue="blue", secondary_hue="blue")
    blocks_options = {"title": "stemsplit"}
    if _accepts(gr.Blocks.__init__, "theme"):  # Gradio < 6 sets the theme here
        blocks_options["theme"] = theme

    with gr.Blocks(**blocks_options) as app:
        gr.Markdown(
            "# stemsplit\n"
            "Split a song into **vocals, drums, bass and other**, or into "
            "**music & voice**. The **Auto** engine uses the AI model on your "
            "Google Colab session when its link is saved below, and on this "
            "laptop otherwise."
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
                quality = gr.Radio(
                    list(QUALITY_LABELS),
                    value=next(iter(QUALITY_LABELS)),
                    label="Quality (AI engines)",
                )
                button = gr.Button("Separate", variant="primary")
                status = gr.Markdown()
                with gr.Accordion("Google Colab (free GPU)", open=False):
                    gr.Markdown(
                        "1. [Open the stemsplit Colab notebook](" + COLAB_NOTEBOOK + ") "
                        "and click **Runtime → Run all**.\n"
                        "2. Copy the `https://....gradio.live` link it prints.\n"
                        "3. Paste it here and press **Save link**."
                    )
                    link = gr.Textbox(
                        value=get_colab_url,
                        label="Colab link",
                        placeholder="https://xxxxxxxx.gradio.live",
                    )
                    save = gr.Button("Save link")
                    link_status = gr.Markdown(value=lambda: colab_status(get_colab_url()))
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
                gr.Markdown(
                    "Results are deleted after a day to save disk space: "
                    "download the stems you want to keep."
                )

        # Hidden endpoint used by other computers when this page runs on Colab.
        api_in = gr.File(visible=False)
        api_stems = gr.Number(value=4, visible=False)
        api_engine = gr.Textbox(value="roformer", visible=False)
        api_quality = gr.Textbox(value="normal", visible=False)
        api_out = gr.File(file_count="multiple", visible=False)
        api_button = gr.Button(visible=False)
        api_button.click(
            api_separate,
            inputs=[api_in, api_stems, api_engine, api_quality],
            outputs=api_out,
            api_name="separate",
        )

        def show_players(mode_label):
            wanted = FOUR_STEMS if MODE_LABELS[mode_label] == 4 else TWO_STEMS
            return [gr.update(visible=name in wanted) for name in ALL_STEMS]

        mode.change(show_players, inputs=mode, outputs=players)
        button.click(
            on_separate, inputs=[song, mode, engine, quality], outputs=[*players, files, status]
        )
        save.click(on_save_link, inputs=link, outputs=[link, link_status])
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
    parser.add_argument(
        "--keep-hours",
        type=float,
        default=DEFAULT_KEEP_HOURS,
        metavar="H",
        help="delete results older than H hours (default 24; 0 keeps everything)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="keep running in the foreground and show errors (used by the Colab notebook)",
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

    # Keep uploads and results in stemsplit's own folder, and clear out old ones.
    _settings["keep_hours"] = args.keep_hours
    os.environ.setdefault("GRADIO_TEMP_DIR", str(uploads_dir()))
    removed, freed = clean_old(args.keep_hours)
    if removed:
        print(f"Cleaned up {removed} old result(s), freeing {freed / 1e6:.0f} MB.")

    try:
        app = build_app()
    except ImportError as err:
        print(err)
        return 2
    if args.share:
        print(
            "Starting stemsplit. In a moment a public link ending in .gradio.live appears "
            "below: copy it into stemsplit on your laptop, or open it here.\n"
            "Keep this running while you use it."
        )
    else:
        print(
            f"Starting stemsplit at {_url(args.host, port)}\n"
            "Keep this window open while you use the page. Close it to stop stemsplit."
        )
    launch_options = {}
    if args.debug:
        launch_options["debug"] = True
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
