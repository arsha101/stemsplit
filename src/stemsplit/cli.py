"""Command line interface: ``stemsplit song.mp3``."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from stemsplit import __version__
from stemsplit.audio import SUPPORTED_OUTPUT_FORMATS, load_audio, save_audio
from stemsplit.config import set_colab_url
from stemsplit.engines import ENGINES, QUALITIES, EngineUnavailableError, get_engine
from stemsplit.engines.remote import RemoteUnavailableError

MODES = {"four-stems": 4, "music-voice": 2}

EPILOG = """\
examples:
  stemsplit song.mp3                      vocals, drums, bass, other -> ./separated/song/
  stemsplit song.mp3 --mode music-voice   Music & voice: vocals + music (karaoke track)
  stemsplit *.wav -o stems --format flac  several songs, FLAC output
  stemsplit song.mp3 --colab-url https://xxxx.gradio.live
                                          use (and remember) your Google Colab session
  stemsplit song.mp3 --quality max        cleanest stems, about 1.5-3x slower
  stemsplit song.mp3 --engine roformer    best AI, on this computer only
  stemsplit song.mp3 --engine demucs      faster AI, on this computer only
  stemsplit song.mp3 --engine dsp         classical signal processing (no AI, rough)
  stemsplit --make-demo demo.wav          make a copyright-free test song
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stemsplit",
        description="Split songs into stems (vocals, drums, bass, other) or into "
        "music & voice with the best free AI models (Roformer), on Google Colab's GPU when a Colab "
        "link is saved and on this computer otherwise.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("inputs", nargs="*", type=Path, help="audio file(s) to separate")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("separated"),
        help="output folder (default: ./separated); one sub-folder per song",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=list(MODES),
        default="four-stems",
        help="four-stems: vocals/drums/bass/other (default); music-voice: vocals/music",
    )
    parser.add_argument(
        "-e",
        "--engine",
        choices=ENGINES,
        default="auto",
        help="auto (default): Colab GPU if available, else this computer; "
        "colab: Colab only; roformer: best AI on this computer; "
        "demucs: faster AI on this computer; dsp: classical, no AI",
    )
    parser.add_argument(
        "-Q",
        "--quality",
        choices=QUALITIES,
        default="normal",
        help="max: two AI passes per model, averaged, about 1.5-3x slower (best on Colab Pro)",
    )
    parser.add_argument(
        "--colab-url",
        metavar="URL",
        default=None,
        help="link printed by the stemsplit Colab notebook; saved for next time "
        '(use "" to forget it)',
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=SUPPORTED_OUTPUT_FORMATS,
        default="wav",
        help="output file format (default: wav)",
    )
    parser.add_argument(
        "--bass-cutoff",
        type=float,
        default=None,
        metavar="HZ",
        help="dsp only: highest bass frequency in Hz (default: 200)",
    )
    parser.add_argument(
        "--make-demo",
        type=Path,
        default=None,
        metavar="FILE",
        help="write a synthetic, copyright-free demo song to FILE and exit",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="only print output paths")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


class _Progress:
    def __init__(self, quiet: bool) -> None:
        self.quiet = quiet

    def __call__(self, fraction: float, message: str) -> None:
        if not self.quiet:
            print(f"  [{fraction * 100:3.0f}%] {message}", file=sys.stderr, flush=True)


def _make_demo(target: Path, quiet: bool) -> int:
    from stemsplit.demo import make_demo_song

    mix, _ = make_demo_song()
    path = save_audio(target, mix, 44100, fmt=target.suffix.lstrip(".") or "wav")
    if not quiet:
        print("Wrote demo song:", file=sys.stderr)
    print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.colab_url is not None:
        try:
            saved = set_colab_url(args.colab_url)
        except ValueError as err:
            print(f"stemsplit: error: {err}", file=sys.stderr)
            return 2
        if not args.quiet:
            print(f"Colab link saved: {saved}" if saved else "Colab link removed", file=sys.stderr)

    if args.make_demo is not None:
        return _make_demo(args.make_demo, args.quiet)
    if not args.inputs and args.colab_url is not None:
        return 0  # only saving the link
    if not args.inputs:
        parser.print_usage(sys.stderr)
        print("stemsplit: error: give at least one audio file", file=sys.stderr)
        return 2

    options = {}
    if args.bass_cutoff is not None:
        if args.engine != "dsp":
            print("stemsplit: --bass-cutoff only applies to the dsp engine", file=sys.stderr)
        else:
            options["bass_cutoff"] = args.bass_cutoff
    engine = get_engine(args.engine, quality=args.quality, **options)
    stems = MODES[args.mode]
    progress = _Progress(args.quiet)

    for path in args.inputs:
        if not path.is_file():
            print(f"stemsplit: error: file not found: {path}", file=sys.stderr)
            return 2
        try:
            audio, sr = load_audio(path)
        except RuntimeError as err:
            print(f"stemsplit: error: {err}", file=sys.stderr)
            return 2

        if not args.quiet:
            seconds = audio.shape[-1] / sr
            print(
                f"Separating {path.name} ({seconds:.1f} s, {args.engine} engine)", file=sys.stderr
            )
        start = time.perf_counter()
        try:
            result = engine.separate(audio, sr, stems=stems, progress=progress)
        except (EngineUnavailableError, RemoteUnavailableError) as err:
            print(f"stemsplit: error: {err}", file=sys.stderr)
            return 2
        used = getattr(engine, "used", "")
        if used and not args.quiet:
            note = f" (Colab not used: {engine.note})" if used != "colab" and engine.note else ""
            print(f"Separated on {used}{note}", file=sys.stderr)

        folder = args.output / path.stem
        for name, stem in result.items():
            print(save_audio(folder / name, stem, sr, fmt=args.format))
        if not args.quiet:
            print(f"Done in {time.perf_counter() - start:.1f} s -> {folder}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
