"""Use stemsplit from your own Python code.

python examples/python_api.py path/to/song.mp3
"""

from __future__ import annotations

import sys
from pathlib import Path

from stemsplit.audio import load_audio, save_audio
from stemsplit.separator import Settings, separate


def main(path: str) -> None:
    audio, sr = load_audio(path)  # (channels, samples) float32

    # Music & voice: two stems, "vocals" and "music".
    stems = separate(audio, sr, stems=2)

    # Four stems with a custom setting: let the bass stem go up to 150 Hz only.
    settings = Settings(bass_cutoff=150.0)
    four = separate(
        audio,
        sr,
        stems=4,
        settings=settings,
        progress=lambda frac, msg: print(f"{frac:4.0%} {msg}"),
    )

    out = Path("separated") / Path(path).stem
    for name, stem in {**stems, **four}.items():
        print("wrote", save_audio(out / name, stem, sr))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python examples/python_api.py SONG")
    main(sys.argv[1])
