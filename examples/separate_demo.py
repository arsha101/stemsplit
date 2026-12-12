"""Make the synthetic demo song, separate it, and score each stem.

Run from the project folder:

    python examples/separate_demo.py

The demo song is generated in code (no copyright issues) and we know its true
stems, so we can measure how good the separation is with SDR (dB, higher is
better). Files are written to ``examples/output/``.
"""

from __future__ import annotations

import time
from pathlib import Path

from stemsplit.audio import save_audio
from stemsplit.demo import make_demo_song
from stemsplit.metrics import sdr
from stemsplit.separator import separate

SR = 44100
OUT = Path(__file__).parent / "output"


def main() -> None:
    mix, truth = make_demo_song(sr=SR, seconds=16.0, seed=0)
    save_audio(OUT / "demo_song", mix, SR)
    print(f"Demo song written to {OUT / 'demo_song.wav'}\n")

    for stems, label in ((4, "Four stems"), (2, "Music & voice")):
        start = time.perf_counter()
        result = separate(mix, SR, stems=stems)
        elapsed = time.perf_counter() - start
        print(f"{label} ({elapsed:.1f} s)")
        print(f"  {'stem':8s} {'SDR':>8s} {'raw mix':>9s}")
        for name, audio in result.items():
            reference = truth["vocals"] if name == "vocals" else None
            if name == "music":
                reference = sum(v for k, v in truth.items() if k != "vocals")
            if reference is None:
                reference = truth[name]
            print(f"  {name:8s} {sdr(reference, audio):7.1f}  {sdr(reference, mix):8.1f}")
            save_audio(OUT / label.lower().replace(" & ", "_").replace(" ", "_") / name, audio, SR)
        print()
    print("'raw mix' = score of doing nothing (using the whole song as the stem).")


if __name__ == "__main__":
    main()
