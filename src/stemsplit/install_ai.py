"""Install the AI engines: ``stemsplit-install-ai`` (or ``python -m stemsplit.install_ai``).

It installs, into the Python that runs stemsplit:

1. PyTorch, if missing: the NVIDIA GPU build when ``nvidia-smi`` is found
   (Windows/Linux), otherwise the standard build.
2. Demucs (the fast AI engine).
3. audio-separator (runs the best-quality Roformer models) and what it needs.

audio-separator is installed without its own dependency list because two of its
pins break on new Pythons: ``diffq`` does not build on Windows/Python 3.14 (it is
only used by old Demucs models that stemsplit does not use), and ``beartype``
0.18 does not understand Python 3.14 (a newer one is installed there).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

AUDIO_SEPARATOR = "audio-separator==0.49.1"  # tested with stemsplit
SEPARATOR_NEEDS = [
    "audioop-lts>=0.2.1; python_version >= '3.13'",
    "beartype>=0.18.5,<0.19; python_version < '3.14'",
    "beartype>=0.22; python_version >= '3.14'",
    "einops>=0.7",
    "julius>=0.2",
    "librosa>=0.10",
    "audioread",
    "ml_collections",
    "onnx-weekly",
    "onnx2torch-py313>=1.6",
    "onnxruntime>=1.17",
    "packaging",
    "pydub>=0.25",
    "pyyaml",
    "requests>=2",
    "resampy>=0.4",
    "rotary-embedding-torch>=0.6.1,<0.7",
    "samplerate==0.1.0",
    "six>=1.16",
    "tqdm",
]
TORCH_GPU_INDEX = "https://download.pytorch.org/whl/cu130"


def _has(module: str) -> bool:
    try:
        __import__(module)
    except Exception:  # noqa: BLE001 - a broken install counts as missing
        return False
    return True


def plan(has_torch: bool, has_nvidia: bool, platform: str = sys.platform) -> list[list[str]]:
    """The pip commands to run (arguments after ``pip install``)."""
    steps = []
    if not has_torch:
        if has_nvidia and platform != "darwin":
            steps.append(["torch", "--index-url", TORCH_GPU_INDEX])
        else:
            steps.append(["torch"])
    steps.append(["demucs>=4.0"])
    steps.append(["--no-deps", AUDIO_SEPARATOR])
    steps.append(SEPARATOR_NEEDS)
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stemsplit-install-ai",
        description="Install stemsplit's AI engines (PyTorch, Demucs, Roformer models' runner).",
    )
    parser.add_argument("--dry-run", action="store_true", help="only print what would be run")
    args = parser.parse_args(argv)

    steps = plan(_has("torch"), shutil.which("nvidia-smi") is not None)
    for step in steps:
        command = [sys.executable, "-m", "pip", "install", "-q", *step]
        shown = " ".join(a if " " not in a and ";" not in a else f'"{a}"' for a in command[3:])
        print(f"pip {shown[:150]}{'...' if len(shown) > 150 else ''}", flush=True)
        if args.dry_run:
            continue
        if step is SEPARATOR_NEEDS:
            print(
                "  (pip may warn that audio-separator wants diffq or an older beartype: "
                "that is expected and harmless, see stemsplit/install_ai.py)",
                flush=True,
            )
        if subprocess.run(command, check=False).returncode != 0:
            print(
                "stemsplit-install-ai: that step failed; see the messages above.", file=sys.stderr
            )
            return 1
    if not args.dry_run:
        print(
            "AI engines installed. The first separation downloads the model "
            "(under 1 GB) into ~/.stemsplit/models."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
