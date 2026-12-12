"""Separation engines.

* ``auto`` (default): Google Colab's GPU if a Colab link is set and Colab
  answers in time; otherwise this computer (Demucs if installed, else DSP).
* ``colab``: only Google Colab (see ``notebooks/stemsplit_colab.ipynb``).
* ``demucs``: Meta's Demucs neural network on this computer. Needs
  ``pip install "stemsplit[ai]"`` (PyTorch, about 2 GB) and downloads model
  weights on first use.
* ``dsp``: classical signal processing, no AI, light dependencies.

Every engine has the same method::

    engine.separate(audio, sr, stems=4, progress=None) -> dict[str, np.ndarray]
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

ENGINES = ("auto", "colab", "demucs", "dsp")

ProgressFn = Callable[[float, str], None]


class EngineUnavailableError(RuntimeError):
    """The engine needs packages that are not installed."""


class Engine(Protocol):
    name: str

    def separate(
        self, audio: np.ndarray, sr: int, stems: int = 4, progress: ProgressFn | None = None
    ) -> dict[str, np.ndarray]: ...


def get_engine(name: str, **options: object) -> Engine:
    """Return the engine called ``name`` (see :data:`ENGINES`)."""
    if name == "dsp":
        from stemsplit.engines.dsp import DSPEngine

        return DSPEngine(**options)
    if name in ("auto", "colab"):
        from stemsplit.engines.remote import AutoEngine, ColabEngine

        return (AutoEngine if name == "auto" else ColabEngine)(**options)
    if name == "demucs":
        from stemsplit.engines.demucs_engine import DemucsEngine

        return DemucsEngine(**options)
    raise ValueError(f"Unknown engine {name!r}; choose one of {', '.join(ENGINES)}")


__all__ = ["ENGINES", "Engine", "EngineUnavailableError", "get_engine"]
