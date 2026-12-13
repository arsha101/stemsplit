import sys

import numpy as np

from stemsplit.stft import STFTConfig

SR = 22050
CFG = STFTConfig(n_fft=1024, hop=256)


def _sine(freq, seconds=2.0, sr=SR, amp=0.3):
    t = np.arange(int(sr * seconds)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def _clicks(seconds=2.0, sr=SR, every=0.25, amp=0.8):
    x = np.zeros(int(sr * seconds))
    x[:: int(sr * every)] = amp
    return x


def _energy(X, mask):
    return float(np.sum((np.abs(X) * mask) ** 2))


def hide_packages(monkeypatch, *names):
    """Make ``import name`` (and ``import name.anything``) fail, as if not installed.

    Sub-modules that are already loaded are hidden too: otherwise
    ``from demucs.apply import ...`` would still work after a test that really
    used Demucs.
    """
    for name in names:
        for loaded in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            monkeypatch.setitem(sys.modules, loaded, None)
        monkeypatch.setitem(sys.modules, name, None)
