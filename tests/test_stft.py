import numpy as np
import pytest
from helpers import CFG, SR

from stemsplit.stft import frequencies, istft, stft

# --- STFT -------------------------------------------------------------------


@pytest.mark.parametrize("length", [500, 4096, 22050])
def test_stft_istft_reconstructs(length):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, length)).astype(np.float32) * 0.1
    X = stft(x, CFG)
    assert X.ndim == 3 and X.shape[0] == 2 and X.shape[1] == CFG.n_fft // 2 + 1
    y = istft(X, length, CFG)
    assert y.shape == x.shape
    assert np.max(np.abs(y - x)) < 1e-4


def test_frequencies_axis():
    f = frequencies(SR, CFG)
    assert f[0] == 0 and f[-1] == pytest.approx(SR / 2)
    assert len(f) == CFG.n_fft // 2 + 1
