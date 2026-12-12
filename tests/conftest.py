import sys
from pathlib import Path

import pytest

# Make tests/helpers.py importable as `helpers`.
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Never read or write the real ~/.stemsplit settings during tests."""
    monkeypatch.setenv("STEMSPLIT_CONFIG", str(tmp_path / "stemsplit-config.json"))
    monkeypatch.delenv("STEMSPLIT_COLAB_URL", raising=False)
