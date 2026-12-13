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
    # ...and never clean up (or fill) the real temp folder.
    from stemsplit import cleanup

    fake_temp = tmp_path / "system-temp"
    fake_temp.mkdir()
    monkeypatch.setattr(cleanup, "system_temp", lambda: fake_temp)
    monkeypatch.delenv("STEMSPLIT_WORK_DIR", raising=False)
