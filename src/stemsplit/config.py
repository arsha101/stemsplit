"""Small settings file, for example to remember the Google Colab link.

Stored as JSON in ``~/.stemsplit/config.json``. The ``STEMSPLIT_CONFIG``
environment variable can point somewhere else, and ``STEMSPLIT_COLAB_URL``
overrides the saved Colab link.
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def config_path() -> Path:
    custom = os.environ.get("STEMSPLIT_CONFIG")
    return Path(custom) if custom else Path.home() / ".stemsplit" / "config.json"


def load_config() -> dict:
    try:
        return json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_config(values: dict) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2), encoding="utf-8")


def normalize_url(url: str) -> str:
    """Clean up a pasted link: trim spaces, add https:// and a trailing slash."""
    url = url.strip().strip('"').strip("'")
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url if url.endswith("/") else url + "/"


def get_colab_url() -> str:
    """The Colab link to use, or an empty string if none is set."""
    env = os.environ.get("STEMSPLIT_COLAB_URL", "")
    return normalize_url(env) if env.strip() else load_config().get("colab_url", "")


def set_colab_url(url: str) -> str:
    """Save (or with an empty string, forget) the Colab link. Returns what was saved."""
    values = load_config()
    url = normalize_url(url)
    if url:
        values["colab_url"] = url
    else:
        values.pop("colab_url", None)
    save_config(values)
    return url
