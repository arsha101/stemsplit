"""Small settings file, for example to remember the Google Colab link.

Stored as JSON in ``~/.stemsplit/config.json``. The ``STEMSPLIT_CONFIG``
environment variable can point somewhere else, and ``STEMSPLIT_COLAB_URL``
overrides the saved Colab link.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlsplit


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


# Pages people paste by mistake instead of the link the running notebook prints.
NOTEBOOK_HOSTS = ("colab.research.google.com", "colab.google", "github.com", "drive.google.com")
WRONG_LINK_HINT = (
    "That is the address of the notebook itself, not the link stemsplit needs. "
    "In Colab, click Runtime > Run all and wait 2-3 minutes: the last cell prints a "
    "link ending in .gradio.live. Paste that one."
)


def is_notebook_url(url: str) -> bool:
    """True for the notebook's own page (Colab, GitHub, Drive) instead of its gradio.live link."""
    host = urlsplit(normalize_url(url)).hostname or ""
    return any(host == h or host.endswith("." + h) for h in NOTEBOOK_HOSTS)


def get_colab_url() -> str:
    """The Colab link to use, or an empty string if none is set (or the saved one is unusable)."""
    env = os.environ.get("STEMSPLIT_COLAB_URL", "")
    url = normalize_url(env) if env.strip() else load_config().get("colab_url", "")
    return "" if is_notebook_url(url) else url


def set_colab_url(url: str) -> str:
    """Save (or with an empty string, forget) the Colab link. Returns what was saved."""
    values = load_config()
    url = normalize_url(url)
    if url and is_notebook_url(url):
        raise ValueError(WRONG_LINK_HINT)
    if url:
        values["colab_url"] = url
    else:
        values.pop("colab_url", None)
    save_config(values)
    return url
