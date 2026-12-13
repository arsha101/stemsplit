"""Where the web page keeps its working files, and removing old ones.

Everything the web page writes (uploaded songs and separated stems) goes into
one folder of its own, ``<temp>/stemsplit`` (or ``STEMSPLIT_WORK_DIR``), so
cleaning up can never touch another program's files. Results older than
``keep_hours`` are deleted when the page starts and after each separation.

Result folders from older stemsplit versions (``<temp>/stemsplit-xxxxxxxx``)
are cleaned up the same way. Gradio's shared cache (``<temp>/gradio``) is left
alone, because other Gradio apps use it too.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from pathlib import Path

DEFAULT_KEEP_HOURS = 24.0
OLD_RESULT_FOLDER = re.compile(r"^stemsplit-(api-)?[a-z0-9_]{8}$")


def system_temp() -> Path:
    """Windows/macOS/Linux temp folder, where older stemsplit versions left results."""
    return Path(tempfile.gettempdir())


def work_dir() -> Path:
    env = os.environ.get("STEMSPLIT_WORK_DIR", "").strip()
    return Path(env) if env else system_temp() / "stemsplit"


def results_dir() -> Path:
    return work_dir() / "results"


def uploads_dir() -> Path:
    """Gradio's upload and download files for stemsplit (used as ``GRADIO_TEMP_DIR``)."""
    return work_dir() / "gradio"


def new_result_folder(prefix: str = "song-") -> Path:
    folder = results_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=folder))


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _newest_change(path: Path) -> float:
    times = [path.stat().st_mtime]
    if path.is_dir():
        times += [f.stat().st_mtime for f in path.rglob("*")]
    return max(times)


def clean_old(keep_hours: float = DEFAULT_KEEP_HOURS, now: float | None = None) -> tuple[int, int]:
    """Delete stemsplit's working files older than ``keep_hours``.

    Returns ``(items removed, bytes freed)``. ``keep_hours <= 0`` keeps everything.
    Files that are in use (e.g. a song playing) are skipped and tried again later.
    """
    if keep_hours <= 0:
        return 0, 0
    cutoff = (time.time() if now is None else now) - keep_hours * 3600
    candidates = []
    for folder in (results_dir(), uploads_dir()):
        if folder.is_dir():
            candidates += list(folder.iterdir())
    temp = system_temp()
    if temp.is_dir():
        candidates += [p for p in temp.iterdir() if p.is_dir() and OLD_RESULT_FOLDER.match(p.name)]

    removed, freed = 0, 0
    for item in candidates:
        try:
            if _newest_change(item) >= cutoff:
                continue
            size = _size(item)
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        except OSError:  # in use or already gone: leave it for next time
            continue
        removed += 1
        freed += size
    return removed, freed
