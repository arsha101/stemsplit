"""Run the AI engine on Google Colab's free GPU, with a laptop fallback.

How it works:

1. You open ``notebooks/stemsplit_colab.ipynb`` in Google Colab and press
   *Run all*. It installs stemsplit there and starts the web page with a public
   link such as ``https://xxxx.gradio.live``.
2. You give stemsplit that link once (web page: *Google Colab* box;
   command line: ``--colab-url``). It is remembered.
3. :class:`ColabEngine` uploads the song to that link, Demucs separates it on
   Colab's GPU, and the stems are downloaded back.
4. :class:`AutoEngine` tries Colab first. If no link is set, the link does not
   answer, the Colab queue is too long, or anything fails there, it separates
   the song on this computer instead: with Demucs if it is installed (uses the
   laptop GPU when there is one), otherwise with the classical DSP engine.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from stemsplit.audio import load_audio, resample, save_audio
from stemsplit.config import WRONG_LINK_HINT, get_colab_url, is_notebook_url
from stemsplit.engines import EngineUnavailableError, ProgressFn
from stemsplit.separator import FOUR_STEMS, TWO_STEMS

REMOTE_API = "/separate"


class RemoteUnavailableError(RuntimeError):
    """Colab could not be used (no link, not reachable, or it failed)."""


class RemoteBusyError(RemoteUnavailableError):
    """Colab is reachable but too busy right now."""


def too_busy(rank: int | None, queue_size: int | None, max_queue: int) -> bool:
    """True if there are at least ``max_queue`` jobs ahead of ours."""
    return rank is not None and rank >= max_queue


def _noop(_fraction: float, _message: str) -> None:
    pass


class ColabEngine:
    """Separate on a stemsplit page running in Google Colab (or any other host)."""

    name = "colab"

    def __init__(
        self,
        url: str | None = None,
        remote_engine: str = "roformer",
        quality: str = "normal",
        max_queue: int = 1,
        queue_wait: float = 5.0,
        connect_timeout: float = 20.0,
        timeout: float = 3600.0,
    ) -> None:
        self.url = url
        self.remote_engine = remote_engine
        self.quality = quality
        self.max_queue = max_queue
        self.queue_wait = queue_wait
        self.connect_timeout = connect_timeout
        self.timeout = timeout

    def _client(self, url: str, download_dir: str):
        try:
            from gradio_client import Client
        except ImportError as err:
            raise RemoteUnavailableError(
                'The Colab engine needs gradio_client: pip install "stemsplit[ui]"'
            ) from err
        try:
            return Client(
                url,
                verbose=False,
                analytics_enabled=False,
                download_files=download_dir,
                httpx_kwargs={"timeout": self.connect_timeout},
            )
        except Exception as err:  # network errors come in many types
            raise RemoteUnavailableError(
                f"Could not reach the Colab link {url} (is the notebook still running?)"
            ) from err

    def separate(
        self, audio: np.ndarray, sr: int, stems: int = 4, progress: ProgressFn | None = None
    ) -> dict[str, np.ndarray]:
        if stems not in (2, 4):
            raise ValueError(f"stems must be 2 or 4, got {stems!r}")
        outer = progress or _noop
        last = {"message": None}

        def report(fraction: float, message: str) -> None:  # skip repeated messages
            if message != last["message"]:
                last["message"] = message
                outer(fraction, message)

        url = self.url or get_colab_url()
        if url and is_notebook_url(url):
            raise RemoteUnavailableError(WRONG_LINK_HINT)
        if not url:
            raise RemoteUnavailableError(
                "No Colab link is set. Start the Colab notebook and paste its link."
            )
        audio = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        channels, length = audio.shape

        with tempfile.TemporaryDirectory(prefix="stemsplit-colab-") as tmp:
            report(0.02, "Connecting to Google Colab")
            client = self._client(url, tmp)
            from gradio_client import handle_file
            from gradio_client.utils import Status

            report(0.05, "Uploading the song to Colab")
            # FLAC can't hold peaks above 1.0: turn loud songs down for the trip
            # and the stems back up afterwards, so nothing is cut off.
            peak = float(np.abs(audio).max()) if audio.size else 0.0
            gain = peak if peak > 1.0 else 1.0
            song = save_audio(Path(tmp) / "song", audio / gain, sr, fmt="flac")
            job = client.submit(
                handle_file(str(song)),
                stems,
                self.remote_engine,
                self.quality,
                api_name=REMOTE_API,
            )
            start = time.monotonic()
            queued_since = None
            while not job.done():
                status = job.status()
                if status.code == Status.QUEUE_FULL:
                    job.cancel()
                    raise RemoteBusyError("the Colab queue is full")
                if status.code == Status.IN_QUEUE:
                    # Gradio's rank leaves out the song being processed, so also
                    # give up when we have simply been waiting too long.
                    queued_since = queued_since or time.monotonic()
                    waited = time.monotonic() - queued_since
                    if too_busy(status.rank, status.queue_size, self.max_queue):
                        job.cancel()
                        raise RemoteBusyError(
                            f"Colab is busy ({status.rank + 1} other song(s) ahead of yours)"
                        )
                    if waited > self.queue_wait:
                        job.cancel()
                        raise RemoteBusyError(
                            f"Colab is busy with another song (waited {waited:.0f} s)"
                        )
                    report(0.1, "Waiting for Colab")
                elif status.code in (Status.PROCESSING, Status.PROGRESS, Status.ITERATING):
                    report(0.3, "Separating on the Colab GPU")
                if time.monotonic() - start > self.timeout:
                    job.cancel()
                    raise RemoteUnavailableError(f"Colab took longer than {self.timeout:.0f} s")
                time.sleep(0.5)
            try:
                files = job.result()
            except Exception as err:
                raise RemoteUnavailableError(f"Colab could not separate the song: {err}") from err

            report(0.9, "Downloading the stems from Colab")
            stems_out = self._collect(files, stems, sr, channels, length)
            return {name: stem * gain for name, stem in stems_out.items()}

    @staticmethod
    def _collect(files, stems: int, sr: int, channels: int, length: int) -> dict[str, np.ndarray]:
        paths = {}
        for item in files or []:
            path = Path(item if isinstance(item, str) else item.get("path", ""))
            paths[path.stem] = path
        order = FOUR_STEMS if stems == 4 else TWO_STEMS
        missing = [name for name in order if name not in paths]
        if missing:
            raise RemoteUnavailableError(f"Colab did not return: {', '.join(missing)}")
        out = {}
        for name in order:
            stem, stem_sr = load_audio(paths[name])
            if stem_sr != sr:
                stem = resample(stem, stem_sr, sr)
            if stem.shape[0] != channels:
                stem = stem.mean(axis=0, keepdims=True) if channels == 1 else stem[:channels]
            stem = stem[:, :length]
            if stem.shape[1] < length:
                stem = np.pad(stem, ((0, 0), (0, length - stem.shape[1])))
            out[name] = np.ascontiguousarray(stem, dtype=np.float32)
        return out


class AutoEngine:
    """Colab first; this computer if Colab can't be used (Roformer, then Demucs, then DSP).

    After :meth:`separate`, ``used`` says where it ran (``"colab"``,
    ``"laptop (roformer)"``, ``"laptop (demucs)"`` or ``"laptop (dsp)"``) and
    ``note`` says why Colab (or a better engine) was skipped, if it was.
    """

    name = "auto"

    def __init__(
        self,
        url: str | None = None,
        fallback: str | tuple[str, ...] = ("roformer", "demucs"),
        **colab_options,
    ) -> None:
        self.quality = colab_options.get("quality", "normal")
        self.colab = ColabEngine(url=url, **colab_options)
        self.fallback = (fallback,) if isinstance(fallback, str) else tuple(fallback)
        self.used = ""
        self.note = ""

    def separate(
        self, audio: np.ndarray, sr: int, stems: int = 4, progress: ProgressFn | None = None
    ) -> dict[str, np.ndarray]:
        from stemsplit.engines import get_engine

        report = progress or _noop
        self.used, self.note = "", ""
        try:
            result = self.colab.separate(audio, sr, stems=stems, progress=report)
            self.used = "colab"
            return result
        except RemoteUnavailableError as err:
            self.note = str(err)
            report(0.0, f"Colab not used ({err}); separating on this laptop instead")

        for name in dict.fromkeys([*self.fallback, "dsp"]):
            try:
                engine = get_engine(name, quality=self.quality)
                result = engine.separate(audio, sr, stems=stems, progress=report)
            except EngineUnavailableError as err:
                self.note += f"; {name} could not run"
                report(0.0, f"{err} - trying the next option")
                continue
            self.used = f"laptop ({name})"
            return result
        raise RuntimeError("No separation engine could run")  # dsp always can
