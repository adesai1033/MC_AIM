"""Windows capture: bettercam for video, WASAPI loopback for audio.
[CANNOT BE EXECUTED ON THE macOS DEV MACHINE]

Imports are deferred into ``start()`` so this module is importable (and the
backend registry testable) on macOS.

Video uses ``bettercam`` rather than the brief's ``DXcam``: DXcam is
unmaintained, bettercam is the maintained fork with a compatible API. Both are
Desktop Duplication API wrappers, so ``grab()`` returns None when the screen
has not changed since the last call -- that is normal, not an error, and the
caller must reuse its previous frame.

Audio uses ``soundcard``'s loopback microphone, which is the WASAPI loopback
path. The recorder runs on its own thread because samples must be buffered
continuously; dropping the gap between ticks would lose the hit ding outright.
"""

from __future__ import annotations

import threading
from queue import Empty, Queue

import numpy as np

from ..config import AudioConfig, CaptureConfig
from ..types import AudioChunk, Frame, now_ns
from .base import AudioBackend, CaptureBackend


class BettercamCapture(CaptureBackend):
    def __init__(self, cfg: CaptureConfig):
        self.cfg = cfg
        self._cam = None
        self._last: Frame | None = None

    def start(self) -> None:
        try:
            import bettercam
        except ImportError as exc:  # pragma: no cover - Windows only
            raise RuntimeError(
                "bettercam is required for Windows capture: pip install '.[windows]'"
            ) from exc
        self._cam = bettercam.create(output_idx=self.cfg.monitor, output_color="RGB")
        region = self.cfg.region
        # A persistent capture thread keeps the newest frame hot; we sample it
        # at tick rate rather than blocking on the Desktop Duplication call.
        self._cam.start(region=region, target_fps=0, video_mode=False)

    def stop(self) -> None:
        if self._cam is not None:
            self._cam.stop()
            self._cam = None

    def grab(self) -> Frame | None:
        if self._cam is None:
            return None
        arr = self._cam.get_latest_frame()
        if arr is None:
            return self._last  # unchanged screen: reuse, do not stall the loop
        self._last = Frame(t_ns=now_ns(), image=np.ascontiguousarray(arr))
        return self._last


class WasapiLoopbackAudio(AudioBackend):
    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        self._queue: Queue[AudioChunk] = Queue(maxsize=256)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        try:
            import soundcard  # noqa: F401
        except ImportError as exc:  # pragma: no cover - Windows only
            raise RuntimeError(
                "soundcard is required for WASAPI loopback: pip install '.[windows]'"
            ) from exc
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="wasapi-loopback", daemon=True)
        self._thread.start()

    def _run(self) -> None:  # pragma: no cover - Windows only
        import soundcard as sc

        speaker = (
            sc.get_microphone(self.cfg.device, include_loopback=True)
            if self.cfg.device
            else sc.get_microphone(str(sc.default_speaker().name), include_loopback=True)
        )
        with speaker.recorder(samplerate=self.cfg.sample_rate,
                              channels=self.cfg.channels,
                              blocksize=self.cfg.block_size) as rec:
            while not self._stop.is_set():
                data = rec.record(numframes=self.cfg.block_size)
                chunk = AudioChunk(
                    t_ns=now_ns(),
                    samples=np.asarray(data, dtype=np.float32),
                    sample_rate=self.cfg.sample_rate,
                )
                try:
                    self._queue.put_nowait(chunk)
                except Exception:
                    pass  # queue full: drop oldest audio rather than stall capture

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def poll(self) -> list[AudioChunk]:
        out: list[AudioChunk] = []
        while True:
            try:
                out.append(self._queue.get_nowait())
            except Empty:
                break
        return out
