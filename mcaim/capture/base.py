"""Capture interfaces.

A *poll* model rather than a callback model: at each decision tick the env asks
for the latest frame and drains buffered audio. Video needs no thread (we only
ever want the newest frame); audio does, because samples must be buffered
continuously or they are lost between ticks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import AudioChunk, Frame


class CaptureBackend(ABC):
    """Source of screen frames."""

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def grab(self) -> Frame | None:
        """Newest available frame, or None if nothing new since last call."""

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


class AudioBackend(ABC):
    """Source of game audio via OS loopback."""

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def poll(self) -> list[AudioChunk]:
        """All chunks captured since the previous call, oldest first."""

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
