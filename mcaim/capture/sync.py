"""Resampling three asynchronous streams onto one decision tick.

Frames arrive at whatever rate the grabber manages (~60Hz), audio in blocks of
~21ms at 48kHz/1024, and input state is known locally and exactly. At each tick
``t`` the sampler takes:

  * the newest frame with ``t_frame <= t``   (never a future frame)
  * audio events in ``(t - tick, t]``        (half-open, so no double counting)
  * input state as of ``t``

Frame *age* is tracked and reported, because it is a real quantity for a
projectile weapon: acting on a 40ms-stale frame against a target strafing at
4.3 blocks/s is a systematic lead error, not random noise.
"""

from __future__ import annotations

from collections import deque
from typing import Generic, TypeVar

from ..types import AudioEvent, Frame

T = TypeVar("T")


class TimestampedRing(Generic[T]):
    """Bounded ring of (t_ns, item), assumed appended in non-decreasing time."""

    def __init__(self, maxlen: int = 256) -> None:
        self._items: deque[tuple[int, T]] = deque(maxlen=maxlen)

    def append(self, t_ns: int, item: T) -> None:
        self._items.append((t_ns, item))

    def latest_at_or_before(self, t_ns: int) -> tuple[int, T] | None:
        for ts, item in reversed(self._items):
            if ts <= t_ns:
                return ts, item
        return None

    def between(self, t0_ns: int, t1_ns: int) -> list[T]:
        """Items in the half-open interval (t0, t1]."""
        return [item for ts, item in self._items if t0_ns < ts <= t1_ns]

    def drop_before(self, t_ns: int) -> None:
        while self._items and self._items[0][0] < t_ns:
            self._items.popleft()

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()


class StreamSync:
    """Aligns frames and audio events to decision ticks."""

    def __init__(self, tick_ns: int, frame_ring: int = 16, event_ring: int = 512) -> None:
        self.tick_ns = tick_ns
        self.frames: TimestampedRing[Frame] = TimestampedRing(frame_ring)
        self.events: TimestampedRing[AudioEvent] = TimestampedRing(event_ring)
        self._last_tick_ns: int | None = None
        self.dropped_frames = 0
        self._seen_frames = 0

    def push_frame(self, frame: Frame) -> None:
        self._seen_frames += 1
        self.frames.append(frame.t_ns, frame)

    def push_events(self, events: list[AudioEvent]) -> None:
        for ev in events:
            self.events.append(ev.t_ns, ev)

    def sample(self, t_ns: int) -> tuple[Frame | None, list[AudioEvent], int]:
        """Return (frame, events_since_last_tick, frame_age_ns) for tick ``t_ns``."""
        hit = self.frames.latest_at_or_before(t_ns)
        frame, age = (None, 0)
        if hit is not None:
            ts, frame = hit
            age = t_ns - ts

        window_start = self._last_tick_ns if self._last_tick_ns is not None else t_ns - self.tick_ns
        events = self.events.between(window_start, t_ns)
        self._last_tick_ns = t_ns

        # Retain a little history for late-arriving audio, discard the rest.
        self.events.drop_before(t_ns - 5 * self.tick_ns)
        return frame, events, age

    def reset(self) -> None:
        self.frames.clear()
        self.events.clear()
        self._last_tick_ns = None
        self.dropped_frames = 0
        self._seen_frames = 0
