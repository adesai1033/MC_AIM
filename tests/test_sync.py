import numpy as np

from mcaim.capture.sync import StreamSync, TimestampedRing
from mcaim.types import AudioEvent, AudioEventKind, Frame

MS = 1_000_000


def _frame(t_ns: int) -> Frame:
    return Frame(t_ns=t_ns, image=np.zeros((4, 4, 3), dtype=np.uint8))


def test_ring_returns_latest_at_or_before():
    ring: TimestampedRing[str] = TimestampedRing()
    for t, v in ((10, "a"), (20, "b"), (30, "c")):
        ring.append(t, v)
    assert ring.latest_at_or_before(25)[1] == "b"
    assert ring.latest_at_or_before(30)[1] == "c"
    assert ring.latest_at_or_before(5) is None


def test_ring_never_returns_a_future_item():
    """Sampling must never hand back a frame from after the decision instant."""
    ring: TimestampedRing[str] = TimestampedRing()
    ring.append(100, "future")
    assert ring.latest_at_or_before(50) is None


def test_between_is_half_open():
    """(t0, t1] -- so consecutive ticks never double-count one event."""
    ring: TimestampedRing[str] = TimestampedRing()
    for t, v in ((10, "a"), (20, "b"), (30, "c")):
        ring.append(t, v)
    assert ring.between(10, 30) == ["b", "c"]
    assert ring.between(9, 10) == ["a"]


def test_consecutive_windows_partition_events():
    ring: TimestampedRing[str] = TimestampedRing()
    for t in range(1, 11):
        ring.append(t, str(t))
    first = ring.between(0, 5)
    second = ring.between(5, 10)
    assert set(first) & set(second) == set(), "windows must not overlap"
    assert len(first) + len(second) == 10, "windows must not drop events"


def test_ring_is_bounded():
    ring: TimestampedRing[int] = TimestampedRing(maxlen=3)
    for t in range(10):
        ring.append(t, t)
    assert len(ring) == 3


def test_sync_reports_frame_age():
    sync = StreamSync(tick_ns=50 * MS)
    sync.push_frame(_frame(1000 * MS))
    _, _, age = sync.sample(1030 * MS)
    assert age == 30 * MS


def test_sync_event_window_follows_previous_tick():
    sync = StreamSync(tick_ns=50 * MS)
    sync.push_frame(_frame(1000 * MS))
    sync.sample(1000 * MS)

    sync.push_events([
        AudioEvent(t_ns=1020 * MS, kind=AudioEventKind.HIT_DING),
        AudioEvent(t_ns=1070 * MS, kind=AudioEventKind.HIT_DING),
    ])
    _, events, _ = sync.sample(1050 * MS)
    assert len(events) == 1, "only the event inside (1000, 1050] belongs to this tick"

    _, events2, _ = sync.sample(1100 * MS)
    assert len(events2) == 1, "the later event belongs to the next tick"


def test_sync_reset_clears_state():
    sync = StreamSync(tick_ns=50 * MS)
    sync.push_frame(_frame(1000 * MS))
    sync.push_events([AudioEvent(t_ns=1000 * MS, kind=AudioEventKind.HIT_DING)])
    sync.reset()
    frame, events, _ = sync.sample(2000 * MS)
    assert frame is None and events == []
