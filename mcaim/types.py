"""Core data types shared across the pipeline.

Everything crossing a module boundary is timestamped with a single clock
(``time.perf_counter_ns``) sampled at ingest, so the three asynchronous streams
(video, audio, own inputs) can be resampled onto a fixed decision tick.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


def now_ns() -> int:
    """The one clock. Every ingest point stamps with this and nothing else."""
    return time.perf_counter_ns()


NS_PER_S = 1_000_000_000


@dataclass(frozen=True)
class Frame:
    """A captured screen frame, RGB, uint8, shape (H, W, 3)."""

    t_ns: int
    image: np.ndarray

    @property
    def size(self) -> tuple[int, int]:
        """(width, height)."""
        return self.image.shape[1], self.image.shape[0]


@dataclass(frozen=True)
class AudioChunk:
    """A block of loopback audio, float32, shape (n_samples, n_channels)."""

    t_ns: int
    samples: np.ndarray
    sample_rate: int

    @property
    def duration_ns(self) -> int:
        return int(len(self.samples) * NS_PER_S / self.sample_rate)


class AudioEventKind(str, Enum):
    """Game sounds the reward path cares about.

    Values are the Minecraft 1.8 sound names they correspond to. ``HIT_DING``
    (``random.successful_hit``) is played client-side to the *shooter* when
    their arrow connects, which is exactly the signal we want and the reason
    the reward can be audio-driven at all.
    """

    HIT_DING = "random.successful_hit"
    OWN_HURT = "game.player.hurt"
    OPPONENT_BOW = "random.bow"


@dataclass(frozen=True)
class AudioEvent:
    t_ns: int
    kind: AudioEventKind
    confidence: float = 1.0


@dataclass(frozen=True)
class Detection:
    """A screen-space detection. bbox is (x0, y0, x1, y1) in pixels."""

    bbox: tuple[float, float, float, float]
    cls: str
    conf: float

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]


@dataclass(frozen=True)
class TargetGeometry:
    """Aim state derived from a detection. All angles in degrees.

    Derived from pixels only -- this is what the policy is allowed to see.
    """

    yaw_err: float
    pitch_err: float
    range_blocks: float
    yaw_rate: float = 0.0
    pitch_rate: float = 0.0
    visible: bool = True

    @staticmethod
    def absent() -> TargetGeometry:
        return TargetGeometry(0.0, 0.0, 0.0, 0.0, 0.0, visible=False)

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.yaw_err,
                self.pitch_err,
                self.range_blocks,
                self.yaw_rate,
                self.pitch_rate,
                float(self.visible),
            ],
            dtype=np.float32,
        )

    VECTOR_LEN = 6


@dataclass(frozen=True)
class ReleaseEvent:
    """Emitted on the right-click True->False transition: the bow fired.

    ``step_idx`` is what makes delayed credit assignment possible -- when the
    hit ding arrives ~1s later, reward is credited back to this step.
    """

    t_ns: int
    step_idx: int
    charge_ticks: int
    aim_error_deg: float | None = None


@dataclass
class PendingShot:
    """An arrow in flight, awaiting confirmation from the hit ding."""

    release: ReleaseEvent
    expires_at_ns: int
    resolved: bool = False


@dataclass(frozen=True)
class Credit:
    """A reward amount to be applied retroactively to an earlier step.

    ``Env.step`` cannot revise a reward it already returned, so delayed hit
    credit is surfaced through ``info["credits"]`` and the training loop
    applies it to the rollout buffer at ``step_idx``.
    """

    step_idx: int
    amount: float
    reason: str


@dataclass
class HudState:
    """Read from HUD *pixels*, not from game state.

    Health, hotbar slot and arrow count are rendered UI elements. The only
    non-vision route to them is privileged game state, which the observation
    contract forbids -- so they are parsed from the frame like a human reads
    them. Only ``charge_ticks`` and held-key state are true proprioception.
    """

    health: float = 20.0
    hotbar_slot: int = 0
    arrows: int = -1  # -1 => unknown / infinity bow

    VECTOR_LEN = 3

    def to_vector(self) -> np.ndarray:
        return np.array(
            [self.health / 20.0, self.hotbar_slot / 8.0, float(self.arrows >= 0)],
            dtype=np.float32,
        )


@dataclass
class InputState:
    """The agent's own held inputs -- free proprioception, no vision needed."""

    forward: bool = False
    back: bool = False
    left: bool = False
    right: bool = False
    jump: bool = False
    sprint: bool = False
    attack: bool = False
    use: bool = False
    charge_ticks: int = 0

    VECTOR_LEN = 9

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                float(self.forward),
                float(self.back),
                float(self.left),
                float(self.right),
                float(self.jump),
                float(self.sprint),
                float(self.attack),
                float(self.use),
                min(self.charge_ticks, 20) / 20.0,
            ],
            dtype=np.float32,
        )


@dataclass
class StepDiagnostics:
    """Per-step timing, surfaced in info for the latency budget instrumentation."""

    tick_ns: int = 0
    capture_ns: int = 0
    preprocess_ns: int = 0
    perception_ns: int = 0
    inject_ns: int = 0
    sleep_ns: int = 0
    frame_age_ns: int = 0
    dropped_frames: int = 0
    extras: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "tick_ms": self.tick_ns / 1e6,
            "capture_ms": self.capture_ns / 1e6,
            "preprocess_ms": self.preprocess_ns / 1e6,
            "perception_ms": self.perception_ns / 1e6,
            "inject_ms": self.inject_ns / 1e6,
            "sleep_ms": self.sleep_ns / 1e6,
            "frame_age_ms": self.frame_age_ns / 1e6,
            "dropped_frames": self.dropped_frames,
            **self.extras,
        }
