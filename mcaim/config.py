"""Dataclass configuration with YAML loading.

Nothing in here is host-specific by accident: the server address, capture
region and backend selection are all values, so the same tree runs against
synthetic backends on macOS and a live 1.8 client on Windows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class CaptureConfig:
    backend: str = "synthetic"  # synthetic | windows
    monitor: int = 0
    # Play-area crop in screen pixels; None => full frame.
    region: tuple[int, int, int, int] | None = None
    width: int = 1280
    height: int = 720
    fov_deg: float = 70.0  # MC default FOV, needed for pixel->angle conversion


@dataclass
class AudioConfig:
    backend: str = "synthetic"  # synthetic | windows
    sample_rate: int = 48000
    block_size: int = 1024
    channels: int = 2
    device: str | None = None  # None => default loopback


@dataclass
class FrameConfig:
    """Wide canvas plus a native-resolution foveal crop.

    The foveal crop is the whole reason this project can aim: an 84x84 (or even
    128x128) downscale of a 1280x720 frame destroys a player-sized target at
    30+ blocks. The crop keeps the crosshair region at native pixel density.
    """

    wide_size: int = 128
    fovea_size: int = 96
    fovea_source_size: int = 96  # native-res pixels sampled around screen centre
    grayscale: bool = False


@dataclass
class ActionConfig:
    # Signed mouse-delta magnitudes in pixels. Dense near zero for aim
    # micro-correction, sparse at the extremes for fast turns. Linear bins
    # would make precise aiming impossible at usable turn speeds.
    mouse_magnitudes: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    allow_attack: bool = True
    allow_jump: bool = True
    allow_sprint: bool = True
    # Degrees of camera rotation per pixel of mouse delta. MUST be calibrated
    # against the client's in-game sensitivity slider -- it converts commanded
    # pixel deltas into the angular units the aim geometry works in, and a
    # wrong value silently corrupts target-velocity compensation.
    # scripts/smoke_live.py --calibrate measures it.
    deg_per_px: float = 0.15


@dataclass
class RewardConfig:
    hit: float = 1.0
    # Weight hit credit by 1.8 arrow damage (speed at impact; critical bonus
    # only at a full 20-tick draw), normalised so a point-blank full-charge
    # non-crit hit is worth exactly `hit`. Off => every hit is worth `hit`,
    # which erases the fast-weak vs slow-strong charge tradeoff.
    damage_weighted_hits: bool = True
    hurt: float = -1.0
    win: float = 5.0
    loss: float = -5.0
    # Per-step cost for holding no net lateral input, applied only in
    # curriculum stages with require_movement. A stationary archer is an easy
    # target; the sim cannot score *unpredictability* (that needs an opponent,
    # i.e. self-play), but it can insist the agent keeps shooting while
    # strafing. Fully avoidable, so it sets learning pressure, not the optimum
    # hit-rate tradeoff.
    stationary_penalty: float = 0.02
    # Arrow flight window for matching a ding back to a release.
    flight_min_ms: int = 150
    flight_max_ms: int = 2000
    # Shaping. `aim_align` is NOT potential-based (see README) and is annealed
    # to zero over training so the final policy optimises the true objective.
    aim_align: float = 0.3
    aim_align_anneal_steps: int = 2_000_000
    low_charge_penalty: float = 0.05
    min_useful_charge_ticks: int = 12
    # Per-step potential over aim error: F = gamma*phi(s') - phi(s) with
    # phi = -aim_potential * min(err, cap)/cap.
    #
    # This is the term that makes aiming learnable at all. A release-only
    # bonus with an exp(-err/3) falloff is ~5e-5 at the tens-of-degrees errors
    # a fresh policy starts with -- numerically no gradient, so the agent is
    # left searching for a sub-degree target at random (measured: 1 hit per
    # 1279 random shots). A potential on error instead pays for *reducing*
    # error on every step, from any starting point, and being potential-based
    # it provably leaves the optimal policy unchanged.
    aim_potential: float = 0.5
    aim_potential_cap_deg: float = 45.0
    # Potential-based range keeping: this one *is* PBRS and is safe to leave on.
    range_band: tuple[float, float] = (8.0, 25.0)
    range_potential: float = 0.1


@dataclass
class ServerConfig:
    """Control plane only. Never a source of observation."""

    host: str = "127.0.0.1"
    rcon_port: int = 25575
    rcon_password: str = "changeme"
    reset_command: str = "mcaim reset"
    enabled: bool = False


@dataclass
class EnvConfig:
    decision_hz: float = 20.0
    max_episode_steps: int = 2000
    input_backend: str = "null"  # null | windows
    detector: str = "stub"  # stub | onnx
    seed: int | None = None


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    frame: FrameConfig = field(default_factory=FrameConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @property
    def tick_ns(self) -> int:
        return int(1e9 / self.env.decision_hz)

    def to_dict(self) -> dict:
        return asdict(self)


def _hints(cls) -> dict:
    """Resolved annotations.

    ``field.type`` is a *string* under PEP 563 (``from __future__ import
    annotations``), so ``is_dataclass(field.type)`` is always False and nested
    sections silently stay dicts. Resolving hints properly is the fix.
    """
    return get_type_hints(cls)


def _coerce(cls, data: Any):
    """Recursively build nested dataclasses from plain dicts."""
    if not is_dataclass(cls) or data is None:
        return data
    kwargs = {}
    known = {f.name for f in fields(cls)}
    hints = _hints(cls)
    for key, value in (data or {}).items():
        if key not in known:
            raise ValueError(f"unknown config key '{key}' for {cls.__name__}")
        ftype = hints.get(key)
        if is_dataclass(ftype):
            kwargs[key] = _coerce(ftype, value)
        elif isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Load YAML config, or defaults if path is None. Overrides are per-section dicts."""
    data: dict = {}
    if path is not None:
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
    for section, values in overrides.items():
        data.setdefault(section, {}).update(values)

    cfg = Config()
    hints = _hints(Config)
    for f in fields(Config):
        if f.name in data:
            setattr(cfg, f.name, _coerce(hints[f.name], data[f.name]))
    return cfg
