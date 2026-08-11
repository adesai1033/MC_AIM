"""Synthetic backends: a toy but physically honest stand-in for the game.

This exists so the entire pipeline -- env loop, preprocessing, perception
geometry, reward attribution, action decode -- is runnable and testable on the
macOS dev machine, leaving only the three Windows adapters unverified until
deployment.

It is deliberately *not* a dumb mock. The world implements real Minecraft 1.8
arrow ballistics (drop and travel time as a function of charge and range), so
"aim above the target and lead it" is a genuine problem here, and a hit ding
genuinely arrives several hundred milliseconds after the release that earned
it. That is what makes it a real exercise of the delayed-credit machinery.
"""

from __future__ import annotations

import math

import numpy as np

from ..action.space import AgentAction
from ..config import AudioConfig, CaptureConfig
from ..types import AudioChunk, AudioEvent, AudioEventKind, Frame, now_ns
from .base import AudioBackend, CaptureBackend

# --- Minecraft 1.8 bow constants -------------------------------------------
ARROW_MAX_SPEED = 60.0      # blocks/s at full charge (3.0 blocks/tick * 20)
GRAVITY = 20.0              # blocks/s^2 (0.05 blocks/tick^2 * 400)
FULL_CHARGE_TICKS = 20      # 1.0s to full draw
MIN_FIRE_TICKS = 3          # below this the bow does not fire at all
PLAYER_HEIGHT = 1.8         # blocks
PLAYER_WIDTH = 0.6          # blocks


def arrow_speed(charge_ticks: int) -> float:
    """Initial arrow speed for a given draw duration."""
    power = min(charge_ticks, FULL_CHARGE_TICKS) / FULL_CHARGE_TICKS
    return ARROW_MAX_SPEED * power


def flight_time(distance: float, charge_ticks: int) -> float:
    v = arrow_speed(charge_ticks)
    return distance / v if v > 1e-6 else float("inf")


def drop_degrees(distance: float, charge_ticks: int) -> float:
    """How far *above* the target you must aim, in degrees."""
    t = flight_time(distance, charge_ticks)
    if not math.isfinite(t):
        return 0.0
    drop = 0.5 * GRAVITY * t * t
    return math.degrees(math.atan2(drop, distance))


def wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


class SyntheticWorld:
    """Shared state driven by the input backend, rendered by the capture backend.

    Camera convention matches Minecraft: yaw increases clockwise, pitch is
    positive looking *down*.
    """

    def __init__(self, cfg: CaptureConfig, rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.rng = rng or np.random.default_rng(0)
        self.width, self.height = cfg.width, cfg.height
        self.fov_v = cfg.fov_deg
        self.fov_h = math.degrees(
            2 * math.atan(math.tan(math.radians(self.fov_v / 2)) * self.width / self.height)
        )
        self.reset()

    # -- lifecycle ---------------------------------------------------------
    def reset(self, seed: int | None = None) -> None:
        # Reseed on request so episodes are reproducible and so a curriculum
        # can pin specific engagement geometries. Without this the world draws
        # from one stream created at construction and `env.reset(seed=...)`
        # silently has no effect on the scenario.
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.cam_yaw = 0.0
        self.cam_pitch = 0.0
        self.distance = float(self.rng.uniform(12.0, 22.0))
        self.bearing = float(self.rng.uniform(-15.0, 15.0))
        self.strafe_phase = float(self.rng.uniform(0, 2 * math.pi))
        self.strafe_rate = float(self.rng.uniform(0.6, 1.4))
        self.strafe_amp = float(self.rng.uniform(4.0, 12.0))
        self.health = 20.0
        self.opponent_health = 20.0
        self.t = 0.0
        self._arrows: list[dict] = []
        self._pending_events: list[AudioEvent] = []
        self._prev_bearing = self.bearing
        self.bearing_rate = 0.0

    # -- driven by the input backend --------------------------------------
    def apply_action(self, action: AgentAction, released: bool, charge_ticks: int) -> None:
        # Mouse deltas -> camera rotation. 0.15 deg/px approximates MC's
        # default sensitivity closely enough for a smoke test.
        self.cam_yaw = wrap180(self.cam_yaw + action.dx * 0.15)
        self.cam_pitch = float(np.clip(self.cam_pitch + action.dy * 0.15, -89.0, 89.0))

        # Movement changes the engagement geometry.
        if action.forward:
            self.distance = max(2.0, self.distance - 0.21)
        if action.back:
            self.distance = min(60.0, self.distance + 0.21)
        if action.left:
            self.bearing = wrap180(self.bearing + 0.6)
        if action.right:
            self.bearing = wrap180(self.bearing - 0.6)

        if released and charge_ticks >= MIN_FIRE_TICKS:
            self._fire(charge_ticks)

    def _fire(self, charge_ticks: int) -> None:
        """Spawn an arrow, resolving the hit at release time but delivering the
        ding only after the real flight delay."""
        err = self.aim_error_deg(charge_ticks)
        tol = self.hit_tolerance_deg()
        t_flight = flight_time(self.distance, charge_ticks)
        self._arrows.append(
            {
                "resolve_at": self.t + t_flight,
                "hit": err <= tol,
                "aim_error": err,
            }
        )

    # -- geometry ----------------------------------------------------------
    def required_yaw(self) -> float:
        """Bearing plus lead for the target's lateral motion."""
        v_lat = self.bearing_rate  # deg/s of bearing change
        t_flight = flight_time(self.distance, FULL_CHARGE_TICKS)
        return wrap180(self.bearing + v_lat * t_flight)

    def required_pitch(self, charge_ticks: int = FULL_CHARGE_TICKS) -> float:
        return -drop_degrees(self.distance, charge_ticks)

    def aim_error_deg(self, charge_ticks: int = FULL_CHARGE_TICKS) -> float:
        dyaw = wrap180(self.cam_yaw - self.required_yaw())
        dpitch = self.cam_pitch - self.required_pitch(charge_ticks)
        return math.hypot(dyaw, dpitch)

    def hit_tolerance_deg(self) -> float:
        """Angular half-width of the target at the current range."""
        return math.degrees(math.atan2(PLAYER_WIDTH / 2, max(self.distance, 0.5)))

    def target_screen_box(self) -> tuple[float, float, float, float] | None:
        """Ground-truth bbox (x0, y0, x1, y1), or None if off-screen.

        The stub detector reads this. In Phase 1 the real detector will be
        trained on exactly this quantity, auto-labelled from privileged
        server-side positions -- but at inference it will see only pixels.
        """
        yaw_off = wrap180(self.bearing - self.cam_yaw)
        pitch_off = -self.cam_pitch  # target sits at eye level
        if abs(yaw_off) > self.fov_h / 2 or abs(pitch_off) > self.fov_v / 2:
            return None

        cx = self.width / 2 + (yaw_off / (self.fov_h / 2)) * (self.width / 2)
        cy = self.height / 2 + (pitch_off / (self.fov_v / 2)) * (self.height / 2)
        ang_h = math.degrees(2 * math.atan2(PLAYER_HEIGHT / 2, max(self.distance, 0.5)))
        px_h = ang_h / self.fov_v * self.height
        px_w = px_h * (PLAYER_WIDTH / PLAYER_HEIGHT)
        return (cx - px_w / 2, cy - px_h / 2, cx + px_w / 2, cy + px_h / 2)

    # -- time --------------------------------------------------------------
    def tick(self, dt: float) -> None:
        self.t += dt
        self._prev_bearing = self.bearing
        self.strafe_phase += self.strafe_rate * dt
        self.bearing = wrap180(self.bearing + self.strafe_amp * math.sin(self.strafe_phase) * dt)
        self.bearing_rate = wrap180(self.bearing - self._prev_bearing) / max(dt, 1e-6)

        for arrow in list(self._arrows):
            if self.t >= arrow["resolve_at"]:
                self._arrows.remove(arrow)
                if arrow["hit"]:
                    self.opponent_health = max(0.0, self.opponent_health - 5.0)
                    self._pending_events.append(
                        AudioEvent(now_ns(), AudioEventKind.HIT_DING, 1.0)
                    )

        # The opponent occasionally lands one on us.
        if self.rng.random() < 0.004:
            self.health = max(0.0, self.health - 2.0)
            self._pending_events.append(AudioEvent(now_ns(), AudioEventKind.OWN_HURT, 1.0))

    def pop_events(self) -> list[AudioEvent]:
        events, self._pending_events = self._pending_events, []
        return events

    @property
    def terminated(self) -> bool:
        return self.health <= 0.0 or self.opponent_health <= 0.0

    # -- rendering ---------------------------------------------------------
    def render(self) -> np.ndarray:
        img = np.empty((self.height, self.width, 3), dtype=np.uint8)
        horizon = int(self.height / 2 + (self.cam_pitch / (self.fov_v / 2)) * (self.height / 2))
        horizon = int(np.clip(horizon, 0, self.height))
        img[:horizon] = (120, 165, 220)   # sky
        img[horizon:] = (90, 130, 70)     # ground

        box = self.target_screen_box()
        if box is not None:
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            x0, x1 = max(0, x0), min(self.width, x1)
            y0, y1 = max(0, y0), min(self.height, y1)
            if x1 > x0 and y1 > y0:
                img[y0:y1, x0:x1] = (200, 60, 60)

        # Crosshair at exact screen centre.
        ccx, ccy = self.width // 2, self.height // 2
        img[ccy - 6 : ccy + 7, ccx - 1 : ccx + 2] = 255
        img[ccy - 1 : ccy + 2, ccx - 6 : ccx + 7] = 255

        self._render_hud(img)
        return img

    def _render_hud(self, img: np.ndarray) -> None:
        """Ten heart slots, so the HUD reader has real pixels to parse.

        Drawn at the *same fractional* region ``HudReader`` reads from, rather
        than at absolute pixel offsets -- otherwise the two silently disagree
        at any resolution other than the one they were written against, and
        the reader returns zero health against a full health bar.
        """
        from ..preprocess.hud import HudLayout

        lo = HudLayout()
        hearts = int(math.ceil(self.health / 2.0))
        y0, y1 = int(lo.hearts_y0 * self.height), int(lo.hearts_y1 * self.height)
        x0, x1 = int(lo.hearts_x0 * self.width), int(lo.hearts_x1 * self.width)
        slot_w = max(1, (x1 - x0) // lo.n_heart_slots)

        for i in range(lo.n_heart_slots):
            sx = x0 + i * slot_w
            colour = (220, 30, 30) if i < hearts else (60, 60, 60)
            # Inset slightly so slots stay visually distinct.
            img[y0:y1, sx : sx + max(1, slot_w - 1)] = colour


class SyntheticCapture(CaptureBackend):
    """Renders ``SyntheticWorld`` as if it were the screen."""

    def __init__(self, cfg: CaptureConfig, world: SyntheticWorld):
        self.cfg = cfg
        self.world = world
        self._running = False

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def grab(self) -> Frame | None:
        if not self._running:
            return None
        return Frame(t_ns=now_ns(), image=self.world.render())


class SyntheticAudio(AudioBackend):
    """Emits pre-detected events from the world.

    Bypasses waveform synthesis and the detector: the point of the synthetic
    path is to exercise reward attribution, not signal processing. The real
    detector is validated against privileged hit logs in Phase 1.
    """

    def __init__(self, cfg: AudioConfig, world: SyntheticWorld):
        self.cfg = cfg
        self.world = world
        self._running = False

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def poll(self) -> list[AudioChunk]:
        return []

    def poll_events(self) -> list[AudioEvent]:
        return self.world.pop_events() if self._running else []
