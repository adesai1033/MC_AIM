"""The Gymnasium environment.

Observation is strictly pixels + audio + own inputs:

    wide    (C, 128, 128) uint8   downscaled play area
    fovea   (C,  96,  96) uint8   native-res crop at the crosshair
    audio   (K,)          float32 event flags from the audio detector
    scalars (S,)          float32 own input state, HUD-read values, aim geometry

Every scalar derives from one of those three sources. Health and hotbar come
from HUD *pixels* via ``HudReader``, not from game state -- see that module for
why. Nothing privileged is read here; privileged data appears only on the
reward path, which is separate by construction.

Timing note: this loop is wall-clock bound and cannot be accelerated. At 20Hz
each tick is 50ms, and capture -> preprocess -> perception -> inject is
plausibly 15-40ms of that. ``info["diag"]`` reports the breakdown, because
frame staleness is a systematic lead error for a projectile weapon rather than
random noise.
"""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..action.base import InputBackend
from ..action.null_input import NullInput
from ..action.space import ActionSpec
from ..capture.base import AudioBackend, CaptureBackend
from ..capture.sync import StreamSync
from ..capture.synthetic import SyntheticAudio, SyntheticCapture, SyntheticWorld
from ..config import Config
from ..perception.base import Detector
from ..perception.geometry import AimGeometry, normalise_geometry
from ..perception.stub import build_detector
from ..preprocess.audio_events import AudioEventDetector
from ..preprocess.audio_events import build_detector as build_audio_detector
from ..preprocess.frame import FramePreprocessor
from ..preprocess.hud import HudReader
from ..types import (
    AudioEventKind,
    HudState,
    ReleaseEvent,
    StepDiagnostics,
    TargetGeometry,
    now_ns,
)
from .episode import RoundController, build_round_controller
from .reward import RewardComputer

AUDIO_KINDS = tuple(AudioEventKind)
AUDIO_VECTOR_LEN = len(AUDIO_KINDS)


class RateLimiter:
    """Holds a fixed tick rate, reporting how long it actually slept."""

    def __init__(self, tick_ns: int):
        self.tick_ns = tick_ns
        self._next: int | None = None

    def reset(self) -> None:
        self._next = None

    def wait(self) -> int:
        now = now_ns()
        if self._next is None:
            self._next = now + self.tick_ns
            return 0
        delay = self._next - now
        if delay > 0:
            time.sleep(delay / 1e9)
            slept = delay
        else:
            slept = 0  # overrun: we are behind, do not compound the debt
            self._next = now
        self._next += self.tick_ns
        return slept


class BowPvPEnv(gym.Env):
    """Minecraft 1.8 bow PvP as a Gymnasium environment."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        cfg: Config | None = None,
        capture: CaptureBackend | None = None,
        audio: AudioBackend | None = None,
        input_backend: InputBackend | None = None,
        detector: Detector | None = None,
        audio_detector: AudioEventDetector | None = None,
        round_controller: RoundController | None = None,
    ):
        super().__init__()
        self.cfg = cfg or Config()
        self.action_spec = ActionSpec(self.cfg.action)
        self.frames = FramePreprocessor(self.cfg.frame)
        self.hud = HudReader()
        self.sync = StreamSync(self.cfg.tick_ns)
        self.limiter = RateLimiter(self.cfg.tick_ns)
        self.reward_fn = RewardComputer(self.cfg.reward)
        self.geometry = AimGeometry(
            self.cfg.capture.width, self.cfg.capture.height, self.cfg.capture.fov_deg
        )

        # Synthetic backends share one world so input, video and audio stay
        # mutually consistent -- the reason the dev-machine loop is meaningful.
        self.world: SyntheticWorld | None = None
        if self.cfg.capture.backend == "synthetic" or self.cfg.audio.backend == "synthetic":
            self.world = SyntheticWorld(self.cfg.capture)

        self.capture = capture or self._build_capture()
        self.audio = audio or self._build_audio()
        self.input = input_backend or self._build_input()
        self.detector = detector or build_detector(self.cfg.env.detector, self.world)
        self.audio_detector = audio_detector or build_audio_detector(
            "null" if self.cfg.audio.backend == "synthetic" else "band_energy", self.cfg.audio
        )
        self.rounds = round_controller or build_round_controller(self.cfg.server)

        self.action_space = spaces.MultiDiscrete(self.action_spec.nvec)
        self.observation_space = spaces.Dict(
            {
                "wide": spaces.Box(0, 255, self.frames.wide_shape, dtype=np.uint8),
                "fovea": spaces.Box(0, 255, self.frames.fovea_shape, dtype=np.uint8),
                "audio": spaces.Box(0.0, 1.0, (AUDIO_VECTOR_LEN,), dtype=np.float32),
                "scalars": spaces.Box(
                    -np.inf, np.inf, (self._scalar_len(),), dtype=np.float32
                ),
            }
        )

        self._step_idx = 0
        self._started = False
        self._last_frame_img: np.ndarray | None = None
        self._last_geom = TargetGeometry.absent()
        self._last_hud = HudState()
        # Commanded mouse delta from the most recent action, used to subtract
        # our own camera motion out of the target's apparent angular rate.
        self._last_camera_delta = (0.0, 0.0)

    # -- construction helpers ---------------------------------------------
    def _scalar_len(self) -> int:
        from ..types import InputState

        return InputState.VECTOR_LEN + HudState.VECTOR_LEN + TargetGeometry.VECTOR_LEN

    def _build_capture(self) -> CaptureBackend:
        if self.cfg.capture.backend == "synthetic":
            return SyntheticCapture(self.cfg.capture, self.world)
        from ..capture.windows import BettercamCapture

        return BettercamCapture(self.cfg.capture)

    def _build_audio(self) -> AudioBackend:
        if self.cfg.audio.backend == "synthetic":
            return SyntheticAudio(self.cfg.audio, self.world)
        from ..capture.windows import WasapiLoopbackAudio

        return WasapiLoopbackAudio(self.cfg.audio)

    def _build_input(self) -> InputBackend:
        # `input_backend: null` in YAML parses as None, not the string "null" --
        # a trap worth absorbing here rather than surprising someone with an
        # attempted Windows injector import on a Mac.
        name = self.cfg.env.input_backend
        if name is None or name in ("null", "null_input", "none"):
            return NullInput(world=self.world)
        from ..action.windows_input import WindowsInput

        return WindowsInput()

    # -- gym API -----------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if not self._started:
            self.capture.start()
            self.audio.start()
            self._started = True

        self.input.release_all()
        self.rounds.reset_round()
        if self.world is not None:
            self.world.reset(seed=seed)

        self.sync.reset()
        self.limiter.reset()
        self.reward_fn.reset()
        self.geometry.reset()
        self.audio_detector.reset()
        self._step_idx = 0
        self._last_frame_img = None
        self._last_camera_delta = (0.0, 0.0)

        obs, _ = self._observe()
        return obs, {"step_idx": 0}

    def step(self, action):
        diag = StepDiagnostics()
        t_start = now_ns()

        # 1. Act.
        decoded = self.action_spec.decode(action)
        was_charging = self.input.state.use
        charge_at_release = self.input.state.charge_ticks

        t0 = now_ns()
        self.input.apply(decoded)
        diag.inject_ns = now_ns() - t0
        self._last_camera_delta = (decoded.dx, decoded.dy)

        released = was_charging and not decoded.use

        # 2. Advance the synthetic world (no-op against a live client).
        if self.world is not None:
            self.world.tick(1.0 / self.cfg.env.decision_hz)

        # 3. Observe.
        obs, diag = self._observe(diag)

        # 4. Reward.
        reward = 0.0
        credits = []
        if released:
            release = ReleaseEvent(
                t_ns=now_ns(),
                step_idx=self._step_idx,
                charge_ticks=charge_at_release,
                aim_error_deg=self._aim_error(),
            )
            reward += self.reward_fn.on_release(release, release.aim_error_deg)
            self.input.clear_charge()

        immediate, credits = self.reward_fn.on_events(self._pending_events, self._step_idx)
        reward += immediate
        reward += self.reward_fn.shaping(self._last_geom)

        # 5. Termination.
        terminated = bool(self.world.terminated) if self.world is not None else False
        if terminated:
            won = self.world.opponent_health <= 0.0
            reward += self.reward_fn.terminal(won)

        self._step_idx += 1
        truncated = self._step_idx >= self.cfg.env.max_episode_steps

        # 6. Hold the tick rate.
        diag.sleep_ns = self.limiter.wait()
        diag.tick_ns = now_ns() - t_start

        info = {
            "step_idx": self._step_idx,
            "credits": credits,
            "released": released,
            "charge_ticks": charge_at_release if released else self.input.state.charge_ticks,
            "pending_shots": self.reward_fn.pending_count,
            "diag": diag.as_dict(),
        }
        if terminated:
            info["stats"] = dict(self.reward_fn.stats)
        return obs, float(reward), terminated, truncated, info

    # -- observation -------------------------------------------------------
    def _observe(self, diag: StepDiagnostics | None = None):
        diag = diag or StepDiagnostics()

        t0 = now_ns()
        frame = self.capture.grab()
        if frame is not None:
            self.sync.push_frame(frame)
        events = self._collect_audio_events()
        self.sync.push_events(events)
        diag.capture_ns = now_ns() - t0

        # The tick instant is taken *after* capture, not before. Sampling at a
        # timestamp older than the frame we just grabbed would make
        # `latest_at_or_before` skip it and hand back the previous frame --
        # a silent one-step observation lag that shows up as a control loop
        # oscillating on stale feedback rather than as an obvious failure.
        t_ns = now_ns()
        sampled, window_events, age = self.sync.sample(t_ns)
        diag.frame_age_ns = age
        self._pending_events = window_events

        img = sampled.image if sampled is not None else self._last_frame_img
        if img is None:
            wide, fovea = self.frames.blank()
            hud, geom = HudState(), TargetGeometry.absent()
        else:
            self._last_frame_img = img
            t1 = now_ns()
            wide, fovea = self.frames(img)
            hud = self.hud.read(img)
            diag.preprocess_ns = now_ns() - t1

            t2 = now_ns()
            det = self.detector.best(img)
            # Feed our own commanded camera motion in so the reported target
            # rates are camera-compensated (see AimGeometry.from_detection).
            deg = self.cfg.action.deg_per_px
            geom = self.geometry.from_detection(
                det,
                dt=1.0 / self.cfg.env.decision_hz,
                camera_dyaw=self._last_camera_delta[0] * deg,
                camera_dpitch=self._last_camera_delta[1] * deg,
            )
            diag.perception_ns = now_ns() - t2

        self._last_geom = geom
        self._last_hud = hud

        obs = {
            "wide": wide,
            "fovea": fovea,
            "audio": self._audio_vector(window_events),
            "scalars": np.concatenate(
                [
                    self.input.state.to_vector(),
                    hud.to_vector(),
                    normalise_geometry(geom),
                ]
            ).astype(np.float32),
        }
        return obs, diag

    def _collect_audio_events(self):
        if isinstance(self.audio, SyntheticAudio):
            return self.audio.poll_events()
        return self.audio_detector.process(self.audio.poll())

    @staticmethod
    def _audio_vector(events) -> np.ndarray:
        vec = np.zeros(AUDIO_VECTOR_LEN, dtype=np.float32)
        for ev in events:
            vec[AUDIO_KINDS.index(ev.kind)] = max(
                vec[AUDIO_KINDS.index(ev.kind)], ev.confidence
            )
        return vec

    def _aim_error(self) -> float | None:
        """Aim error at release, for the annealed shaping term.

        Uses the synthetic world's true geometry when available. In Phase 3+
        this should come from privileged server data rather than detector
        output -- a weak early detector would otherwise reward the agent for
        aiming at where the detector *thinks* the target is. The brief already
        permits privileged data on the reward path.
        """
        if self.world is not None:
            return self.world.aim_error_deg(self.input.state.charge_ticks)
        if self._last_geom.visible:
            return float(np.hypot(self._last_geom.yaw_err, self._last_geom.pitch_err))
        return None

    # -- teardown ----------------------------------------------------------
    def render(self):
        return self._last_frame_img

    def close(self):
        try:
            self.input.close()
        finally:
            if self._started:
                self.capture.stop()
                self.audio.stop()
                self._started = False
            self.rounds.close()
