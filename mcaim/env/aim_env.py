"""Stage A: fast, scalars-only aim training. No rendering, no game.

Isolates the one skill that has no analogue in melee PvP -- ballistic aiming:
compensating arrow drop, leading a moving target, choosing when to release,
and (in the final stage) doing all of it while strafing yourself.

Why this exists as a separate env
---------------------------------
The full ``BowPvPEnv`` renders a frame and runs a detector every step (~4ms),
capping throughput near 250 steps/s. Aim is a control problem over about six
scalars and needs no pixels at all, so skipping render and detection lifts
throughput by orders of magnitude -- which turns the wall-clock budget from
days into seconds.

Transfer contract (the reason this is not a throwaway)
------------------------------------------------------
Two things are kept byte-identical to ``BowPvPEnv`` so a policy trained here
drops into the real game unchanged:

  * the action space -- same ``ActionSpec``, same factored MultiDiscrete
  * the scalar layout -- the same 18-element vector in the same order

The pixel branches are simply absent here; they are added in Stage B along
with the real detector. Nothing about the scalar pathway changes.

Realism is preserved where it matters: ballistics come from
``mcaim.ballistics`` (accurate per-tick 1.8 integration with drag), and
geometry is degraded by ``DetectorNoise`` so the policy never sees the perfect
inputs a real CNN will not provide.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .. import ballistics as ball
from ..action.null_input import NullInput
from ..action.space import ActionSpec
from ..config import ActionConfig, RewardConfig
from ..perception.geometry import normalise_geometry
from ..perception.noise import DetectorNoise, NoiseConfig
from ..types import Credit, HudState, InputState, TargetGeometry

SCALAR_LEN = InputState.VECTOR_LEN + HudState.VECTOR_LEN + TargetGeometry.VECTOR_LEN


@dataclass
class Stage:
    """One rung of the aim curriculum."""

    name: str
    range_min: float
    range_max: float
    strafe_amp: float       # blocks/s of lateral speed, 0 = stationary
    strafe_period: float    # seconds per direction change; large = steady
    range_drift: float = 0.0  # blocks/s of closing or opening
    # Charge stationary_penalty whenever no net lateral key is held. WASD
    # moves the agent in every stage; this stage additionally insists on it.
    require_movement: bool = False
    # Recent hit rate that advances the curriculum OUT of this stage. A flat
    # bar cannot work: detector noise, staleness and rate smoothing cap the
    # achievable hit rate far below 100%, and the ceiling falls with target
    # speed. Bars are calibrated against the scripted oracle
    # (``mcaim.training.oracle_aim``) under default noise -- an equation-
    # equipped controller reading the same observations -- set at roughly
    # 1.3-2x its score, the margin a trained policy has shown over it.
    advance_hit_rate: float = 0.45


CURRICULUM: tuple[Stage, ...] = (
    # oracle ceilings under NoiseConfig() (30k-step runs): 78%, 22%, 46%,
    # 21%, 11%, 12%, 12%. Clean-observation ceilings are 2-4x higher; the
    # gap is the observation pipeline, not the control problem.
    Stage("stationary_near", 10.0, 15.0, 0.0, 1.0, advance_hit_rate=0.45),
    Stage("stationary_far", 20.0, 35.0, 0.0, 1.0, advance_hit_rate=0.40),
    Stage("lateral_slow", 12.0, 22.0, 2.0, 6.0, advance_hit_rate=0.40),
    Stage("lateral_fast", 12.0, 25.0, 4.3, 4.0,       # 4.3 b/s = sprint speed
          advance_hit_rate=0.25),
    Stage("strafing", 10.0, 28.0, 4.3, 1.5, advance_hit_rate=0.18),
    Stage("strafing_drift", 8.0, 32.0, 4.3, 1.2, range_drift=2.0,
          advance_hit_rate=0.15),
    # Shooting on the move: the agent must keep strafing (own lateral velocity
    # now perturbs the lead solution) while everything above stays in play.
    # Real dodging -- reading an opponent's draw -- needs pixels and an
    # opponent, and arrives with self-play; this stage builds its foundation.
    # Final stage: its bar is never used to advance, only reported.
    Stage("mobile_archer", 8.0, 32.0, 4.3, 1.2, range_drift=2.0,
          require_movement=True, advance_hit_rate=0.15),
)


@dataclass
class AimConfig:
    decision_hz: float = 20.0
    max_episode_steps: int = 400
    stage: int = 0
    deg_per_px: float = 0.15
    # Frames of detection latency, applied to the TARGET's state only.
    # Real capture->detect->act latency is ~1 tick at 20Hz.
    staleness_frames: int = 1
    # EMA factor for the reported angular rate. Frame-differencing noisy
    # positions is very noisy; any real implementation filters.
    rate_smoothing: float = 0.6
    # Must match the trainer's discount for the shaping to be exactly
    # potential-based; a mismatch reintroduces a small optimum shift.
    gamma: float = 0.999
    # Terminate the episode after this many shots, so episodes stay short and
    # the agent gets frequent fresh geometry.
    shots_per_episode: int = 6


class AimEnv(gym.Env):
    """Scalars-only bow aiming against a scripted target."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: AimConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        noise_cfg: NoiseConfig | None = None,
        action_cfg: ActionConfig | None = None,
    ):
        super().__init__()
        self.cfg = cfg or AimConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.action_spec = ActionSpec(action_cfg or ActionConfig())
        self.noise = DetectorNoise(noise_cfg or NoiseConfig())
        self.input = NullInput(keep_history=False)

        self.action_space = spaces.MultiDiscrete(self.action_spec.nvec)
        # Same layout as BowPvPEnv["scalars"], so the policy transfers.
        self.observation_space = spaces.Box(-np.inf, np.inf, (SCALAR_LEN,), dtype=np.float32)

        self.dt = 1.0 / self.cfg.decision_hz
        self._rng = np.random.default_rng(0)
        self.stats = {"shots": 0, "hits": 0}

    # -- scenario ----------------------------------------------------------
    @property
    def stage(self) -> Stage:
        return CURRICULUM[min(self.cfg.stage, len(CURRICULUM) - 1)]

    def set_stage(self, idx: int) -> None:
        self.cfg.stage = int(np.clip(idx, 0, len(CURRICULUM) - 1))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        st = self.stage
        r = self._rng

        self.distance = float(r.uniform(st.range_min, st.range_max))
        self.bearing = float(r.uniform(-20.0, 20.0))
        self.cam_yaw = float(r.uniform(-25.0, 25.0))
        self.cam_pitch = float(r.uniform(-10.0, 10.0))
        self._strafe_phase = float(r.uniform(0.0, 2 * math.pi))
        self._strafe_sign = 1.0 if r.random() < 0.5 else -1.0
        self._drift_sign = 1.0 if r.random() < 0.5 else -1.0

        self.input.release_all()
        self.noise.reset(r)
        self._t = 0.0
        self._step_idx = 0
        self._shots = 0
        self._pending: list[dict] = []
        self._bearing_rate = 0.0
        self._rate_ema = 0.0
        self._prev_potential: float | None = None
        self._target_history: list[tuple[float, float, float]] = [
            (self.bearing, self.distance, 0.0)
        ]
        self._prev_geom: TargetGeometry | None = None

        return self._observe(), {"stage": st.name}

    # -- world -------------------------------------------------------------
    def _advance_world(self, decoded) -> None:
        st = self.stage
        prev_bearing = self.bearing

        if st.strafe_amp > 0.0:
            self._strafe_phase += (2 * math.pi / st.strafe_period) * self.dt
            # Lateral speed -> angular rate depends on range: the same
            # blocks/s is a much larger angular rate up close.
            v_lat = st.strafe_amp * math.sin(self._strafe_phase) * self._strafe_sign
            self.bearing += math.degrees(v_lat * self.dt / max(self.distance, 1.0))

        if st.range_drift > 0.0:
            self.distance += st.range_drift * self._drift_sign * self.dt
            if not (st.range_min <= self.distance <= st.range_max):
                self.distance = float(np.clip(self.distance, st.range_min, st.range_max))
                self._drift_sign *= -1.0

        # Own movement. Drawing slows you to 20% of walk speed in 1.8, which
        # is why strafe-while-charging is a skill and not free. Strafing right
        # translates the shooter right, so the target's bearing swings left --
        # the relative angular rate the lead must account for. (The small
        # orbit-induced range change is second-order and ignored; sprint and
        # jump have no effect here.)
        speed = ball.WALK_SPEED * (ball.USE_ITEM_SLOWDOWN if decoded.use else 1.0)
        v_strafe = (float(decoded.right) - float(decoded.left)) * speed
        if v_strafe:
            self.bearing -= math.degrees(v_strafe * self.dt / max(self.distance, 1.0))
        v_advance = (float(decoded.forward) - float(decoded.back)) * speed
        if v_advance:
            # Stage bounds act as arena walls so the curriculum's range band holds.
            self.distance = float(
                np.clip(self.distance - v_advance * self.dt, st.range_min, st.range_max)
            )

        self._bearing_rate = _wrap180(self.bearing - prev_bearing) / self.dt
        self._t += self.dt
        self._target_history.append((self.bearing, self.distance, self._bearing_rate))
        if len(self._target_history) > 16:
            self._target_history.pop(0)

    # -- geometry ----------------------------------------------------------
    def _true_geometry(self) -> TargetGeometry:
        """Geometry as an observer would measure it, before detector noise.

        Detection latency is applied to the *target's* state only. The camera
        angle is always current, because that is proprioception -- the agent
        knows exactly where it is pointing even when its picture of the world
        is a frame or two old. Delaying both would make the agent re-apply
        corrections it has already made, which is oscillation, not latency.
        """
        bearing, distance, rate = self._delayed_target()
        yaw_err = _wrap180(bearing - self.cam_yaw)
        pitch_err = -self.cam_pitch  # target at eye level

        # Rate is differenced from successive noisy positions in the real
        # pipeline, which amplifies jitter badly. Smoothing here mirrors the
        # filtering any usable implementation must do -- and is why the policy
        # gets a recurrent core rather than a single frame.
        a = self.cfg.rate_smoothing
        self._rate_ema = a * self._rate_ema + (1.0 - a) * rate

        return TargetGeometry(
            yaw_err=yaw_err,
            pitch_err=pitch_err,
            range_blocks=distance,
            yaw_rate=self._rate_ema,
            pitch_rate=0.0,
            visible=abs(yaw_err) < 60.0,
        )

    def _delayed_target(self) -> tuple[float, float, float]:
        """Target state as of ``staleness_frames`` ago."""
        n = self.cfg.staleness_frames
        if n <= 0 or len(self._target_history) <= n:
            return self._target_history[-1]
        return self._target_history[-1 - n]

    def required_aim(self, charge_ticks: int) -> tuple[float, float]:
        """Camera (yaw, pitch) that would hit, given lead and drop."""
        t_flight = ball.flight_time(self.distance, charge_ticks)
        lead = self._bearing_rate * t_flight
        return (
            _wrap180(self.bearing + lead),
            ball.required_pitch_deg(self.distance, charge_ticks),
        )

    def aim_error_deg(self, charge_ticks: int) -> float:
        want_yaw, want_pitch = self.required_aim(charge_ticks)
        return math.hypot(_wrap180(self.cam_yaw - want_yaw), self.cam_pitch - want_pitch)

    def _observe(self) -> np.ndarray:
        geom = self.noise(self._true_geometry())
        self._prev_geom = geom
        return np.concatenate(
            [
                self.input.state.to_vector(),
                HudState().to_vector(),
                normalise_geometry(geom),
            ]
        ).astype(np.float32)

    # -- gym ---------------------------------------------------------------
    def step(self, action):
        decoded = self.action_spec.decode(action)
        was_using = self.input.state.use
        charge_at_release = self.input.state.charge_ticks

        # Camera responds to the mouse action.
        self.cam_yaw = _wrap180(self.cam_yaw + decoded.dx * self.cfg.deg_per_px)
        self.cam_pitch = float(
            np.clip(self.cam_pitch + decoded.dy * self.cfg.deg_per_px, -89.0, 89.0)
        )
        self.input.apply(decoded)
        released = was_using and not decoded.use

        self._advance_world(decoded)

        reward = 0.0
        credits: list[Credit] = []

        if self.stage.require_movement and decoded.left == decoded.right:
            # No net strafe input this step: standing still is an easy target.
            reward -= self.reward_cfg.stationary_penalty

        if released:
            reward += self._on_release(charge_at_release)
            self.input.clear_charge()

        reward += self._resolve_arrows(credits)
        reward += self._aim_shaping()

        self._step_idx += 1
        terminated = self._shots >= self.cfg.shots_per_episode
        truncated = self._step_idx >= self.cfg.max_episode_steps

        info = {
            "credits": credits,
            "released": released,
            "shots": self._shots,
            "stage": self.stage.name,
        }
        if terminated or truncated:
            info["episode_hits"] = self.stats["hits"]
        return self._observe(), float(reward), terminated, truncated, info

    def _on_release(self, charge_ticks: int) -> float:
        """Score the shot now, deliver the outcome after real flight time."""
        cfg = self.reward_cfg
        reward = 0.0

        if charge_ticks < ball.MIN_FIRE_TICKS:
            # The bow does not fire below the minimum draw; penalise the
            # wasted action so the agent learns to hold.
            return -cfg.low_charge_penalty

        self._shots += 1
        self.stats["shots"] += 1

        err = self.aim_error_deg(charge_ticks)
        tol = ball.hit_tolerance_deg(self.distance)
        reward += cfg.aim_align * math.exp(-err / 10.0)
        if charge_ticks < cfg.min_useful_charge_ticks:
            reward -= cfg.low_charge_penalty

        # Hit credit scales with real 1.8 damage: impact speed (drag included)
        # with the critical bonus only at a full draw. A quick shot is worth
        # ~0.3-0.5, a full-charge crit ~1.33 -- the charge-management tradeoff.
        credit = cfg.hit
        if cfg.damage_weighted_hits:
            credit *= (
                ball.expected_damage(self.distance, charge_ticks)
                / ball.FULL_CHARGE_BASE_DAMAGE
            )

        self._pending.append(
            {
                "resolve_at": self._t + ball.flight_time(self.distance, charge_ticks),
                "hit": err <= tol,
                "step_idx": self._step_idx,
                "credit": credit,
            }
        )
        return reward

    def _aim_potential(self) -> float:
        """phi(s) = -w * min(aim_error, cap)/cap.  Zero when perfectly aimed."""
        cfg = self.reward_cfg
        if cfg.aim_potential <= 0.0:
            return 0.0
        err = min(self.aim_error_deg(ball.FULL_CHARGE_TICKS), cfg.aim_potential_cap_deg)
        return -cfg.aim_potential * (err / cfg.aim_potential_cap_deg)

    def _aim_shaping(self) -> float:
        """Potential-based shaping: F = gamma*phi(s') - phi(s).

        Pays for *reducing* aim error every step, so there is a usable gradient
        even from a random policy pointing tens of degrees away. Being
        potential-based (Ng et al. 1999), it leaves the optimal policy
        unchanged -- unlike the release-time bonus, which needs annealing.
        """
        phi = self._aim_potential()
        prev, self._prev_potential = self._prev_potential, phi
        if prev is None:
            return 0.0
        return self.cfg.gamma * phi - prev

    def _resolve_arrows(self, credits: list[Credit]) -> float:
        """Deliver hit outcomes at the correct later time, credited backwards."""
        reward = 0.0
        for arrow in list(self._pending):
            if self._t >= arrow["resolve_at"]:
                self._pending.remove(arrow)
                if arrow["hit"]:
                    self.stats["hits"] += 1
                    credits.append(
                        Credit(arrow["step_idx"], arrow["credit"], "hit")
                    )
        return reward

    @property
    def hit_rate(self) -> float:
        s = self.stats["shots"]
        return self.stats["hits"] / s if s else 0.0


def _wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0
