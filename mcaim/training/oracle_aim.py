"""Oracle controller for AimEnv: measures the noise-limited hit-rate ceiling.

Like ``scripted_agent`` for the pixel env, this is validation, not a policy:
it has the ballistics equations handed to it -- exactly what the RL agent must
discover -- but reads *only* the observation scalars the agent sees, noise,
staleness and rate-smoothing included. Its score is therefore an estimate of
what the observation pipeline permits, and the number the per-stage
``Stage.advance_hit_rate`` bars are calibrated against.

Two things keep the ceiling far below 100% on moving stages even with clean
observations: the reported yaw rate is EMA-smoothed and a frame stale, while a
hit is judged against the instantaneous true rate. A trained recurrent policy
can beat this controller (it filters noise over time; this fires on the raw
instant), so treat the score as a floor on the ceiling, not the ceiling itself.

    python -m mcaim.training.oracle_aim            # table over all stages
"""

from __future__ import annotations

import numpy as np

from .. import ballistics as ball
from ..action.space import IDX_DX, IDX_DY, IDX_USE
from ..env.aim_env import CURRICULUM, AimConfig, AimEnv
from ..perception.noise import NoiseConfig
from ..types import HudState, InputState

# Scalar vector layout: InputState + HudState + TargetGeometry.
GEOM = InputState.VECTOR_LEN + HudState.VECTOR_LEN
I_YAW, I_PITCH, I_RANGE, I_RATE, I_VIS = GEOM, GEOM + 1, GEOM + 2, GEOM + 3, GEOM + 5

DEG_PER_PX = 0.15  # must match AimConfig.deg_per_px
MAX_RANGE = 60.0   # must match normalise_geometry


def oracle_action(spec, scalars: np.ndarray, charge_ticks: int,
                  settle_deg: float = 0.5) -> np.ndarray:
    """Full-charge, drop-and-lead-compensated action from observations alone."""
    action = spec.noop()
    if scalars[I_VIS] < 0.5:
        action[IDX_USE] = 1  # keep drawing while searching
        return action

    yaw_err = float(scalars[I_YAW]) * 45.0
    pitch_err = float(scalars[I_PITCH]) * 45.0
    rng = float(scalars[I_RANGE]) * MAX_RANGE
    yaw_rate = float(scalars[I_RATE]) * 90.0

    lead = yaw_rate * ball.flight_time(rng, ball.FULL_CHARGE_TICKS)
    d_yaw = yaw_err + lead
    # cam_pitch is -pitch_err; steer it onto the ballistic solution.
    d_pitch = ball.required_pitch_deg(rng, ball.FULL_CHARGE_TICKS) + pitch_err

    action[IDX_DX] = spec.nearest_bin(d_yaw / DEG_PER_PX)
    action[IDX_DY] = spec.nearest_bin(d_pitch / DEG_PER_PX)

    settled = abs(d_yaw) < settle_deg and abs(d_pitch) < settle_deg
    action[IDX_USE] = 0 if (charge_ticks >= ball.FULL_CHARGE_TICKS and settled) else 1
    return action


def run_oracle(stage: int, noise: NoiseConfig | None = None, steps: int = 30_000,
               settle_deg: float = 0.5, seed: int = 0) -> tuple[int, int]:
    """Run the oracle on one curriculum stage; returns (hits, shots)."""
    env = AimEnv(AimConfig(stage=stage), noise_cfg=noise)
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        action = oracle_action(env.action_spec, obs, env.input.state.charge_ticks,
                               settle_deg)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
    return env.stats["hits"], env.stats["shots"]


def main() -> int:
    for label, noise in (("clean", NoiseConfig.clean()), ("normal", NoiseConfig())):
        for idx, stage in enumerate(CURRICULUM):
            hits, shots = run_oracle(idx, noise)
            rate = hits / shots if shots else 0.0
            print(f"{label:7s} {stage.name:16s} hit {rate * 100:5.1f}% "
                  f"({hits}/{shots})  bar {stage.advance_hit_rate * 100:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
