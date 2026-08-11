"""A hand-coded aiming controller. Validation, not a baseline policy.

It reads *only* the observation dict -- no world state, no privileged data --
and computes drop compensation and target lead from the geometry scalars. If
this lands arrows, it proves the observation carries enough information to aim,
which validates the entire perception chain (render -> detect -> geometry ->
scalars) and exercises the delayed-credit path that a random agent never
reaches.

It is not a policy to imitate: it has the ballistics equations handed to it,
which is precisely what the RL agent must discover for itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..capture.synthetic import FULL_CHARGE_TICKS, drop_degrees, flight_time
from ..config import Config
from ..env.bow_env import BowPvPEnv
from ..action.space import IDX_DX, IDX_DY, IDX_USE

# Scalar vector layout: InputState(9) + HudState(3) + TargetGeometry(6).
GEOM_OFFSET = 12
I_YAW, I_PITCH, I_RANGE, I_YAW_RATE, I_VISIBLE = (
    GEOM_OFFSET + 0,
    GEOM_OFFSET + 1,
    GEOM_OFFSET + 2,
    GEOM_OFFSET + 3,
    GEOM_OFFSET + 5,
)

DEG_PER_PX = 0.15  # must match SyntheticWorld's sensitivity
MAX_RANGE = 60.0


@dataclass
class AimResult:
    steps: int
    releases: int
    hits: int
    credits_applied: int
    mean_release_error_deg: float
    wall_seconds: float

    @property
    def hit_rate(self) -> float:
        return self.hits / self.releases if self.releases else 0.0

    def report(self) -> str:
        return "\n".join(
            [
                f"steps                {self.steps}",
                f"releases             {self.releases}",
                f"hits (credited)      {self.hits}",
                f"hit rate             {self.hit_rate * 100:.0f}%",
                f"credits applied      {self.credits_applied}",
                f"mean aim err @release {self.mean_release_error_deg:.2f} deg",
                f"wall clock           {self.wall_seconds:.1f}s",
            ]
        )


def aim_action(
    spec,
    scalars: np.ndarray,
    charge_ticks: int,
    hold_ticks: int,
    settle_deg: float = 0.6,
) -> np.ndarray:
    """Compute an action from observation scalars alone."""
    action = spec.noop()

    visible = scalars[I_VISIBLE] > 0.5
    if not visible:
        action[IDX_USE] = 1  # keep drawing while searching
        return action

    yaw_err = float(scalars[I_YAW]) * 45.0          # deg, + => target right
    pitch_err = float(scalars[I_PITCH]) * 45.0      # deg, + => target below centre
    rng = float(scalars[I_RANGE]) * MAX_RANGE
    yaw_rate = float(scalars[I_YAW_RATE]) * 90.0    # deg/s

    # Drop compensation: aim above the target by the ballistic drop angle.
    drop = drop_degrees(rng, FULL_CHARGE_TICKS)
    # Lead: where the target will be when the arrow arrives.
    lead = yaw_rate * flight_time(rng, FULL_CHARGE_TICKS)

    d_yaw = yaw_err + lead
    d_pitch = pitch_err - drop

    action[IDX_DX] = spec.nearest_bin(d_yaw / DEG_PER_PX)
    action[IDX_DY] = spec.nearest_bin(d_pitch / DEG_PER_PX)

    # Release only once charged *and* settled. Firing on a fixed schedule
    # regardless of aim wastes most shots -- the target subtends well under a
    # degree at these ranges, so a shot taken mid-slew misses by construction.
    settled = abs(d_yaw) < settle_deg and abs(d_pitch) < settle_deg
    action[IDX_USE] = 0 if (charge_ticks >= hold_ticks and settled) else 1
    return action


def run_scripted_aimer(
    cfg: Config | None = None,
    steps: int = 400,
    seed: int = 0,
    env: BowPvPEnv | None = None,
    hold_ticks: int = FULL_CHARGE_TICKS,
    settle_deg: float = 0.6,
    verbose: bool = True,
) -> AimResult:
    cfg = cfg or Config()
    owns_env = env is None
    env = env or BowPvPEnv(cfg)
    spec = env.action_spec

    rewards: list[float] = []
    releases, hits, credits = 0, 0, 0
    errors: list[float] = []

    obs, _ = env.reset(seed=seed)
    t_start = time.perf_counter()

    for _ in range(steps):
        charge = env.input.state.charge_ticks
        action = aim_action(spec, obs["scalars"], charge, hold_ticks, settle_deg)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)

        if info["released"]:
            releases += 1
            if env.world is not None:
                errors.append(env.world.aim_error_deg(info["charge_ticks"]))

        for credit in info["credits"]:
            if 0 <= credit.step_idx < len(rewards):
                rewards[credit.step_idx] += credit.amount
                credits += 1
                hits += 1

        if terminated or truncated:
            obs, _ = env.reset()

    wall = time.perf_counter() - t_start
    if owns_env:
        env.close()

    result = AimResult(
        steps=steps,
        releases=releases,
        hits=hits,
        credits_applied=credits,
        mean_release_error_deg=float(np.mean(errors)) if errors else float("nan"),
        wall_seconds=wall,
    )
    if verbose:
        print(result.report())
    return result
