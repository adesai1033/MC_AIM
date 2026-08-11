"""Random-agent driver: the deliverable-1 smoke test.

Verifies the harness end to end before any learning code exists. It also
demonstrates the delayed-credit contract, which every training loop must
implement:

    ``step()`` returns the immediate reward. Hit credit for a shot fired N
    steps ago arrives later, via ``info["credits"]``, and must be added to the
    rollout buffer at ``credit.step_idx`` -- not to the current step.

Getting this wrong silently destroys the signal the audio ding exists to
provide: the reward lands on whatever the agent happened to be doing ~1 second
after the shot, instead of on the aim-and-release that earned it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..env.bow_env import BowPvPEnv


@dataclass
class RolloutBuffer:
    """Minimal buffer that supports retroactive credit."""

    rewards: list[float] = field(default_factory=list)
    credited: int = 0

    def add(self, reward: float) -> int:
        self.rewards.append(reward)
        return len(self.rewards) - 1

    def apply_credit(self, step_idx: int, amount: float) -> bool:
        """Add delayed reward to an earlier step. Returns False if out of range."""
        if 0 <= step_idx < len(self.rewards):
            self.rewards[step_idx] += amount
            self.credited += 1
            return True
        return False


@dataclass
class SmokeResult:
    steps: int
    episodes: int
    wall_seconds: float
    achieved_hz: float
    total_reward: float
    credits_applied: int
    credits_dropped: int
    releases: int
    tick_ms: dict
    frame_age_ms: dict
    stage_ms: dict

    def report(self) -> str:
        lines = [
            f"steps            {self.steps}",
            f"episodes         {self.episodes}",
            f"wall clock       {self.wall_seconds:.1f}s",
            f"achieved rate    {self.achieved_hz:.1f} Hz",
            f"total reward     {self.total_reward:+.2f}",
            f"bow releases     {self.releases}",
            f"credits applied  {self.credits_applied} (dropped {self.credits_dropped})",
            "",
            "tick      p50 {p50:.1f}ms  p95 {p95:.1f}ms  max {max:.1f}ms".format(**self.tick_ms),
            "frame age p50 {p50:.1f}ms  p95 {p95:.1f}ms  max {max:.1f}ms".format(
                **self.frame_age_ms
            ),
            "",
            "per-stage mean:",
        ]
        for name, val in self.stage_ms.items():
            lines.append(f"  {name:<12} {val:.2f}ms")
        return "\n".join(lines)


def _pct(values: list[float]) -> dict:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def run_random_agent(
    cfg: Config | None = None,
    steps: int = 400,
    seed: int = 0,
    env: BowPvPEnv | None = None,
    verbose: bool = True,
    charge_bias: float = 0.75,
) -> SmokeResult:
    """Drive the env with random actions and collect diagnostics.

    ``charge_bias`` biases the ``use`` sub-action toward held, because a
    uniformly random policy releases the bow every other tick and never
    reaches the 3-tick minimum draw -- so no arrow ever fires and the
    delayed-credit path goes untested. The bias makes the smoke test actually
    exercise charge, release and hit attribution.
    """
    cfg = cfg or Config()
    owns_env = env is None
    env = env or BowPvPEnv(cfg)
    rng = np.random.default_rng(seed)
    spec = env.action_spec

    buffer = RolloutBuffer()
    ticks, ages, releases = [], [], 0
    stage_totals: dict[str, float] = {}
    episodes, dropped = 0, 0
    total_reward = 0.0

    obs, _ = env.reset(seed=seed)
    t_start = time.perf_counter()

    for _ in range(steps):
        action = spec.sample(rng)
        action[9] = int(rng.random() < charge_bias)  # bias `use` toward held
        obs, reward, terminated, truncated, info = env.step(action)

        buffer.add(reward)
        total_reward += reward
        releases += int(info["released"])

        for credit in info["credits"]:
            if buffer.apply_credit(credit.step_idx, credit.amount):
                total_reward += credit.amount
            else:
                dropped += 1

        diag = info["diag"]
        ticks.append(diag["tick_ms"])
        ages.append(diag["frame_age_ms"])
        for key in ("capture_ms", "preprocess_ms", "perception_ms", "inject_ms", "sleep_ms"):
            stage_totals[key] = stage_totals.get(key, 0.0) + diag[key]

        if terminated or truncated:
            episodes += 1
            obs, _ = env.reset()

    wall = time.perf_counter() - t_start
    if owns_env:
        env.close()

    result = SmokeResult(
        steps=steps,
        episodes=episodes,
        wall_seconds=wall,
        achieved_hz=steps / wall if wall > 0 else 0.0,
        total_reward=total_reward,
        credits_applied=buffer.credited,
        credits_dropped=dropped,
        releases=releases,
        tick_ms=_pct(ticks),
        frame_age_ms=_pct(ages),
        stage_ms={k: v / steps for k, v in stage_totals.items()},
    )
    if verbose:
        print(result.report())
    return result
