"""Reward computation and delayed-credit attribution.

Training-time signal only. Nothing here ever enters an observation.

The central problem: a good aim-and-release is confirmed by a hit ding roughly
0.3-1.5s later, which at 20Hz is 6-30 steps after the decision that earned it.
Relying on discounting alone to bridge that gap wastes the fact that the ding
is *sharply timestamped*. So each release is recorded as a ``PendingShot``
carrying its step index, and when a ding arrives it is matched back to the shot
that plausibly caused it and credited to that step.

``Env.step`` cannot revise a reward it has already returned, so retroactive
credit is surfaced through ``info["credits"]`` as ``Credit(step_idx, amount)``
and applied by the training loop to its rollout buffer. ``scripts/
smoke_synthetic.py`` demonstrates the pattern.

Known limitation: with several arrows in flight, matching is ambiguous.
FIFO-within-window is the v0 policy and is correct whenever shots resolve in
release order, which holds unless range changes sharply between releases.
"""

from __future__ import annotations

import math

from .. import ballistics as ball
from ..config import RewardConfig
from ..types import (
    AudioEvent,
    AudioEventKind,
    Credit,
    PendingShot,
    ReleaseEvent,
    TargetGeometry,
)


def potential_range(range_blocks: float, band: tuple[float, float]) -> float:
    """Potential for the effective kiting band.

    This one genuinely is potential-based shaping in the Ng et al. sense: it is
    a function of state only, and is applied as gamma*phi(s') - phi(s), so the
    optimal policy is provably unchanged. Contrast with the aim-alignment term
    below, which is not.
    """
    lo, hi = band
    if range_blocks <= 0.0:
        return 0.0
    if lo <= range_blocks <= hi:
        return 1.0
    dist = lo - range_blocks if range_blocks < lo else range_blocks - hi
    return math.exp(-dist / 8.0)


class RewardComputer:
    """Turns audio events, releases and geometry into rewards and credits."""

    def __init__(self, cfg: RewardConfig, gamma: float = 0.999):
        self.cfg = cfg
        self.gamma = gamma
        self._pending: list[PendingShot] = []
        self._prev_potential: float | None = None
        self._global_step = 0
        self.stats = {"hits": 0, "shots": 0, "hurts": 0, "unmatched_dings": 0}

    def reset(self) -> None:
        self._pending.clear()
        self._prev_potential = None

    # -- shaping anneal ----------------------------------------------------
    def aim_align_weight(self) -> float:
        """Annealed to zero over training.

        Aim-alignment-at-release is an event-triggered bonus, not a potential
        function, so Ng et al.'s policy-invariance guarantee does not cover it
        and it can shift the optimum. Annealing it to zero means the policy
        finishes training against the true objective while still getting the
        dense early guidance that makes ballistic aiming learnable at all.
        """
        if self.cfg.aim_align_anneal_steps <= 0:
            return self.cfg.aim_align
        frac = min(1.0, self._global_step / self.cfg.aim_align_anneal_steps)
        return self.cfg.aim_align * (1.0 - frac)

    def set_global_step(self, step: int) -> None:
        self._global_step = step

    # -- release bookkeeping ----------------------------------------------
    def on_release(self, release: ReleaseEvent, aim_error_deg: float | None = None) -> float:
        """Record a shot; return the immediate (shaping) reward for it."""
        self.stats["shots"] += 1
        self._pending.append(
            PendingShot(
                release=release,
                expires_at_ns=release.t_ns + int(self.cfg.flight_max_ms * 1e6),
            )
        )

        reward = 0.0
        if aim_error_deg is not None:
            # exp falloff: full credit when dead on, ~0 beyond a few degrees.
            reward += self.aim_align_weight() * math.exp(-abs(aim_error_deg) / 3.0)
        if release.charge_ticks < self.cfg.min_useful_charge_ticks:
            # Weak arrows drop hard and travel slowly; discourage spamming them.
            reward -= self.cfg.low_charge_penalty
        return reward

    # -- audio events ------------------------------------------------------
    def on_events(self, events: list[AudioEvent], step_idx: int) -> tuple[float, list[Credit]]:
        """Immediate reward for this step, plus retroactive credits."""
        immediate = 0.0
        credits: list[Credit] = []

        for ev in events:
            if ev.kind is AudioEventKind.HIT_DING:
                credit = self._match_ding(ev)
                if credit is not None:
                    credits.append(credit)
                else:
                    # No plausible shot: credit the current step rather than
                    # discard the signal outright.
                    self.stats["unmatched_dings"] += 1
                    immediate += self.cfg.hit
                self.stats["hits"] += 1
            elif ev.kind is AudioEventKind.OWN_HURT:
                immediate += self.cfg.hurt
                self.stats["hurts"] += 1

        self._expire(events[-1].t_ns if events else None)
        return immediate, credits

    def _match_ding(self, ev: AudioEvent) -> Credit | None:
        """FIFO-match a ding to the oldest unresolved shot inside the window."""
        lo = int(self.cfg.flight_min_ms * 1e6)
        hi = int(self.cfg.flight_max_ms * 1e6)
        for shot in self._pending:
            if shot.resolved:
                continue
            dt = ev.t_ns - shot.release.t_ns
            if lo <= dt <= hi:
                shot.resolved = True
                amount = self.cfg.hit
                if self.cfg.damage_weighted_hits:
                    # The ding carries no damage information, but the charge
                    # at release is proprioception and dominates damage.
                    # Launch speed, not impact speed: the range this arrow
                    # actually travelled is unknown here. (Unmatched dings
                    # still fall back to a flat `hit` -- no shot, no charge.)
                    amount *= (
                        ball.launch_damage(shot.release.charge_ticks)
                        / ball.FULL_CHARGE_BASE_DAMAGE
                    )
                return Credit(
                    step_idx=shot.release.step_idx,
                    amount=amount,
                    reason=f"hit_ding+{dt / 1e6:.0f}ms",
                )
        return None

    def _expire(self, now_ns_: int | None) -> None:
        if now_ns_ is None:
            return
        self._pending = [
            s for s in self._pending if not s.resolved and s.expires_at_ns >= now_ns_
        ]

    # -- per-step shaping --------------------------------------------------
    def shaping(self, geom: TargetGeometry) -> float:
        """Potential-based range keeping. Safe: preserves the optimal policy."""
        if self.cfg.range_potential <= 0.0:
            return 0.0
        phi = self.cfg.range_potential * potential_range(
            geom.range_blocks if geom.visible else 0.0, self.cfg.range_band
        )
        prev = self._prev_potential
        self._prev_potential = phi
        if prev is None:
            return 0.0
        return self.gamma * phi - prev

    def terminal(self, won: bool) -> float:
        return self.cfg.win if won else self.cfg.loss

    @property
    def pending_count(self) -> int:
        return sum(1 for s in self._pending if not s.resolved)
