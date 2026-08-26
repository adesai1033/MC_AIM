"""Delayed-credit attribution -- the core mechanism of this deliverable.

If these tests pass but the reward still looks wrong in training, suspect the
audio detector's precision before suspecting this module.
"""

import math

import pytest

from mcaim import ballistics as b
from mcaim.config import RewardConfig
from mcaim.env.reward import RewardComputer, potential_range
from mcaim.types import AudioEvent, AudioEventKind, ReleaseEvent

MS = 1_000_000


def _release(step_idx: int, t_ns: int, charge: int = 20) -> ReleaseEvent:
    return ReleaseEvent(t_ns=t_ns, step_idx=step_idx, charge_ticks=charge)


def test_ding_credits_the_release_step_not_the_current_one():
    """The whole point: reward lands on the aim-and-release, ~15 steps back."""
    rc = RewardComputer(RewardConfig())
    t0 = 1_000_000_000
    rc.on_release(_release(step_idx=10, t_ns=t0))

    ding = AudioEvent(t_ns=t0 + 800 * MS, kind=AudioEventKind.HIT_DING)
    immediate, credits = rc.on_events([ding], step_idx=26)

    assert immediate == 0.0, "hit must not be paid to the current step"
    assert len(credits) == 1
    assert credits[0].step_idx == 10
    # Damage-weighted: a full draw is critical, worth 8/6 of the base hit.
    expected = RewardConfig().hit * b.launch_damage(20) / b.FULL_CHARGE_BASE_DAMAGE
    assert credits[0].amount == pytest.approx(expected)


def test_hit_credit_is_damage_weighted_by_charge():
    """A quick shot that connects is worth less than a full-charge crit."""
    rc = RewardComputer(RewardConfig())
    t0 = 1_000_000_000
    rc.on_release(_release(step_idx=1, t_ns=t0, charge=6))
    rc.on_release(_release(step_idx=9, t_ns=t0 + 400 * MS, charge=20))

    _, weak = rc.on_events(
        [AudioEvent(t_ns=t0 + 300 * MS, kind=AudioEventKind.HIT_DING)], step_idx=8
    )
    _, strong = rc.on_events(
        [AudioEvent(t_ns=t0 + 900 * MS, kind=AudioEventKind.HIT_DING)], step_idx=20
    )
    assert weak[0].amount < strong[0].amount
    assert strong[0].amount > RewardConfig().hit, "crit bonus exceeds the base hit"


def test_damage_weighting_can_be_disabled():
    rc = RewardComputer(RewardConfig(damage_weighted_hits=False))
    t0 = 1_000_000_000
    rc.on_release(_release(step_idx=1, t_ns=t0, charge=6))
    _, credits = rc.on_events(
        [AudioEvent(t_ns=t0 + 300 * MS, kind=AudioEventKind.HIT_DING)], step_idx=8
    )
    assert credits[0].amount == RewardConfig().hit


def test_ding_outside_flight_window_is_not_matched():
    cfg = RewardConfig()
    rc = RewardComputer(cfg)
    t0 = 1_000_000_000
    rc.on_release(_release(step_idx=5, t_ns=t0))

    # Far too late to be this arrow.
    late = AudioEvent(t_ns=t0 + 5000 * MS, kind=AudioEventKind.HIT_DING)
    immediate, credits = rc.on_events([late], step_idx=100)

    assert credits == []
    assert immediate == cfg.hit, "unmatched ding falls back to the current step"
    assert rc.stats["unmatched_dings"] == 1


def test_ding_arriving_too_soon_is_not_matched():
    """Below the minimum flight time it cannot be the shot we just fired."""
    cfg = RewardConfig()
    rc = RewardComputer(cfg)
    t0 = 1_000_000_000
    rc.on_release(_release(step_idx=5, t_ns=t0))

    too_soon = AudioEvent(t_ns=t0 + 50 * MS, kind=AudioEventKind.HIT_DING)
    _, credits = rc.on_events([too_soon], step_idx=6)
    assert credits == []


def test_two_arrows_in_flight_resolve_fifo():
    rc = RewardComputer(RewardConfig())
    t0 = 1_000_000_000
    rc.on_release(_release(step_idx=10, t_ns=t0))
    rc.on_release(_release(step_idx=14, t_ns=t0 + 200 * MS))

    _, first = rc.on_events(
        [AudioEvent(t_ns=t0 + 600 * MS, kind=AudioEventKind.HIT_DING)], step_idx=22
    )
    _, second = rc.on_events(
        [AudioEvent(t_ns=t0 + 900 * MS, kind=AudioEventKind.HIT_DING)], step_idx=28
    )

    assert first[0].step_idx == 10
    assert second[0].step_idx == 14, "second ding must not re-credit the first shot"


def test_a_shot_is_credited_only_once():
    rc = RewardComputer(RewardConfig())
    t0 = 1_000_000_000
    rc.on_release(_release(step_idx=3, t_ns=t0))

    _, first = rc.on_events(
        [AudioEvent(t_ns=t0 + 500 * MS, kind=AudioEventKind.HIT_DING)], step_idx=13
    )
    _, second = rc.on_events(
        [AudioEvent(t_ns=t0 + 700 * MS, kind=AudioEventKind.HIT_DING)], step_idx=17
    )
    assert len(first) == 1 and second == []


def test_hurt_is_immediate_not_deferred():
    """Our own hurt sound needs no attribution -- it is about the present."""
    cfg = RewardConfig()
    rc = RewardComputer(cfg)
    immediate, credits = rc.on_events(
        [AudioEvent(t_ns=1, kind=AudioEventKind.OWN_HURT)], step_idx=4
    )
    assert immediate == cfg.hurt and credits == []


def test_low_charge_is_penalised():
    cfg = RewardConfig()
    rc = RewardComputer(cfg)
    weak = rc.on_release(_release(0, 1000, charge=4), aim_error_deg=0.0)
    strong = rc.on_release(_release(1, 2000, charge=20), aim_error_deg=0.0)
    assert weak < strong


def test_aim_alignment_rewards_precision():
    rc = RewardComputer(RewardConfig())
    dead_on = rc.on_release(_release(0, 1000), aim_error_deg=0.0)
    wide = rc.on_release(_release(1, 2000), aim_error_deg=20.0)
    assert dead_on > wide


def test_aim_shaping_anneals_to_zero():
    """Not potential-based, so it must vanish or it can shift the optimum."""
    cfg = RewardConfig(aim_align=0.5, aim_align_anneal_steps=1000)
    rc = RewardComputer(cfg)

    rc.set_global_step(0)
    assert math.isclose(rc.aim_align_weight(), 0.5)
    rc.set_global_step(500)
    assert math.isclose(rc.aim_align_weight(), 0.25)
    rc.set_global_step(1000)
    assert rc.aim_align_weight() == 0.0
    rc.set_global_step(10_000)
    assert rc.aim_align_weight() == 0.0, "must stay at zero, not go negative"


def test_range_potential_peaks_inside_the_band():
    band = (8.0, 25.0)
    assert potential_range(15.0, band) == 1.0
    assert potential_range(8.0, band) == 1.0
    assert potential_range(25.0, band) == 1.0
    assert potential_range(2.0, band) < 1.0
    assert potential_range(50.0, band) < potential_range(30.0, band)


def test_range_shaping_is_potential_based():
    """F = gamma*phi(s') - phi(s): a closed loop in state must sum to ~0.

    This is what makes the shaping provably optimum-preserving (Ng et al.),
    and it is why the range term -- unlike the aim term -- needs no annealing.
    """
    from mcaim.types import TargetGeometry

    cfg = RewardConfig(range_potential=1.0)
    rc = RewardComputer(cfg, gamma=1.0)

    def geom(r):
        return TargetGeometry(0.0, 0.0, r, visible=True)

    rc.shaping(geom(15.0))  # priming call establishes phi(s0)
    total = sum(rc.shaping(geom(r)) for r in (20.0, 30.0, 10.0, 15.0))
    assert abs(total) < 1e-6, "returning to the start state must net zero shaping"


def test_reset_clears_pending_shots():
    rc = RewardComputer(RewardConfig())
    rc.on_release(_release(1, 1000))
    assert rc.pending_count == 1
    rc.reset()
    assert rc.pending_count == 0
