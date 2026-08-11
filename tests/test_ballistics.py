"""1.8 arrow ballistics.

These matter more than typical unit tests: Stage A trains aim in simulation and
transfers the policy to the real game, so any physics error transfers with it.
"""

import math

import pytest

from mcaim import ballistics as b


def test_full_charge_speed_matches_1_8():
    assert b.initial_speed(20) == pytest.approx(3.0)
    assert b.initial_speed(10) == pytest.approx(1.5)
    assert b.initial_speed(0) == 0.0


def test_charge_is_clamped_at_full_draw():
    """Holding past 20 ticks gains nothing in 1.8."""
    assert b.initial_speed(40) == b.initial_speed(20)


def test_solver_actually_hits_the_target():
    """The solved elevation must put the arrow at height 0 at that distance."""
    for d in (5.0, 10.0, 20.0, 30.0, 45.0):
        elev = b.required_elevation_deg(d, 20)
        assert b._height_at(d, elev, 20) == pytest.approx(0.0, abs=1e-3)


def test_solver_handles_uphill_and_downhill():
    up = b.required_elevation_deg(20.0, 20, height_delta=3.0)
    level = b.required_elevation_deg(20.0, 20, height_delta=0.0)
    down = b.required_elevation_deg(20.0, 20, height_delta=-3.0)
    assert up > level > down


def test_drop_increases_with_range():
    drops = [b.drop_degrees(d, 20) for d in (5, 10, 20, 30, 40)]
    assert all(x < y for x, y in zip(drops, drops[1:]))


def test_weaker_charge_needs_more_elevation():
    """Why the low-charge penalty exists: weak arrows drop hard."""
    assert b.required_elevation_deg(20.0, 10) > b.required_elevation_deg(20.0, 20)


def test_flight_time_grows_with_distance():
    times = [b.flight_time(d, 20) for d in (5, 10, 20, 40)]
    assert all(x < y for x, y in zip(times, times[1:]))


def test_flight_time_is_physically_plausible():
    """~0.34s at 20 blocks -- the delay the credit machinery must bridge."""
    assert 0.30 < b.flight_time(20.0, 20) < 0.40
    assert b.flight_time(20.0, 20) * 20 > 6, "should span several decision steps"


def test_drag_is_actually_applied():
    """Horizontal velocity must decay -- that is what drag means."""
    traj = b.simulate(0.0, 20, max_ticks=40)
    steps = [x2 - x1 for (x1, _, _), (x2, _, _) in zip(traj, traj[1:])]
    assert all(s2 < s1 for s1, s2 in zip(steps, steps[1:])), "no horizontal decay"
    assert steps[-1] < steps[0] * 0.9


def test_drag_matters_only_at_long_range():
    """Quantifies when the no-drag approximation actually breaks.

    Firing at the no-drag elevation under real physics stays inside a player's
    0.9-block half-height out to ~50 blocks, so the approximation would not
    have caused misses at normal bow range. It diverges beyond that, which is
    why the accurate integration is worth having for long shots.
    """
    def no_drag_elev(d):
        t = d / (b.initial_speed(20) * b.TICKS_PER_SECOND)
        return math.degrees(math.atan2(0.5 * 20.0 * t * t, d))

    for d in (10.0, 20.0, 30.0, 40.0):
        assert abs(b._height_at(d, no_drag_elev(d), 20)) < 0.9

    far = 70.0
    assert abs(b._height_at(far, no_drag_elev(far), 20)) > 0.9


def test_max_range_matches_1_8():
    """Real 1.8 arrows carry ~120 blocks at full charge."""
    assert 100 < b.max_range(20) < 140


def test_max_range_scales_with_charge():
    assert b.max_range(20) > b.max_range(10) > b.max_range(5)


def test_below_minimum_draw_does_not_fire():
    assert b.required_elevation_deg(20.0, b.MIN_FIRE_TICKS - 1) == 0.0
    assert b.flight_time(20.0, b.MIN_FIRE_TICKS - 1) == 0.0


def test_hit_tolerance_shrinks_with_range():
    assert b.hit_tolerance_deg(10) > b.hit_tolerance_deg(30)
    # A player is genuinely a sub-degree target at typical bow range.
    assert b.hit_tolerance_deg(20) < 1.0


def test_solver_is_cached():
    """Training runs millions of steps; an uncached bisection would dominate."""
    b._solve_elevation.cache_clear()
    b.required_elevation_deg(20.0, 20)
    b.required_elevation_deg(20.0, 20)
    assert b._solve_elevation.cache_info().hits >= 1
