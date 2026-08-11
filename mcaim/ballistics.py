"""Minecraft 1.8 arrow ballistics.

Physics knowledge, not privileged game state. Used by the synthetic world (to
simulate), the scripted aimer (a validation controller), and reward shaping.
The RL policy never calls any of this -- discovering it is the agent's job.

Per-tick integration matching the 1.8 arrow entity:

    pos += vel
    vel *= 0.99      # drag
    vel.y -= 0.05    # gravity

On drag, honestly scoped: firing at the no-drag elevation under real physics
misses by only ~0.15 blocks at 40 and ~0.59 at 50, both inside a player's
0.9-block half-height. So the closed-form approximation this replaces was not
actually breaking shots at normal bow range. It diverges past ~60 blocks, and
since Stage A trains aim in simulation and transfers the policy to the real
game, it is worth getting exactly right rather than approximately right.
"""

from __future__ import annotations

import math
from functools import lru_cache

# --- 1.8 constants ---------------------------------------------------------
DRAG = 0.99                 # per-tick velocity multiplier in air
GRAVITY_PER_TICK = 0.05     # blocks/tick^2
FULL_CHARGE_TICKS = 20      # 1.0s to full draw
MIN_FIRE_TICKS = 3          # below this the bow does not fire
MAX_SPEED_PER_TICK = 3.0    # blocks/tick at full charge
TICKS_PER_SECOND = 20.0

PLAYER_HEIGHT = 1.8
PLAYER_WIDTH = 0.6


def charge_power(charge_ticks: int) -> float:
    """Draw fraction in [0, 1].

    1.8 computes power as t/20 clamped to 1, where t is ticks held. Below
    MIN_FIRE_TICKS the bow does not fire at all.
    """
    return min(max(charge_ticks, 0), FULL_CHARGE_TICKS) / FULL_CHARGE_TICKS


def initial_speed(charge_ticks: int) -> float:
    """Launch speed in blocks/tick."""
    return MAX_SPEED_PER_TICK * charge_power(charge_ticks)


def simulate(
    elevation_deg: float,
    charge_ticks: int,
    max_ticks: int = 400,
) -> list[tuple[float, float, int]]:
    """Trajectory as (horizontal_distance, height, tick) from the launch point.

    ``elevation_deg`` is degrees above horizontal, so positive aims up.
    """
    v0 = initial_speed(charge_ticks)
    if v0 <= 0.0:
        return []
    rad = math.radians(elevation_deg)
    vx, vy = v0 * math.cos(rad), v0 * math.sin(rad)
    x = y = 0.0

    out: list[tuple[float, float, int]] = []
    for tick in range(1, max_ticks + 1):
        x += vx
        y += vy
        vx *= DRAG
        vy = vy * DRAG - GRAVITY_PER_TICK
        out.append((x, y, tick))
        if y < -256.0:  # fell out of any plausible engagement
            break
    return out


def _height_at(distance: float, elevation_deg: float, charge_ticks: int) -> float:
    """Arrow height when it first reaches ``distance`` horizontally.

    Linearly interpolates within the tick that crosses the target distance;
    without that the answer is quantised to ~3 blocks at full charge.
    """
    traj = simulate(elevation_deg, charge_ticks)
    prev_x = prev_y = 0.0
    for x, y, _ in traj:
        if x >= distance:
            span = x - prev_x
            frac = (distance - prev_x) / span if span > 1e-9 else 0.0
            return prev_y + frac * (y - prev_y)
        prev_x, prev_y = x, y
    return float("-inf")  # never got there


@lru_cache(maxsize=8192)
def _solve_elevation(distance_q: int, charge_ticks: int, dy_q: int) -> float:
    """Cached bisection. Distances quantised to 0.1 blocks for cache hits."""
    distance = distance_q / 10.0
    target_dy = dy_q / 10.0
    if distance <= 0.0 or charge_ticks < MIN_FIRE_TICKS:
        return 0.0

    lo, hi = -30.0, 60.0
    if _height_at(distance, hi, charge_ticks) < target_dy:
        return hi  # out of range even at the best angle

    for _ in range(40):
        mid = (lo + hi) / 2.0
        if _height_at(distance, mid, charge_ticks) < target_dy:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def required_elevation_deg(
    distance: float, charge_ticks: int = FULL_CHARGE_TICKS, height_delta: float = 0.0
) -> float:
    """Degrees above horizontal needed to hit a target at ``distance``.

    ``height_delta`` is the target's height relative to the shooter's eye.
    """
    return _solve_elevation(int(round(distance * 10)), int(charge_ticks),
                            int(round(height_delta * 10)))


def required_pitch_deg(
    distance: float, charge_ticks: int = FULL_CHARGE_TICKS, height_delta: float = 0.0
) -> float:
    """Camera pitch needed, in Minecraft's convention (negative = looking up)."""
    return -required_elevation_deg(distance, charge_ticks, height_delta)


def drop_degrees(distance: float, charge_ticks: int = FULL_CHARGE_TICKS) -> float:
    """How far above a level target you must aim. Always >= 0."""
    return max(0.0, required_elevation_deg(distance, charge_ticks))


@lru_cache(maxsize=8192)
def _flight_ticks(distance_q: int, charge_ticks: int) -> float:
    """Ticks for an arrow to travel ``distance`` on its correct arc."""
    distance = distance_q / 10.0
    if distance <= 0.0 or charge_ticks < MIN_FIRE_TICKS:
        return 0.0
    elev = required_elevation_deg(distance, charge_ticks)
    traj = simulate(elev, charge_ticks)
    prev_x, prev_t = 0.0, 0.0
    for x, _, tick in traj:
        if x >= distance:
            span = x - prev_x
            frac = (distance - prev_x) / span if span > 1e-9 else 0.0
            return prev_t + frac * (tick - prev_t)
        prev_x, prev_t = x, float(tick)
    return float(len(traj))


def flight_time(distance: float, charge_ticks: int = FULL_CHARGE_TICKS) -> float:
    """Seconds of flight. This is the lead time for a moving target."""
    return _flight_ticks(int(round(distance * 10)), int(charge_ticks)) / TICKS_PER_SECOND


def max_range(charge_ticks: int = FULL_CHARGE_TICKS) -> float:
    """Furthest reachable level target, by simulating the optimal arc."""
    best = 0.0
    for elev in range(0, 61, 1):
        traj = simulate(float(elev), charge_ticks)
        prev_x = prev_y = 0.0
        for x, y, _ in traj:
            if prev_y >= 0.0 > y:
                span_y = prev_y - y
                frac = prev_y / span_y if span_y > 1e-9 else 0.0
                best = max(best, prev_x + frac * (x - prev_x))
                break
            prev_x, prev_y = x, y
    return best


def hit_tolerance_deg(distance: float) -> float:
    """Angular half-width of a player-sized target at ``distance``."""
    return math.degrees(math.atan2(PLAYER_WIDTH / 2.0, max(distance, 0.5)))
