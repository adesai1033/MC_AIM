"""Oracle baseline, and the per-stage curriculum bars calibrated from it."""

from mcaim.env.aim_env import CURRICULUM
from mcaim.perception.noise import NoiseConfig
from mcaim.training.oracle_aim import run_oracle
from mcaim.training.ppo_aim import PPOAimConfig


def test_oracle_hits_on_clean_observations():
    """With exact equations and clean scalars, the oracle must land arrows.

    This validates the whole scalar pathway the same way scripted_agent
    validates the pixel env: if drop + lead compensation from the observation
    alone cannot hit a near-stationary target, the observation is broken.
    """
    hits, shots = run_oracle(stage=0, noise=NoiseConfig.clean(), steps=4_000)
    assert shots >= 100
    assert hits / shots > 0.5


def test_advance_bars_are_sane():
    for stage in CURRICULUM:
        assert 0.0 < stage.advance_hit_rate <= 0.5, stage.name


def test_advance_bars_fall_with_target_difficulty():
    """Moving stages must not demand stationary-stage hit rates: the noise-
    limited ceiling falls with target speed, and a bar above the ceiling
    silently freezes the curriculum at that stage forever."""
    assert CURRICULUM[0].advance_hit_rate >= CURRICULUM[3].advance_hit_rate
    moving = [s.advance_hit_rate for s in CURRICULUM[3:]]
    assert all(b <= 0.25 for b in moving)


def test_flat_bar_is_opt_in_only():
    """The trainer must default to per-stage bars; a forced flat bar is an
    ablation switch, not the training path."""
    assert PPOAimConfig().advance_hit_rate is None
