"""Environment harness tests, including the observation-purity contract."""

import numpy as np
import pytest

from mcaim.action.space import IDX_DX, IDX_DY, IDX_USE
from mcaim.config import Config
from mcaim.env.bow_env import BowPvPEnv


@pytest.fixture
def env():
    cfg = Config()
    cfg.capture.width, cfg.capture.height = 320, 180
    cfg.env.decision_hz = 1000.0  # logic tests, not timing tests
    cfg.env.max_episode_steps = 200
    e = BowPvPEnv(cfg)
    yield e
    e.close()


def test_reset_returns_conforming_observation(env):
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["step_idx"] == 0


def test_step_returns_conforming_observation(env):
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_spec.noop())
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)


def test_observation_keys_are_exactly_the_contract(env):
    """Pixels + audio + own inputs. Nothing else may appear."""
    obs, _ = env.reset(seed=0)
    assert set(obs.keys()) == {"wide", "fovea", "audio", "scalars"}


def test_observation_is_independent_of_privileged_state(env):
    """The purity check.

    Mutate hidden world state that is invisible on screen -- the opponent's
    health -- and confirm the observation does not change. If a privileged
    value ever leaks into the observation, this fails.
    """
    obs_a, _ = env.reset(seed=0)
    env.world.opponent_health = 3.0  # not rendered anywhere
    obs_b, _ = env._observe()

    for key in obs_a:
        np.testing.assert_array_equal(
            obs_a[key], obs_b[key], err_msg=f"privileged state leaked into '{key}'"
        )


def test_own_health_does_reach_the_observation_via_hud(env):
    """Our own health is legitimately observable -- it is drawn on the HUD."""
    env.reset(seed=0)
    obs_full, _ = env._observe()
    env.world.health = 6.0  # redraws fewer hearts
    obs_hurt, _ = env._observe()
    assert not np.array_equal(obs_full["scalars"], obs_hurt["scalars"])


def test_charge_accumulates_while_use_is_held(env):
    env.reset(seed=0)
    hold = env.action_spec.noop()
    hold[IDX_USE] = 1
    for expected in range(1, 6):
        _, _, _, _, info = env.step(hold)
        assert env.input.state.charge_ticks == expected
        assert not info["released"]


def test_releasing_use_emits_a_release_with_charge(env):
    env.reset(seed=0)
    hold = env.action_spec.noop()
    hold[IDX_USE] = 1
    for _ in range(10):
        env.step(hold)

    _, _, _, _, info = env.step(env.action_spec.noop())
    assert info["released"] is True
    assert info["charge_ticks"] == 10


def test_charge_resets_after_release(env):
    env.reset(seed=0)
    hold = env.action_spec.noop()
    hold[IDX_USE] = 1
    for _ in range(5):
        env.step(hold)
    env.step(env.action_spec.noop())
    assert env.input.state.charge_ticks == 0


def test_mouse_action_moves_the_camera(env):
    env.reset(seed=0)
    start = env.world.cam_yaw
    a = env.action_spec.noop()
    a[IDX_DX] = env.action_spec.n_mouse_bins - 1  # largest positive
    env.step(a)
    assert env.world.cam_yaw != start


def test_reset_releases_held_inputs(env):
    """Otherwise an episode boundary leaves keys stuck down."""
    env.reset(seed=0)
    held = env.action_spec.noop()
    held[IDX_USE] = 1
    held[0] = 1  # forward
    env.step(held)
    env.reset(seed=0)
    assert not env.input.state.use
    assert not env.input.state.forward
    assert env.input.state.charge_ticks == 0


def test_truncation_at_max_episode_steps():
    cfg = Config()
    cfg.capture.width, cfg.capture.height = 160, 90
    cfg.env.decision_hz = 1000.0
    cfg.env.max_episode_steps = 5
    e = BowPvPEnv(cfg)
    e.reset(seed=0)
    truncated = False
    for _ in range(5):
        *_, truncated, _ = e.step(e.action_spec.noop())[1:]
    assert truncated
    e.close()


def test_seed_controls_the_scenario(env):
    env.reset(seed=1)
    a = (env.world.distance, env.world.bearing)
    env.reset(seed=2)
    b = (env.world.distance, env.world.bearing)
    env.reset(seed=1)
    c = (env.world.distance, env.world.bearing)
    assert a != b, "different seeds must give different scenarios"
    assert a == c, "the same seed must reproduce a scenario"


def test_diagnostics_are_reported(env):
    env.reset(seed=0)
    _, _, _, _, info = env.step(env.action_spec.noop())
    for key in ("tick_ms", "capture_ms", "preprocess_ms", "perception_ms", "frame_age_ms"):
        assert key in info["diag"]


def test_close_is_idempotent(env):
    env.reset(seed=0)
    env.close()
    env.close()
