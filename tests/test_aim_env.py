"""Stage A aim environment, and the transfer contract it must uphold."""

import numpy as np
import pytest

from mcaim.action.space import IDX_USE
from mcaim.config import Config
from mcaim.env.aim_env import CURRICULUM, SCALAR_LEN, AimConfig, AimEnv
from mcaim.env.bow_env import BowPvPEnv
from mcaim.perception.noise import DetectorNoise, NoiseConfig
from mcaim.types import TargetGeometry


@pytest.fixture
def env():
    return AimEnv(AimConfig(stage=0))


# --- the transfer contract -------------------------------------------------
def test_action_space_matches_the_real_env(env):
    """A policy trained here must drop into BowPvPEnv unchanged."""
    cfg = Config()
    cfg.capture.width, cfg.capture.height = 160, 90
    cfg.env.decision_hz = 1000.0
    real = BowPvPEnv(cfg)
    try:
        np.testing.assert_array_equal(env.action_space.nvec, real.action_space.nvec)
    finally:
        real.close()


def test_scalar_layout_matches_the_real_env(env):
    """Same length and same ordering, so the input layer transfers."""
    cfg = Config()
    cfg.capture.width, cfg.capture.height = 160, 90
    cfg.env.decision_hz = 1000.0
    real = BowPvPEnv(cfg)
    try:
        obs, _ = env.reset(seed=0)
        real_obs, _ = real.reset(seed=0)
        assert obs.shape == real_obs["scalars"].shape == (SCALAR_LEN,)
    finally:
        real.close()


# --- env mechanics ---------------------------------------------------------
def test_reset_returns_conforming_observation(env):
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["stage"] == CURRICULUM[0].name


def test_charge_accumulates_and_releases(env):
    env.reset(seed=0)
    hold = env.action_spec.noop()
    hold[IDX_USE] = 1
    for _ in range(20):
        env.step(hold)
    assert env.input.state.charge_ticks == 20

    _, _, _, _, info = env.step(env.action_spec.noop())
    assert info["released"] and info["shots"] == 1


def test_hit_credit_is_delayed_and_retroactive(env):
    """The hit must land on the release step, not the step it resolves on."""
    env.reset(seed=0)
    # Point exactly where the solver says we should.
    want_yaw, want_pitch = env.required_aim(20)
    env.cam_yaw, env.cam_pitch = want_yaw, want_pitch

    hold = env.action_spec.noop()
    hold[IDX_USE] = 1
    for _ in range(20):
        env.step(hold)

    _, _, _, _, release_info = env.step(env.action_spec.noop())
    release_step = env._step_idx - 1
    assert release_info["credits"] == [], "hit cannot be known at release time"

    for _ in range(30):
        _, _, _, _, info = env.step(env.action_spec.noop())
        if info["credits"]:
            assert info["credits"][0].step_idx == release_step
            return
    pytest.fail("hit credit never arrived")


def test_firing_below_minimum_draw_is_penalised(env):
    env.reset(seed=0)
    hold = env.action_spec.noop()
    hold[IDX_USE] = 1
    env.step(hold)  # 1 tick of charge only
    _, reward, _, _, info = env.step(env.action_spec.noop())
    assert reward < 0 and info["shots"] == 0


def test_episode_ends_after_the_shot_budget():
    env = AimEnv(AimConfig(stage=0, shots_per_episode=2))
    env.reset(seed=0)
    hold = env.action_spec.noop()
    hold[IDX_USE] = 1
    terminated = False
    for _ in range(3):
        for _ in range(20):
            env.step(hold)
        _, _, terminated, _, _ = env.step(env.action_spec.noop())
        if terminated:
            break
    assert terminated


def test_curriculum_stages_get_progressively_harder():
    for prev, nxt in zip(CURRICULUM, CURRICULUM[1:]):
        harder = (
            nxt.strafe_amp > prev.strafe_amp
            or nxt.range_max > prev.range_max
            or nxt.range_drift > prev.range_drift
            or nxt.strafe_period < prev.strafe_period
        )
        assert harder, f"{nxt.name} is not harder than {prev.name}"


def test_stationary_stages_have_no_lateral_motion():
    env = AimEnv(AimConfig(stage=0, staleness_frames=0))
    env.reset(seed=0)
    start = env.bearing
    for _ in range(50):
        env.step(env.action_spec.noop())
    assert env.bearing == pytest.approx(start)


# --- noise model -----------------------------------------------------------
def test_clean_noise_is_a_passthrough():
    noise = DetectorNoise(NoiseConfig.clean())
    truth = TargetGeometry(1.5, -2.0, 20.0, 3.0, 0.0, visible=True)
    out = noise(truth)
    assert out.yaw_err == pytest.approx(truth.yaw_err)
    assert out.range_blocks == pytest.approx(truth.range_blocks)


def test_noise_perturbs_but_stays_near_truth():
    noise = DetectorNoise(NoiseConfig(), np.random.default_rng(0))
    truth = TargetGeometry(0.0, 0.0, 20.0, 0.0, 0.0, visible=True)
    samples = [noise(truth) for _ in range(400)]
    visible = [s for s in samples if s.visible]
    assert len(visible) > 300, "dropout should be occasional, not dominant"
    yaws = np.array([s.yaw_err for s in visible])
    assert abs(yaws.mean()) < 1.0 and yaws.std() < 1.5


def test_bias_is_constant_within_an_episode():
    """A fixed offset behaves differently from jitter and must not resample."""
    cfg = NoiseConfig(yaw_jitter_deg=0.0, pitch_jitter_deg=0.0, range_rel_jitter=0.0,
                      range_abs_jitter=0.0, rate_jitter_deg_s=0.0, dropout_prob=0.0)
    noise = DetectorNoise(cfg, np.random.default_rng(1))
    truth = TargetGeometry(0.0, 0.0, 20.0, 0.0, 0.0, visible=True)
    vals = {round(noise(truth).yaw_err, 9) for _ in range(20)}
    assert len(vals) == 1


def test_dropout_lasts_multiple_frames():
    """Occlusion is bursty; single-frame dropouts would be unrealistically easy."""
    cfg = NoiseConfig(dropout_prob=1.0, dropout_len=4)
    noise = DetectorNoise(cfg, np.random.default_rng(0))
    truth = TargetGeometry(0.0, 0.0, 20.0, 0.0, 0.0, visible=True)
    assert sum(not noise(truth).visible for _ in range(4)) == 4


def test_invisible_target_stays_invisible():
    noise = DetectorNoise(NoiseConfig())
    assert not noise(TargetGeometry.absent()).visible


def test_noise_does_not_delay_the_camera_relative_angle():
    """Latency belongs on the target, not on our own camera angle.

    Delaying camera-relative geometry makes a controller re-apply corrections
    it already made -- oscillation, not latency. Guards that regression.
    """
    noise = DetectorNoise(NoiseConfig.clean())
    a = noise(TargetGeometry(5.0, 0.0, 20.0, 0.0, 0.0, visible=True))
    b = noise(TargetGeometry(0.0, 0.0, 20.0, 0.0, 0.0, visible=True))
    assert a.yaw_err == pytest.approx(5.0)
    assert b.yaw_err == pytest.approx(0.0), "must reflect the current camera"
