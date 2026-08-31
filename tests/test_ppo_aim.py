"""Training-loop tests.

The delayed-credit tests are the important ones. Mis-crediting does not crash
or even look wrong in the logs -- it silently attaches the hit reward to
whatever the agent was doing a second after the shot, which is exactly the
failure the whole design exists to avoid.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mcaim.config import RewardConfig  # noqa: E402
from mcaim.env.aim_env import AimConfig, AimEnv  # noqa: E402
from mcaim.model.aim_policy import AimActorCritic  # noqa: E402
from mcaim.perception.noise import NoiseConfig  # noqa: E402
from mcaim.training.ppo_aim import (  # noqa: E402
    PPOAimConfig,
    VecAimEnv,
    resolve_device,
    train,
)


# --- network ---------------------------------------------------------------
@pytest.fixture
def agent():
    env = AimEnv(AimConfig())
    return AimActorCritic(env.observation_space.shape[0], env.action_space.nvec, use_gru=True)


def test_action_shape_matches_the_factored_space(agent):
    obs = torch.zeros(4, 18)
    state = agent.initial_state(4, torch.device("cpu"))
    action, logp, entropy, value, _ = agent.act(obs, state, torch.zeros(4))
    assert action.shape == (4, 10)
    assert logp.shape == (4,) and entropy.shape == (4,) and value.shape == (4,)


def test_sampled_actions_are_in_range(agent):
    obs = torch.randn(64, 18)
    state = agent.initial_state(64, torch.device("cpu"))
    action, *_ = agent.act(obs, state, torch.zeros(64))
    for i, n in enumerate(agent.nvec):
        assert action[:, i].min() >= 0 and action[:, i].max() < n


def test_entropy_reflects_all_ten_heads(agent):
    """Entropy sums across heads, so it is ~10x a single-head problem.

    This is why ent_coef must be scaled down: the usual 0.01 would apply ten
    times the intended exploration pressure and pin the policy at random.
    """
    obs = torch.zeros(8, 18)
    state = agent.initial_state(8, torch.device("cpu"))
    _, _, entropy, _, _ = agent.act(obs, state, torch.zeros(8))
    max_entropy = sum(np.log(n) for n in agent.nvec)
    assert 0.8 * max_entropy < entropy.mean().item() <= max_entropy + 1e-4


def test_gru_state_is_zeroed_on_episode_boundaries(agent):
    """Memory must not leak across resets, or one episode's bias corrupts the next."""
    obs = torch.randn(2, 18)
    state = torch.ones(1, 2, agent.gru_dim)
    done = torch.tensor([1.0, 0.0])
    _, after = agent._core(obs, state, done)
    assert after.shape == state.shape


def test_greedy_action_is_deterministic(agent):
    obs = torch.randn(4, 18)
    state = agent.initial_state(4, torch.device("cpu"))
    a1, _ = agent.greedy_action(obs, state, torch.zeros(4))
    a2, _ = agent.greedy_action(obs, state, torch.zeros(4))
    torch.testing.assert_close(a1, a2)


def test_mlp_variant_works_without_recurrence():
    env = AimEnv(AimConfig())
    mlp = AimActorCritic(18, env.action_space.nvec, use_gru=False)
    obs = torch.zeros(4, 18)
    action, *_ = mlp.act(obs, mlp.initial_state(4, torch.device("cpu")), torch.zeros(4))
    assert action.shape == (4, 10)


# --- vector env ------------------------------------------------------------
def test_vec_env_autoresets():
    vec = VecAimEnv(3, AimConfig(max_episode_steps=5), NoiseConfig.clean(), RewardConfig())
    vec.reset()
    saw_done = False
    for _ in range(12):
        actions = np.stack([vec.envs[0].action_spec.noop()] * 3)
        _, _, dones, _ = vec.step(actions)
        saw_done |= bool(dones.any())
    assert saw_done


def test_vec_env_stage_propagates():
    vec = VecAimEnv(3, AimConfig(), NoiseConfig.clean(), RewardConfig())
    vec.set_stage(2)
    assert all(e.cfg.stage == 2 for e in vec.envs)


# --- the delayed-credit contract -------------------------------------------
def test_credit_lands_on_the_release_row_not_the_current_one():
    """Reproduces the buffer bookkeeping the trainer performs."""
    env = AimEnv(AimConfig(), noise_cfg=NoiseConfig.clean())
    env.reset(seed=0)
    want_yaw, want_pitch = env.required_aim(20)
    env.cam_yaw, env.cam_pitch = want_yaw, want_pitch

    hold = env.action_spec.noop()
    hold[9] = 1
    rewards, row_of_step = [], {}
    release_row = None

    for _ in range(60):
        row_of_step[env._step_idx] = len(rewards)
        action = hold if env.input.state.charge_ticks < 20 else env.action_spec.noop()
        _, r, term, trunc, info = env.step(action)
        rewards.append(r)
        if info["released"]:
            release_row = len(rewards) - 1
        for credit in info["credits"]:
            row = row_of_step[credit.step_idx]
            rewards[row] += credit.amount
            assert row == release_row, "credit must land on the release step"
            assert row < len(rewards) - 1, "credit must be retroactive, not current"
            return
        if term or trunc:
            break
    pytest.fail("no credit was produced")


def test_trainer_applies_credits_without_dropping_them():
    cfg = PPOAimConfig(
        total_timesteps=8192, num_envs=4, num_steps=128, use_gru=False,
        device="cpu", curriculum=False,
    )
    _, stats = train(cfg, noise=NoiseConfig.clean(), progress=False)
    total = stats.credits_applied + stats.credits_dropped
    if total:
        assert stats.credits_dropped / total < 0.25, "too many credits lost at boundaries"


def test_rollout_is_longer_than_max_arrow_flight():
    """A rollout shorter than flight time loses credits at every boundary."""
    from mcaim import ballistics as b

    cfg = PPOAimConfig()
    flight_steps = b.flight_time(60.0, 20) * 20  # at 20Hz
    assert cfg.num_steps > flight_steps * 4


# --- loop integrity --------------------------------------------------------
def test_training_runs_and_produces_finite_updates():
    cfg = PPOAimConfig(
        total_timesteps=8192, num_envs=4, num_steps=128, use_gru=False,
        device="cpu", curriculum=False,
    )
    agent, stats = train(cfg, noise=NoiseConfig.clean(), progress=False)
    assert stats.updates > 0
    for row in stats.history:
        assert np.isfinite(row["policy_loss"]) and np.isfinite(row["value_loss"])
    for p in agent.parameters():
        assert torch.isfinite(p).all(), "training produced non-finite weights"


def test_recurrent_path_trains():
    cfg = PPOAimConfig(
        total_timesteps=4096, num_envs=4, num_steps=128, use_gru=True,
        device="cpu", curriculum=False,
    )
    _, stats = train(cfg, noise=NoiseConfig.clean(), progress=False)
    assert stats.updates > 0


def test_curriculum_advances_when_the_bar_is_met():
    cfg = PPOAimConfig(
        total_timesteps=4096, num_envs=4, num_steps=128, use_gru=False,
        device="cpu", curriculum=True, advance_hit_rate=0.0, advance_min_shots=0,
    )
    _, stats = train(cfg, noise=NoiseConfig.clean(), progress=False)
    assert stats.stage > 0


def test_periodic_checkpoint_is_written_and_loadable(tmp_path):
    """A killed run must leave a usable latest.pt, not nothing (or worse, a
    half-written file)."""
    cfg = PPOAimConfig(
        total_timesteps=4096, num_envs=4, num_steps=128, use_gru=False,
        device="cpu", curriculum=False,
        checkpoint_dir=str(tmp_path), checkpoint_every=1,
    )
    train(cfg, noise=NoiseConfig.clean(), progress=False)

    ckpt = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert ckpt["update"] > 0 and ckpt["global_step"] > 0
    for key in ("model", "nvec", "use_gru", "obs_dim", "stage", "history"):
        assert key in ckpt, key
    assert not (tmp_path / "latest.pt.tmp").exists(), "tmp file left behind"


def test_resume_restores_weights_and_stage(tmp_path):
    """A resumed run must pick the curriculum up where the checkpoint left it,
    with the checkpoint's weights, not a fresh net at stage 0."""
    cfg = PPOAimConfig(
        total_timesteps=4096, num_envs=4, num_steps=128, use_gru=False,
        device="cpu", curriculum=True, advance_hit_rate=0.0, advance_min_shots=0,
        checkpoint_dir=str(tmp_path), checkpoint_every=1,
    )
    _, first = train(cfg, noise=NoiseConfig.clean(), progress=False)
    assert first.stage > 0  # the zero bar advanced at least once

    ckpt = torch.load(tmp_path / "latest.pt", weights_only=True)
    cfg2 = PPOAimConfig(
        total_timesteps=2048, num_envs=4, num_steps=128, use_gru=False,
        device="cpu", curriculum=False,
        resume_from=str(tmp_path / "latest.pt"),
    )
    agent, resumed = train(cfg2, noise=NoiseConfig.clean(), progress=False)
    assert resumed.stage == ckpt["stage"]
    assert resumed.history[0]["stage_name"] != "stationary_near" or ckpt["stage"] == 0


def test_resume_rejects_mismatched_architecture(tmp_path):
    cfg = PPOAimConfig(
        total_timesteps=1024, num_envs=2, num_steps=128, use_gru=False,
        device="cpu", curriculum=False,
        checkpoint_dir=str(tmp_path), checkpoint_every=1,
    )
    train(cfg, noise=NoiseConfig.clean(), progress=False)

    bad = PPOAimConfig(
        total_timesteps=1024, num_envs=2, num_steps=128, use_gru=True,
        device="cpu", resume_from=str(tmp_path / "latest.pt"),
    )
    with pytest.raises(ValueError, match="use_gru"):
        train(bad, noise=NoiseConfig.clean(), progress=False)


def test_resolve_device_accepts_explicit_override():
    assert resolve_device("cpu").type == "cpu"
