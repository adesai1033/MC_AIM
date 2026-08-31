"""PPO for Stage A aim training. CleanRL-derived, single file.

The one thing this does that stock PPO does not: **retroactive credit**.

``env.step`` returns the immediate reward, but a hit is only confirmed once the
arrow lands, 6-30 steps after the release that earned it. The environment
surfaces that as ``info["credits"] = [Credit(step_idx, amount)]``, and this
loop adds each amount to the rollout buffer *at the row where that step was
stored* -- not at the current row. Getting this wrong does not crash; it
quietly attaches the hit reward to whatever the agent happened to be doing a
second later, which destroys the signal the whole design exists to provide.

Hyperparameters differ from stock CleanRL for the same reason:
``gamma=0.999`` (a 0.99 horizon is ~100 steps, too tight once charge plus
flight spans 30-50) and ``gae_lambda=0.97`` to push advantage further back
toward the release decision.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ..config import RewardConfig
from ..env.aim_env import CURRICULUM, AimConfig, AimEnv
from ..model.aim_policy import AimActorCritic
from ..perception.noise import NoiseConfig


@dataclass
class PPOAimConfig:
    total_timesteps: int = 2_000_000
    num_envs: int = 16
    num_steps: int = 256          # must exceed max arrow flight in steps
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.999
    gae_lambda: float = 0.97
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.2
    # Entropy sums across the ten factored heads, so it runs ~10x larger than
    # a single-head problem. The usual 0.01 therefore applies ~10x the
    # intended exploration pressure and pins the policy at uniform random.
    ent_coef: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    use_gru: bool = True
    seed: int = 1
    device: str = "auto"
    # Curriculum: advance when the recent hit rate clears the current stage's
    # bar (``Stage.advance_hit_rate``, calibrated per stage against the
    # scripted oracle's noise-limited ceiling). Set this to force one flat bar
    # across every stage instead -- ablations only; a flat bar high enough to
    # be meaningful early is unreachable on the fast-target stages.
    curriculum: bool = True
    advance_hit_rate: float | None = None
    advance_min_shots: int = 300
    start_stage: int = 0
    log_every: int = 10
    # Periodic checkpointing: every N updates, write <checkpoint_dir>/latest.pt
    # via an atomic replace, so an interrupted multi-hour run loses minutes of
    # progress instead of all of it. None disables.
    checkpoint_dir: str | None = None
    checkpoint_every: int = 25
    # Warm start: load model weights from a save_checkpoint file and pick the
    # curriculum up at the stage it had reached. Optimizer state, LR schedule
    # and the step counter start fresh -- total_timesteps is the *additional*
    # budget, and the entropy/LR annealing restarts, which is acceptable for
    # continuing a killed run but makes resumed and unbroken runs differ.
    resume_from: str | None = None


@dataclass
class TrainStats:
    updates: int = 0
    global_step: int = 0
    stage: int = 0
    hit_rate: float = 0.0
    credits_applied: int = 0
    credits_dropped: int = 0
    history: list[dict] = field(default_factory=list)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class VecAimEnv:
    """Minimal synchronous vector env.

    AimEnv is pure Python and microseconds per step, so subprocess workers
    would cost more in IPC than they save. Running N in one process is both
    simpler and faster here.
    """

    def __init__(self, n: int, cfg: AimConfig, noise: NoiseConfig, reward: RewardConfig,
                 seed: int = 0):
        self.envs = [AimEnv(AimConfig(**vars(cfg)), reward, noise) for _ in range(n)]
        self.n = n
        self._seeds = [seed + i for i in range(n)]

    def reset(self) -> np.ndarray:
        return np.stack([e.reset(seed=s)[0] for e, s in zip(self.envs, self._seeds)])

    def step(self, actions: np.ndarray):
        obs, rewards, dones, infos = [], [], [], []
        for env, action in zip(self.envs, actions):
            o, r, term, trunc, info = env.step(action)
            done = term or trunc
            if done:
                o, _ = env.reset()
            obs.append(o)
            rewards.append(r)
            dones.append(done)
            infos.append(info)
        return np.stack(obs), np.array(rewards, np.float32), np.array(dones, np.float32), infos

    def set_stage(self, idx: int) -> None:
        for env in self.envs:
            env.set_stage(idx)

    def reset_stats(self) -> None:
        for env in self.envs:
            env.stats = {"shots": 0, "hits": 0}

    @property
    def totals(self) -> tuple[int, int]:
        shots = sum(e.stats["shots"] for e in self.envs)
        hits = sum(e.stats["hits"] for e in self.envs)
        return shots, hits


def save_checkpoint(path: Path, agent: AimActorCritic, use_gru: bool,
                    stats: TrainStats) -> None:
    """Write a checkpoint via tmp-file + atomic replace.

    A kill mid-write leaves the previous checkpoint intact rather than a
    half-written file torch.load cannot read.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {"model": agent.state_dict(), "nvec": agent.nvec.tolist(),
         "use_gru": use_gru, "obs_dim": agent.trunk[0].in_features,
         "update": stats.updates, "global_step": stats.global_step,
         "stage": stats.stage, "hit_rate": stats.hit_rate,
         "history": stats.history},
        tmp,
    )
    tmp.replace(path)


def train(
    cfg: PPOAimConfig | None = None,
    noise: NoiseConfig | None = None,
    reward: RewardConfig | None = None,
    writer=None,
    progress=True,
) -> tuple[AimActorCritic, TrainStats]:
    cfg = cfg or PPOAimConfig()
    noise = noise if noise is not None else NoiseConfig()
    reward = reward or RewardConfig()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = resolve_device(cfg.device)

    env_cfg = AimConfig(stage=cfg.start_stage)
    envs = VecAimEnv(cfg.num_envs, env_cfg, noise, reward, seed=cfg.seed)
    obs_dim = envs.envs[0].observation_space.shape[0]
    nvec = envs.envs[0].action_space.nvec

    agent = AimActorCritic(obs_dim, nvec, use_gru=cfg.use_gru).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)

    N, T = cfg.num_envs, cfg.num_steps
    obs_buf = torch.zeros((T, N, obs_dim), device=device)
    act_buf = torch.zeros((T, N, len(nvec)), dtype=torch.long, device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    next_obs = torch.tensor(envs.reset(), dtype=torch.float32, device=device)
    next_done = torch.zeros(N, device=device)
    state = agent.initial_state(N, device)

    stats = TrainStats(stage=cfg.start_stage)

    if cfg.resume_from:
        ckpt = torch.load(cfg.resume_from, map_location=device, weights_only=True)
        if ckpt["use_gru"] != cfg.use_gru or ckpt["obs_dim"] != obs_dim:
            raise ValueError(
                f"checkpoint {cfg.resume_from} was trained with "
                f"use_gru={ckpt['use_gru']}, obs_dim={ckpt['obs_dim']}; "
                f"config wants use_gru={cfg.use_gru}, obs_dim={obs_dim}")
        agent.load_state_dict(ckpt["model"])
        stats.stage = max(cfg.start_stage, int(ckpt.get("stage", 0)))
        envs.set_stage(stats.stage)
        if progress:
            print(f"resumed {cfg.resume_from}: update {ckpt.get('update', '?')}, "
                  f"step {ckpt.get('global_step', '?'):,}, "
                  f"stage {stats.stage} ({CURRICULUM[stats.stage].name})")

    num_updates = cfg.total_timesteps // (N * T)
    start = time.perf_counter()

    for update in range(1, num_updates + 1):
        init_state = state.clone()
        if cfg.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

        # Maps env step_idx -> buffer row, per env, for this rollout only.
        # A credit whose step_idx is absent fired in a previous rollout and is
        # lost; that count is tracked rather than silently ignored.
        row_of_step: list[dict[int, int]] = [{} for _ in range(N)]

        # ---- rollout -----------------------------------------------------
        for t in range(T):
            stats.global_step += N
            obs_buf[t] = next_obs
            done_buf[t] = next_done

            with torch.no_grad():
                action, logp, _, value, state = agent.act(next_obs, state, next_done)
            val_buf[t] = value
            act_buf[t] = action
            logp_buf[t] = logp

            for i, env in enumerate(envs.envs):
                row_of_step[i][env._step_idx] = t

            obs_np, rewards, dones, infos = envs.step(action.cpu().numpy())
            rew_buf[t] = torch.tensor(rewards, device=device)

            # --- the delayed-credit contract ---
            for i, info in enumerate(infos):
                for credit in info.get("credits", ()):
                    row = row_of_step[i].get(credit.step_idx)
                    if row is None:
                        stats.credits_dropped += 1
                    else:
                        rew_buf[row, i] += credit.amount
                        stats.credits_applied += 1
                if dones[i]:
                    row_of_step[i].clear()

            next_obs = torch.tensor(obs_np, dtype=torch.float32, device=device)
            next_done = torch.tensor(dones, dtype=torch.float32, device=device)

        # ---- GAE ---------------------------------------------------------
        with torch.no_grad():
            next_value = agent.value(next_obs, state, next_done)
            advantages = torch.zeros_like(rew_buf)
            last_gae = 0.0
            for t in reversed(range(T)):
                if t == T - 1:
                    next_nonterminal = 1.0 - next_done
                    next_values = next_value
                else:
                    next_nonterminal = 1.0 - done_buf[t + 1]
                    next_values = val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * next_values * next_nonterminal - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

        # ---- optimise ----------------------------------------------------
        # Recurrent PPO minibatches over *environments*, not timesteps: a
        # sequence must stay contiguous in time for the GRU to be replayed.
        env_inds = np.arange(N)
        envs_per_batch = max(1, N // cfg.num_minibatches)
        clipfracs, approx_kl = [], torch.tensor(0.0)

        for _ in range(cfg.update_epochs):
            np.random.shuffle(env_inds)
            for start_i in range(0, N, envs_per_batch):
                mb_envs = env_inds[start_i : start_i + envs_per_batch]

                _, newlogp, entropy, newvalue, _ = agent.act(
                    obs_buf[:, mb_envs].reshape(-1, obs_dim),
                    init_state[:, mb_envs],
                    done_buf[:, mb_envs].reshape(-1),
                    act_buf[:, mb_envs].reshape(-1, len(nvec)),
                )

                mb_adv = advantages[:, mb_envs].reshape(-1)
                mb_logp = logp_buf[:, mb_envs].reshape(-1)
                mb_ret = returns[:, mb_envs].reshape(-1)
                mb_val = val_buf[:, mb_envs].reshape(-1)

                logratio = newlogp - mb_logp
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())

                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef),
                ).mean()

                v_clipped = mb_val + torch.clamp(
                    newvalue - mb_val, -cfg.clip_coef, cfg.clip_coef
                )
                v_loss = 0.5 * torch.max(
                    (newvalue - mb_ret) ** 2, (v_clipped - mb_ret) ** 2
                ).mean()

                loss = pg_loss - cfg.ent_coef * entropy.mean() + cfg.vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                optimizer.step()

            if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                break

        # ---- curriculum + logging ----------------------------------------
        stats.updates = update
        shots, hits = envs.totals
        stats.hit_rate = hits / shots if shots else 0.0

        advance_bar = (cfg.advance_hit_rate if cfg.advance_hit_rate is not None
                       else CURRICULUM[stats.stage].advance_hit_rate)
        if cfg.curriculum and shots >= cfg.advance_min_shots and \
                stats.hit_rate >= advance_bar and \
                stats.stage < len(CURRICULUM) - 1:
            stats.stage += 1
            envs.set_stage(stats.stage)
            envs.reset_stats()
            if progress:
                print(f"  -> advancing to stage {stats.stage}: {CURRICULUM[stats.stage].name}")

        row = {
            "update": update,
            "global_step": stats.global_step,
            "stage": stats.stage,
            "stage_name": CURRICULUM[stats.stage].name,
            "hit_rate": stats.hit_rate,
            "shots": shots,
            "mean_reward": rew_buf.mean().item(),
            "value_loss": v_loss.item(),
            "policy_loss": pg_loss.item(),
            "entropy": entropy.mean().item(),
            "approx_kl": approx_kl.item(),
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
            "sps": int(stats.global_step / (time.perf_counter() - start)),
        }
        stats.history.append(row)

        if writer is not None:
            for key in ("hit_rate", "mean_reward", "value_loss", "policy_loss",
                        "entropy", "approx_kl", "clipfrac", "stage"):
                writer.add_scalar(f"train/{key}", row[key], stats.global_step)

        if progress and (update % cfg.log_every == 0 or update == 1):
            print(
                f"upd {update:4d} | step {stats.global_step:>9,} | "
                f"{row['stage_name']:<16} | hit {stats.hit_rate * 100:5.1f}% | "
                f"R {row['mean_reward']:+.4f} | ent {row['entropy']:.2f} | "
                f"{row['sps']:,} sps"
            )

        if cfg.checkpoint_dir and update % cfg.checkpoint_every == 0:
            save_checkpoint(Path(cfg.checkpoint_dir) / "latest.pt",
                            agent, cfg.use_gru, stats)

        if shots > 4000:  # keep the hit-rate window recent
            envs.reset_stats()

    if stats.credits_dropped:
        pct = 100 * stats.credits_dropped / max(1, stats.credits_applied + stats.credits_dropped)
        print(f"\nnote: {stats.credits_dropped:,} credits ({pct:.1f}%) fell outside "
              f"their rollout. Raise num_steps if this is large.")

    return agent, stats
