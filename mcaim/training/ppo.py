"""PPO training loop.  [STUB -- Phase 4+]

Not implemented this deliverable. This file records the hyperparameters that
differ from stock CleanRL and why, since those differences are the whole
reason for building on a single-file implementation rather than SB3.

The delayed-credit contract (non-negotiable)
--------------------------------------------
``env.step`` returns the immediate reward. Hit confirmation for a shot fired N
steps earlier arrives later via ``info["credits"]`` and MUST be added to the
rollout buffer at ``credit.step_idx``::

    obs, reward, term, trunc, info = env.step(action)
    buffer.rewards[step] = reward
    for credit in info["credits"]:
        if credit.step_idx >= buffer_start:
            buffer.rewards[credit.step_idx - buffer_start] += credit.amount
        else:
            dropped += 1   # shot resolved after its rollout was flushed

Ignoring ``credits`` silently destroys the signal: the hit reward lands on
whatever the agent happened to be doing ~1s after the shot instead of on the
aim-and-release that earned it. ``mcaim.training.random_agent.RolloutBuffer``
is the reference implementation.

**Rollout length must exceed maximum arrow flight time.** At 20Hz with a 2s
flight window that is 40 steps, so ``num_steps`` of 128+ keeps nearly all
credits inside their own rollout. Track ``dropped`` -- a nonzero rate means
credit is being lost at rollout boundaries.

Hyperparameters that differ from stock CleanRL
----------------------------------------------
    gamma        0.999   (vs 0.99) -- 0.99 gives a ~100-step horizon which is
                         too tight once charge plus flight spans 30-50 steps.
    gae_lambda   0.97    (vs 0.95) -- propagates advantage further back
                         toward the release decision.
    num_steps    128+    must exceed max flight time in steps (see above).
    ent_coef     0.01    factored heads need per-head entropy, not one scalar
                         over the joint action.

Phase 2 additionally needs a KL penalty toward the behaviour-cloned policy:
BC trains the policy head but leaves the value head random, so the first PPO
updates produce large, badly-estimated advantages that can wipe out the
warm-start entirely.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PPOConfig:
    """Hyperparameters. Defaults are tuned for delayed credit, not Atari."""

    total_timesteps: int = 10_000_000
    learning_rate: float = 2.5e-4
    num_steps: int = 128
    gamma: float = 0.999
    gae_lambda: float = 0.97
    num_minibatches: int = 4
    update_epochs: int = 4
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    bc_kl_coef: float = 0.5  # Phase 2 only: anchor to the BC policy


def train(*args, **kwargs):  # pragma: no cover - stub
    raise NotImplementedError(
        "PPO is stubbed for deliverable 1. Validate the harness first:\n"
        "  python scripts/smoke_synthetic.py\n"
        "  python scripts/smoke_live.py --inject-only   (on Windows)"
    )
