"""Actor-critic for Stage A aim training.

Scalars only -- no CNN. Aim is a control problem over ~6 numbers, so pixels add
cost without information. The pixel branches arrive in Stage B with the real
detector; this network is the part that transfers.

Two design points worth stating:

**Factored heads.** Ten independent categorical distributions, one per
sub-action, not a single head over their ~14k-way product. The joint space is
unlearnable at this sample budget. Log-probs sum and entropies sum, which is
exact under the independence assumption the action space already encodes.

**Optional GRU.** The observation is nearly Markov -- charge and target rate
are both in the vector -- so an MLP can learn the basic aim. But the detector
noise model applies a *fixed per-episode bias*, and a bias is only correctable
by something that can accumulate evidence across steps. That is precisely what
recurrence buys, and it is why the scripted controller (memoryless) collapses
under noise while a recurrent policy need not. Ablate with ``use_gru=False``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias: float = 0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias)
    return layer


class AimActorCritic(nn.Module):
    """MLP trunk -> optional GRU -> factored policy heads + value head."""

    def __init__(
        self,
        obs_dim: int,
        nvec: np.ndarray,
        hidden_dim: int = 256,
        gru_dim: int = 128,
        use_gru: bool = True,
    ):
        super().__init__()
        self.nvec = np.asarray(nvec, dtype=np.int64)
        self.use_gru = use_gru
        self.gru_dim = gru_dim if use_gru else hidden_dim

        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )

        if use_gru:
            self.gru = nn.GRU(hidden_dim, gru_dim)
            for name, param in self.gru.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, 1.0)

        # One head per sub-action. Small init std keeps the initial policy
        # close to uniform, which matters here: a policy that starts confident
        # about the mouse bins explores almost nothing.
        self.heads = nn.ModuleList(
            [layer_init(nn.Linear(self.gru_dim, int(n)), std=0.01) for n in self.nvec]
        )
        self.critic = layer_init(nn.Linear(self.gru_dim, 1), std=1.0)

    # -- recurrence --------------------------------------------------------
    def initial_state(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch, self.gru_dim, device=device)

    def _core(
        self, obs: torch.Tensor, state: torch.Tensor, done: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the trunk and (if enabled) the GRU over a flat batch.

        ``obs`` is (T*B, obs_dim); ``done`` is (T*B,). Hidden state is zeroed
        at episode boundaries so memory never leaks across resets -- without
        that, a per-episode bias learned in one episode corrupts the next.
        """
        hidden = self.trunk(obs)
        if not self.use_gru:
            return hidden, state

        batch = state.shape[1]
        hidden = hidden.reshape(-1, batch, self.trunk[-2].out_features)
        done = done.reshape(-1, batch)

        outputs = []
        for h, d in zip(hidden, done):
            state = state * (1.0 - d).view(1, -1, 1)
            out, state = self.gru(h.unsqueeze(0), state)
            outputs.append(out)
        return torch.flatten(torch.cat(outputs), 0, 1), state

    # -- api ---------------------------------------------------------------
    def value(
        self, obs: torch.Tensor, state: torch.Tensor, done: torch.Tensor
    ) -> torch.Tensor:
        features, _ = self._core(obs, state, done)
        return self.critic(features).flatten()

    def act(
        self,
        obs: torch.Tensor,
        state: torch.Tensor,
        done: torch.Tensor,
        action: torch.Tensor | None = None,
    ):
        """Returns (action, log_prob, entropy, value, new_state).

        Log-probs and entropies are summed across the ten heads, which is the
        exact joint quantity when the factors are independent.
        """
        features, new_state = self._core(obs, state, done)
        logits = [head(features) for head in self.heads]
        dists = [Categorical(logits=lg) for lg in logits]

        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=-1)

        log_prob = torch.stack(
            [d.log_prob(action[..., i]) for i, d in enumerate(dists)], dim=-1
        ).sum(-1)
        entropy = torch.stack([d.entropy() for d in dists], dim=-1).sum(-1)
        return action, log_prob, entropy, self.critic(features).flatten(), new_state

    @torch.no_grad()
    def greedy_action(self, obs: torch.Tensor, state: torch.Tensor, done: torch.Tensor):
        """Argmax action, for evaluation without exploration noise."""
        features, new_state = self._core(obs, state, done)
        action = torch.stack([head(features).argmax(-1) for head in self.heads], dim=-1)
        return action, new_state
