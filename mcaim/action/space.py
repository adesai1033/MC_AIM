"""Factored multi-discrete action space.

Ten independent sub-actions emitted simultaneously each step:

    [ W, A, S, D, jump, sprint, mouse_dx, mouse_dy, attack, use ]

Two properties matter for bow play specifically:

1. ``use`` is a *held* binary. Holding it across frames IS charging; setting it
   false IS releasing. There is no "charge" action -- charge duration is an
   emergent property of the policy's held-input sequence.

2. Mouse bins are non-linear. Aim correction at 30 blocks needs sub-pixel-class
   precision near zero, while repositioning needs 30+ px/tick. A linear bin set
   fine enough for the former needs hundreds of bins to reach the latter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import ActionConfig

# Index of each sub-action within the action vector.
IDX_FORWARD = 0
IDX_LEFT = 1
IDX_BACK = 2
IDX_RIGHT = 3
IDX_JUMP = 4
IDX_SPRINT = 5
IDX_DX = 6
IDX_DY = 7
IDX_ATTACK = 8
IDX_USE = 9
N_FACTORS = 10

FACTOR_NAMES = (
    "forward",
    "left",
    "back",
    "right",
    "jump",
    "sprint",
    "mouse_dx",
    "mouse_dy",
    "attack",
    "use",
)


@dataclass(frozen=True)
class AgentAction:
    """A decoded action. ``dx``/``dy`` are *relative* mouse deltas in pixels."""

    forward: bool = False
    left: bool = False
    back: bool = False
    right: bool = False
    jump: bool = False
    sprint: bool = False
    dx: float = 0.0
    dy: float = 0.0
    attack: bool = False
    use: bool = False


def build_mouse_bins(magnitudes: tuple[float, ...]) -> np.ndarray:
    """Signed, strictly increasing bin centres from unsigned magnitudes.

    ``(0, 0.5, 1, 2)`` -> ``[-2, -1, -0.5, 0, 0.5, 1, 2]``.
    """
    mags = sorted(set(float(m) for m in magnitudes))
    if mags[0] != 0.0:
        raise ValueError("mouse magnitudes must include 0.0")
    if any(m < 0 for m in mags):
        raise ValueError("mouse magnitudes must be unsigned")
    positive = mags[1:]
    values = [-m for m in reversed(positive)] + [0.0] + positive
    return np.asarray(values, dtype=np.float32)


class ActionSpec:
    """Encodes/decodes between the multi-discrete vector and ``AgentAction``."""

    def __init__(self, cfg: ActionConfig | None = None):
        self.cfg = cfg or ActionConfig()
        self.mouse_bins = build_mouse_bins(self.cfg.mouse_magnitudes)
        self.n_mouse_bins = len(self.mouse_bins)
        self.zero_bin = int(np.argmin(np.abs(self.mouse_bins)))

    @property
    def nvec(self) -> np.ndarray:
        return np.array(
            [2, 2, 2, 2, 2, 2, self.n_mouse_bins, self.n_mouse_bins, 2, 2],
            dtype=np.int64,
        )

    def noop(self) -> np.ndarray:
        a = np.zeros(N_FACTORS, dtype=np.int64)
        a[IDX_DX] = self.zero_bin
        a[IDX_DY] = self.zero_bin
        return a

    def decode(self, action) -> AgentAction:
        a = np.asarray(action, dtype=np.int64).reshape(-1)
        if a.shape[0] != N_FACTORS:
            raise ValueError(f"expected {N_FACTORS} factors, got {a.shape[0]}")
        if not np.all((a >= 0) & (a < self.nvec)):
            raise ValueError(f"action out of range: {a.tolist()} vs nvec {self.nvec.tolist()}")
        return AgentAction(
            forward=bool(a[IDX_FORWARD]),
            left=bool(a[IDX_LEFT]),
            back=bool(a[IDX_BACK]),
            right=bool(a[IDX_RIGHT]),
            jump=bool(a[IDX_JUMP]) and self.cfg.allow_jump,
            sprint=bool(a[IDX_SPRINT]) and self.cfg.allow_sprint,
            dx=float(self.mouse_bins[a[IDX_DX]]),
            dy=float(self.mouse_bins[a[IDX_DY]]),
            attack=bool(a[IDX_ATTACK]) and self.cfg.allow_attack,
            use=bool(a[IDX_USE]),
        )

    def encode(self, act: AgentAction) -> np.ndarray:
        """Inverse of ``decode``; dx/dy snap to the nearest bin.

        Used by behaviour cloning to map recorded human mouse motion onto the
        discrete space. The snapping is lossy -- that loss is exactly why the
        bin set is dense near zero.
        """
        a = np.zeros(N_FACTORS, dtype=np.int64)
        a[IDX_FORWARD] = int(act.forward)
        a[IDX_LEFT] = int(act.left)
        a[IDX_BACK] = int(act.back)
        a[IDX_RIGHT] = int(act.right)
        a[IDX_JUMP] = int(act.jump)
        a[IDX_SPRINT] = int(act.sprint)
        a[IDX_DX] = self.nearest_bin(act.dx)
        a[IDX_DY] = self.nearest_bin(act.dy)
        a[IDX_ATTACK] = int(act.attack)
        a[IDX_USE] = int(act.use)
        return a

    def nearest_bin(self, value: float) -> int:
        return int(np.argmin(np.abs(self.mouse_bins - float(value))))

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return np.array(
            [rng.integers(0, n) for n in self.nvec], dtype=np.int64
        )
