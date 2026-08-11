"""Detector noise model -- domain randomisation for the aim bootstrap.

Stage A trains aim against perfect, analytically-computed geometry. A real CNN
detector will not deliver that: its boxes jitter, its range estimate is biased
and noisy, and it misses frames entirely under occlusion or motion blur. A
policy trained only on clean inputs is brittle to exactly those imperfections,
so the sim-to-real gap reappears -- relocated from pixels into the scalars.

The fix is to degrade the oracle during training so the policy never sees a
perfect input. Defaults below are derived from the pixel geometry:

  * yaw/pitch  ~0.083 deg per pixel at 1280x720 / 70 deg FOV, so a few pixels
                of box jitter is a few tenths of a degree.
  * range      the weak term. It inverts apparent height, so absolute error
                grows with distance -- about +-0.1 blocks at 10 and +-1.6 at
                40 for a single pixel of height error. Modelled as relative
                noise that grows with range.
  * dropout    occlusion, motion blur, the target leaving frame.
  * bias       a detector may consistently centre on the torso rather than the
                midpoint; a fixed offset is harder to learn around than jitter.
  * staleness  detection runs on an already-captured frame.

These magnitudes are estimates. Once a real detector exists, measure its error
against logged ground truth and set these from the measured distribution --
that closes the loop instead of guessing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..types import TargetGeometry


@dataclass
class NoiseConfig:
    """All magnitudes are 1-sigma unless stated."""

    yaw_jitter_deg: float = 0.25
    pitch_jitter_deg: float = 0.25
    # Range error as a fraction of true range, plus a floor in blocks.
    range_rel_jitter: float = 0.06
    range_abs_jitter: float = 0.15
    # Rates are differenced, so their noise is amplified; modelled directly.
    rate_jitter_deg_s: float = 4.0
    # Probability the detector misses the target on a given frame.
    dropout_prob: float = 0.03
    # Consecutive frames a dropout lasts once it starts.
    dropout_len: int = 3
    # Fixed per-episode offsets, redrawn on reset.
    bias_yaw_deg: float = 0.15
    bias_pitch_deg: float = 0.30
    bias_range_rel: float = 0.04
    # NOTE: detection latency is deliberately NOT modelled here.
    #
    # TargetGeometry is camera-relative, so delaying it would also delay the
    # agent's own camera angle -- which is proprioception and always known
    # exactly. Doing so makes the controller re-apply corrections it has
    # already made, producing pure oscillation rather than realistic error.
    # Latency belongs on the *target's* state, so the environment applies it
    # (AimEnv.staleness_frames) against a current camera.

    @staticmethod
    def clean() -> NoiseConfig:
        """No degradation. For measuring the upper bound."""
        return NoiseConfig(
            yaw_jitter_deg=0.0, pitch_jitter_deg=0.0, range_rel_jitter=0.0,
            range_abs_jitter=0.0, rate_jitter_deg_s=0.0, dropout_prob=0.0,
            bias_yaw_deg=0.0, bias_pitch_deg=0.0, bias_range_rel=0.0,
        )

    @staticmethod
    def harsh() -> NoiseConfig:
        """Pessimistic -- an early, undertrained detector."""
        return NoiseConfig(
            yaw_jitter_deg=0.6, pitch_jitter_deg=0.6, range_rel_jitter=0.15,
            range_abs_jitter=0.4, rate_jitter_deg_s=10.0, dropout_prob=0.08,
            dropout_len=5, bias_yaw_deg=0.4, bias_pitch_deg=0.7,
            bias_range_rel=0.10,
        )


class DetectorNoise:
    """Degrades ground-truth geometry to look like a real detector's output."""

    def __init__(self, cfg: NoiseConfig | None = None, rng: np.random.Generator | None = None):
        self.cfg = cfg or NoiseConfig()
        self.rng = rng or np.random.default_rng(0)
        self._bias = (0.0, 0.0, 0.0)
        self._dropout_left = 0
        self._history: deque[TargetGeometry] = deque(maxlen=8)
        self.reset()

    def reset(self, rng: np.random.Generator | None = None) -> None:
        if rng is not None:
            self.rng = rng
        c = self.cfg
        # Bias is fixed within an episode: a systematic offset the policy could
        # in principle adapt to, unlike per-frame jitter.
        self._bias = (
            float(self.rng.normal(0.0, c.bias_yaw_deg)) if c.bias_yaw_deg else 0.0,
            float(self.rng.normal(0.0, c.bias_pitch_deg)) if c.bias_pitch_deg else 0.0,
            float(self.rng.normal(0.0, c.bias_range_rel)) if c.bias_range_rel else 0.0,
        )
        self._dropout_left = 0
        self._history.clear()

    def __call__(self, truth: TargetGeometry) -> TargetGeometry:
        c = self.cfg
        if not truth.visible:
            return TargetGeometry.absent()

        # Dropout runs in bursts -- occlusion lasts more than one frame.
        if self._dropout_left > 0:
            self._dropout_left -= 1
            return TargetGeometry.absent()
        if c.dropout_prob > 0.0 and self.rng.random() < c.dropout_prob:
            self._dropout_left = max(0, c.dropout_len - 1)
            return TargetGeometry.absent()

        b_yaw, b_pitch, b_range = self._bias
        rng = self.rng

        yaw = truth.yaw_err + b_yaw + self._n(c.yaw_jitter_deg)
        pitch = truth.pitch_err + b_pitch + self._n(c.pitch_jitter_deg)

        rel = c.range_rel_jitter * truth.range_blocks
        rng_blocks = truth.range_blocks * (1.0 + b_range) + self._n(
            float(np.hypot(rel, c.range_abs_jitter))
        )
        rng_blocks = max(0.5, rng_blocks)

        return TargetGeometry(
            yaw_err=float(yaw),
            pitch_err=float(pitch),
            range_blocks=float(rng_blocks),
            yaw_rate=float(truth.yaw_rate + self._n(c.rate_jitter_deg_s)),
            pitch_rate=float(truth.pitch_rate + self._n(c.rate_jitter_deg_s)),
            visible=True,
        )

    def _n(self, sigma: float) -> float:
        return float(self.rng.normal(0.0, sigma)) if sigma > 0.0 else 0.0
