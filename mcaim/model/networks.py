"""Policy/value network.  [STUB -- Phase 2+]

Not implemented this deliverable: the harness must be proven with a random
agent first. This file records the intended shape and the reasoning, so the
decisions are visible before anyone writes training code.

Architecture
------------
Three encoders, concatenated, then a recurrent core:

    wide  (C,128,128) -> conv stack        -> 512
    fovea (C, 96, 96) -> separate conv stack -> 256
    scalars + audio   -> MLP                -> 128
                                                |
                                        concat (896)
                                                |
                                          GRU (512)
                                          /        \\
                             policy heads          value head

Decisions worth flagging:

* **Separate conv stacks, not a shared one.** The two views have different
  statistics -- the wide canvas is context at ~10x downscale, the fovea is
  native-resolution detail. Sharing weights forces one filter bank to serve
  both scales.

* **Factored policy heads.** Ten independent heads over the multi-discrete
  action, not one head over the ~14k-way product. The product space is
  unlearnable at this sample budget; independence per sub-action is the
  standard and correct simplification.

* **GRU over frame-stacking.** Charge duration can run 20+ steps and arrow
  flight another 10-30. A 4-frame stack cannot represent either. Frame-stack
  remains available as an ablation.

* **Value head sees the same observation.** No asymmetric actor-critic: it
  would be easy to feed privileged state to the critic only, and it is
  standard practice in self-play research, but it drifts from "the agent
  perceives what a human perceives". Flagging it as a deliberate choice
  rather than an oversight -- revisit only if value learning stalls.
"""

from __future__ import annotations

WIDE_EMBED_DIM = 512
FOVEA_EMBED_DIM = 256
SCALAR_EMBED_DIM = 128
GRU_HIDDEN_DIM = 512


class ActorCritic:  # pragma: no cover - stub
    """Placeholder. Implement in Phase 2 alongside behaviour cloning."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Model is stubbed for deliverable 1. The harness is validated with "
            "mcaim.training.random_agent and mcaim.training.scripted_agent first."
        )
