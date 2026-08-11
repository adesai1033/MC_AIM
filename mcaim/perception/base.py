"""Object detector interface.

The detector consumes a frame and returns screen-space boxes. It never sees
game state -- at inference it is pixels in, boxes out, which is what keeps the
observation pure.

Phase 1 trains the real implementation on auto-labelled data: privileged
server-side entity positions plus camera orientation, projected into screen
coordinates, yield thousands of exact boxes with no hand labelling. That use of
privileged data is training-time only and never enters an observation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import Detection

CLASS_OPPONENT = "opponent"
CLASS_ARROW = "arrow"


class Detector(ABC):
    @abstractmethod
    def detect(self, img: np.ndarray) -> list[Detection]:
        """Boxes for this frame. Pixels in, boxes out. No privileged input."""

    def reset(self) -> None:
        return None

    def best(self, img: np.ndarray, cls: str = CLASS_OPPONENT) -> Detection | None:
        candidates = [d for d in self.detect(img) if d.cls == cls]
        return max(candidates, key=lambda d: d.conf) if candidates else None
