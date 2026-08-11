"""Stub detectors for the harness phase.

``ColorBlobDetector`` is the default. It is a genuine pixels-in, boxes-out
detector -- it finds the synthetic opponent by colour rather than reading world
state -- so the full chain (render -> detect -> geometry -> observation) is
exercised end to end on the dev machine. Swapping in the Phase 1 learned
detector changes nothing above this interface.

``OracleDetector`` reads ground truth from the synthetic world. It exists to
measure the geometry pipeline in isolation and to upper-bound what a perfect
detector would give; it is synthetic-only and must never be used against a
live client.
"""

from __future__ import annotations

import numpy as np

from ..types import Detection
from .base import CLASS_OPPONENT, Detector


class ColorBlobDetector(Detector):
    """Finds the synthetic magenta marker by colour dominance.

    SYNTHETIC WORLD ONLY. This will NOT work on real Minecraft frames and is
    not a prototype of anything -- it gets deleted in Phase 1.

    Real players cannot be found by colour at all: skins are arbitrary, armour
    changes appearance, and the damage tint briefly recolours everyone. The
    marker is magenta specifically so that nothing here can be mistaken for a
    colour rule that might transfer.

    The bottom of the frame is still excluded, which is the one realistic
    lesson this class carries: HUD elements are part of the visual field and
    will distract a naive detector on real frames too.
    """

    def __init__(self, exclude_bottom_frac: float = 0.12, min_pixels: int = 12):
        self.exclude_bottom_frac = exclude_bottom_frac
        self.min_pixels = min_pixels

    def detect(self, img: np.ndarray) -> list[Detection]:
        if img.ndim != 3 or img.shape[2] < 3:
            return []
        h = img.shape[0]
        cutoff = int(h * (1.0 - self.exclude_bottom_frac))
        region = img[:cutoff]

        r = region[..., 0].astype(np.int16)
        g = region[..., 1].astype(np.int16)
        b = region[..., 2].astype(np.int16)
        # Magenta: red and blue both high, green low.
        mask = (r > 120) & (b > 120) & (r - g > 60) & (b - g > 60)

        if mask.sum() < self.min_pixels:
            return []
        ys, xs = np.nonzero(mask)
        bbox = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        conf = float(min(1.0, mask.sum() / 200.0))
        return [Detection(bbox=bbox, cls=CLASS_OPPONENT, conf=conf)]


class OracleDetector(Detector):
    """Ground truth straight from the synthetic world. Synthetic use only."""

    def __init__(self, world):
        self.world = world

    def detect(self, img: np.ndarray) -> list[Detection]:
        box = self.world.target_screen_box()
        if box is None:
            return []
        return [Detection(bbox=box, cls=CLASS_OPPONENT, conf=1.0)]


def build_detector(name: str, world=None) -> Detector:
    if name in ("stub", "blob", "color"):
        return ColorBlobDetector()
    if name == "oracle":
        if world is None:
            raise ValueError("oracle detector requires a synthetic world")
        return OracleDetector(world)
    raise ValueError(f"unknown detector '{name}'")
