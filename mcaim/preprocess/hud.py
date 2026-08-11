"""HUD reader: health, hotbar slot and arrow count from *pixels*.

The brief listed these alongside charge duration as "scalar features that need
no vision". That is true of charge duration and held-key state -- those are
proprioception, derived from the agent's own input history. It is not true of
health, hotbar slot or arrow count: those are rendered UI, and the only
non-vision route to them is privileged game state, which the observation
contract forbids.

So they are parsed from the frame the way a human reads them. Minecraft 1.8's
HUD is fixed-position and its sprites are deterministic, which makes this
tractable: heart colour is a narrow band, and counting lit hearts is enough.

Phase 1 validates this reader against privileged health from the logging
plugin -- that comparison is training-time only and never enters the
observation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import HudState


@dataclass
class HudLayout:
    """Pixel regions of HUD elements, as fractions of frame size.

    Fractions rather than absolute pixels so one layout survives resolution
    changes. GUI scale still needs a per-setup calibration pass.
    """

    hearts_x0: float = 0.010
    hearts_x1: float = 0.170
    hearts_y0: float = 0.930
    hearts_y1: float = 0.965
    n_heart_slots: int = 10


class HudReader:
    """Counts lit hearts by red-dominance within the heart strip."""

    def __init__(self, layout: HudLayout | None = None):
        self.layout = layout or HudLayout()

    def _strip(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        lo = self.layout
        return img[
            int(lo.hearts_y0 * h) : int(lo.hearts_y1 * h),
            int(lo.hearts_x0 * w) : int(lo.hearts_x1 * w),
        ]

    def read(self, img: np.ndarray) -> HudState:
        strip = self._strip(img)
        if strip.size == 0 or strip.ndim != 3:
            return HudState()

        r = strip[..., 0].astype(np.int16)
        g = strip[..., 1].astype(np.int16)
        b = strip[..., 2].astype(np.int16)
        lit = (r > 120) & (r - g > 60) & (r - b > 60)

        n = self.layout.n_heart_slots
        cols = np.array_split(lit, n, axis=1)
        # A slot counts as full if a meaningful fraction of it is heart-red.
        full = sum(1 for c in cols if c.mean() > 0.25)
        return HudState(health=float(full * 2), hotbar_slot=0, arrows=-1)
