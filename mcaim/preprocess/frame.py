"""Frame preprocessing: wide canvas + native-resolution foveal crop.

The foveal crop is the single most important departure from the melee
reference implementation. A player at 30 blocks subtends roughly 3.4 degrees
vertically; in a 128x128 downscale of a 1280x720 frame that is about 6 pixels
tall, and at 84x84 it is 4 -- below what a conv stack can localise to the
sub-degree precision bow aiming needs. The crop keeps the crosshair region at
native pixel density, where the same target is ~35 pixels.

No SciPy/OpenCV dependency: area-average downsampling via reshape is exact for
integer factors and adequate (with nearest-neighbour fallback) otherwise.
"""

from __future__ import annotations

import numpy as np

from ..config import FrameConfig


def resize_nearest(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    ys = (np.arange(out_h) * h // out_h).clip(0, h - 1)
    xs = (np.arange(out_w) * w // out_w).clip(0, w - 1)
    return img[ys][:, xs]


def resize_area(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Box-filter downscale. Falls back to nearest for non-integer factors.

    Area averaging matters here: nearest-neighbour on a 10x downscale aliases
    thin features (arrows in flight, distant players) in and out between
    frames, which the temporal model would see as spurious motion.
    """
    h, w = img.shape[:2]
    if h == out_h and w == out_w:
        return img
    if h % out_h == 0 and w % out_w == 0 and h >= out_h and w >= out_w:
        fh, fw = h // out_h, w // out_w
        block = img.reshape(out_h, fh, out_w, fw, -1)
        return block.mean(axis=(1, 3)).astype(img.dtype)
    return resize_nearest(img, out_h, out_w)


def to_gray(img: np.ndarray) -> np.ndarray:
    return (img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114).astype(np.uint8)


def centre_crop(img: np.ndarray, size: int) -> np.ndarray:
    """Native-resolution square crop about the exact screen centre.

    Centred on the crosshair, which is where the aim decision is made.
    """
    h, w = img.shape[:2]
    half = size // 2
    cy, cx = h // 2, w // 2
    y0, x0 = max(0, cy - half), max(0, cx - half)
    y1, x1 = min(h, y0 + size), min(w, x0 + size)
    crop = img[y0:y1, x0:x1]
    if crop.shape[0] != size or crop.shape[1] != size:
        pad = np.zeros((size, size, img.shape[2]), dtype=img.dtype)
        pad[: crop.shape[0], : crop.shape[1]] = crop
        return pad
    return crop


class FramePreprocessor:
    """Frame -> (wide CHW uint8, fovea CHW uint8)."""

    def __init__(self, cfg: FrameConfig):
        self.cfg = cfg
        self.channels = 1 if cfg.grayscale else 3

    @property
    def wide_shape(self) -> tuple[int, int, int]:
        return (self.channels, self.cfg.wide_size, self.cfg.wide_size)

    @property
    def fovea_shape(self) -> tuple[int, int, int]:
        return (self.channels, self.cfg.fovea_size, self.cfg.fovea_size)

    def __call__(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.cfg.grayscale:
            img = to_gray(img)[..., None]

        wide = resize_area(img, self.cfg.wide_size, self.cfg.wide_size)
        fovea_src = centre_crop(img, self.cfg.fovea_source_size)
        fovea = resize_area(fovea_src, self.cfg.fovea_size, self.cfg.fovea_size)

        return self._chw(wide), self._chw(fovea)

    @staticmethod
    def _chw(img: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.uint8)

    def blank(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.zeros(self.wide_shape, dtype=np.uint8),
            np.zeros(self.fovea_shape, dtype=np.uint8),
        )
