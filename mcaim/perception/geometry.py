"""Screen-space bbox -> aim geometry.

Converts a detection into yaw error, pitch error and range -- the quantities
the policy actually needs for ballistic aiming. Everything here derives from
pixels alone, so it is observation-safe.

Range from apparent height inverts the pinhole projection: a player is 1.8
blocks tall, so angular height theta = 2*atan(0.9/d) and therefore
d = 0.9/tan(theta/2). This is the noisiest term (it degrades as 1/d and breaks
when the target is partially occluded or crouched) which is why range also
carries a visibility flag rather than being silently zero when absent.
"""

from __future__ import annotations

import math

import numpy as np

from ..types import Detection, TargetGeometry

PLAYER_HEIGHT = 1.8


class AimGeometry:
    """Pixel <-> angle conversion for a given screen size and FOV."""

    def __init__(self, width: int, height: int, fov_v_deg: float):
        self.width, self.height = width, height
        self.fov_v = fov_v_deg
        self.fov_h = math.degrees(
            2 * math.atan(math.tan(math.radians(fov_v_deg / 2)) * width / height)
        )
        self._prev: tuple[float, float] | None = None
        self._prev_t: float | None = None

    def deg_per_px_x(self) -> float:
        return self.fov_h / self.width

    def deg_per_px_y(self) -> float:
        return self.fov_v / self.height

    def range_from_height(self, px_height: float) -> float:
        if px_height <= 0.5:
            return 0.0
        ang = math.radians(px_height * self.deg_per_px_y())
        return (PLAYER_HEIGHT / 2.0) / max(math.tan(ang / 2.0), 1e-6)

    def from_detection(
        self,
        det: Detection | None,
        dt: float = 0.0,
        camera_dyaw: float = 0.0,
        camera_dpitch: float = 0.0,
    ) -> TargetGeometry:
        """Aim geometry, with camera-compensated target angular rates.

        The rates are what make target leading possible -- a single frame
        cannot distinguish a stationary opponent from a strafing one, and lead
        angle depends entirely on lateral velocity.

        Raw frame differencing will not do. Screen-space error is
        ``yaw_err = bearing - camera_yaw``, so differencing it measures target
        motion *and* the agent's own turning, and the latter dominates: a 4.8
        deg/tick slew at 20Hz reads as ~96 deg/s of apparent target velocity,
        swamping a real strafe of ~25 deg/s and inverting the lead term every
        time the camera changes direction.

        Since ``d(bearing) = d(yaw_err) + d(camera_yaw)``, adding back the
        camera delta recovers true target motion. That delta comes from the
        agent's own commanded mouse movement -- proprioception, which the
        observation contract permits -- so this stays pixels + own inputs.
        """
        if det is None:
            self._prev, self._prev_t = None, None
            return TargetGeometry.absent()

        cx, cy = det.center
        yaw_err = (cx - self.width / 2.0) * self.deg_per_px_x()
        pitch_err = (cy - self.height / 2.0) * self.deg_per_px_y()
        rng = self.range_from_height(det.height)

        yaw_rate = pitch_rate = 0.0
        if self._prev is not None and dt > 1e-6:
            yaw_rate = (yaw_err - self._prev[0] + camera_dyaw) / dt
            pitch_rate = (pitch_err - self._prev[1] + camera_dpitch) / dt
        self._prev = (yaw_err, pitch_err)

        return TargetGeometry(
            yaw_err=float(yaw_err),
            pitch_err=float(pitch_err),
            range_blocks=float(rng),
            yaw_rate=float(yaw_rate),
            pitch_rate=float(pitch_rate),
            visible=True,
        )

    def reset(self) -> None:
        self._prev, self._prev_t = None, None


def normalise_geometry(g: TargetGeometry, max_range: float = 60.0) -> np.ndarray:
    """Scale into roughly [-1, 1] for network input."""
    return np.array(
        [
            g.yaw_err / 45.0,
            g.pitch_err / 45.0,
            min(g.range_blocks, max_range) / max_range,
            np.clip(g.yaw_rate / 90.0, -1.0, 1.0),
            np.clip(g.pitch_rate / 90.0, -1.0, 1.0),
            float(g.visible),
        ],
        dtype=np.float32,
    )
