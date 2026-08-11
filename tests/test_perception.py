"""Preprocessing and aim-geometry tests."""

import numpy as np

from mcaim.config import CaptureConfig, FrameConfig
from mcaim.capture.synthetic import SyntheticWorld, drop_degrees, flight_time
from mcaim.perception.geometry import AimGeometry
from mcaim.perception.stub import ColorBlobDetector
from mcaim.preprocess.frame import FramePreprocessor, centre_crop, resize_area
from mcaim.preprocess.hud import HudReader
from mcaim.types import Detection


# --- frame ----------------------------------------------------------------
def test_resize_area_averages_blocks():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[:2, :2] = 100
    out = resize_area(img, 2, 2)
    assert out.shape == (2, 2, 3)
    assert out[0, 0, 0] == 100 and out[1, 1, 0] == 0


def test_resize_area_handles_non_integer_factors():
    img = np.zeros((7, 5, 3), dtype=np.uint8)
    assert resize_area(img, 3, 3).shape == (3, 3, 3)


def test_centre_crop_is_centred():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[48:52, 48:52] = 255
    crop = centre_crop(img, 10)
    assert crop.shape == (10, 10, 3)
    assert crop[5, 5, 0] == 255


def test_preprocessor_output_shapes_and_dtype():
    pre = FramePreprocessor(FrameConfig())
    wide, fovea = pre(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert wide.shape == pre.wide_shape and wide.dtype == np.uint8
    assert fovea.shape == pre.fovea_shape


def test_fovea_preserves_detail_the_wide_view_destroys():
    """The reason the foveal crop exists at all.

    A small target at the crosshair survives the native-res crop but is wiped
    out by the wide downscale -- which is exactly what makes an 84x84-style
    observation unusable for long-range bow aiming.
    """
    # 720/80 and 1280/80 are both integers, so the wide path uses real area
    # averaging rather than falling back to nearest-neighbour (which could
    # happen to sample the bright pixel and mask the effect being tested).
    cfg = FrameConfig(wide_size=80, fovea_size=96, fovea_source_size=96)
    pre = FramePreprocessor(cfg)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[358:362, 638:642] = 255  # 4x4 target at screen centre

    wide, fovea = pre(img)
    assert fovea.max() == 255, "foveal crop must preserve the target"
    assert wide.max() < 128, "wide view is expected to wash it out"


# --- HUD ------------------------------------------------------------------
def test_hud_reader_counts_hearts():
    cfg = CaptureConfig(width=640, height=360)
    world = SyntheticWorld(cfg)
    reader = HudReader()

    world.health = 20.0
    assert reader.read(world.render()).health == 20.0

    world.health = 10.0
    assert reader.read(world.render()).health == 10.0


def test_hud_reader_survives_a_blank_frame():
    reader = HudReader()
    state = reader.read(np.zeros((360, 640, 3), dtype=np.uint8))
    assert state.health == 0.0


# --- detector -------------------------------------------------------------
def test_blob_detector_finds_the_target():
    cfg = CaptureConfig(width=640, height=360)
    world = SyntheticWorld(cfg)
    world.distance, world.bearing, world.cam_yaw, world.cam_pitch = 15.0, 0.0, 0.0, 0.0

    det = ColorBlobDetector().best(world.render())
    truth = world.target_screen_box()
    assert det is not None and truth is not None
    assert abs(det.center[0] - (truth[0] + truth[2]) / 2) < 3.0


def test_blob_detector_ignores_the_hud():
    """Hearts are red too -- a naive detector would lock onto them."""
    cfg = CaptureConfig(width=640, height=360)
    world = SyntheticWorld(cfg)
    world.cam_yaw = 170.0  # look away; only the HUD stays red
    assert ColorBlobDetector().best(world.render()) is None


# --- geometry -------------------------------------------------------------
def test_centred_detection_yields_zero_error():
    geo = AimGeometry(640, 360, 70.0)
    det = Detection(bbox=(310, 170, 330, 190), cls="opponent", conf=1.0)
    g = geo.from_detection(det)
    assert abs(g.yaw_err) < 0.5 and abs(g.pitch_err) < 0.5


def test_offset_detection_has_correct_sign():
    geo = AimGeometry(640, 360, 70.0)
    right = geo.from_detection(Detection((500, 170, 520, 190), "opponent", 1.0))
    assert right.yaw_err > 0, "target right of centre => positive yaw error"
    geo.reset()
    below = geo.from_detection(Detection((310, 300, 330, 320), "opponent", 1.0))
    assert below.pitch_err > 0, "target below centre => positive pitch error"


def test_range_decreases_with_apparent_size():
    geo = AimGeometry(640, 360, 70.0)
    near = geo.range_from_height(120.0)
    far = geo.range_from_height(20.0)
    assert near < far and far > 0


def test_camera_motion_is_removed_from_target_rate():
    """A stationary target must read as zero velocity while the camera turns.

    Without this compensation, own-turn dominates the frame-difference and the
    lead term inverts every time the camera changes direction -- which makes
    leading a moving target impossible.
    """
    geo = AimGeometry(640, 360, 70.0)
    deg_per_px_x = geo.deg_per_px_x()

    # Target fixed in the world; camera pans right, so it slides left on screen.
    geo.from_detection(Detection((320, 170, 340, 190), "opponent", 1.0), dt=0.05)
    shift_px = 20.0
    g = geo.from_detection(
        Detection((320 - shift_px, 170, 340 - shift_px, 190), "opponent", 1.0),
        dt=0.05,
        camera_dyaw=shift_px * deg_per_px_x,
    )
    assert abs(g.yaw_rate) < 1e-6


def test_uncompensated_motion_shows_up_as_target_velocity():
    """Sanity check that the compensation term is doing real work."""
    geo = AimGeometry(640, 360, 70.0)
    geo.from_detection(Detection((320, 170, 340, 190), "opponent", 1.0), dt=0.05)
    g = geo.from_detection(Detection((300, 170, 320, 190), "opponent", 1.0), dt=0.05)
    assert abs(g.yaw_rate) > 1.0


def test_absent_detection_reports_not_visible():
    geo = AimGeometry(640, 360, 70.0)
    g = geo.from_detection(None)
    assert not g.visible and g.range_blocks == 0.0


# --- ballistics -----------------------------------------------------------
def test_drop_increases_with_range():
    assert drop_degrees(30.0, 20) > drop_degrees(10.0, 20)


def test_weaker_charge_drops_more():
    """Why the low-charge penalty exists."""
    assert drop_degrees(20.0, 10) > drop_degrees(20.0, 20)


def test_flight_time_grows_with_distance():
    assert flight_time(40.0, 20) > flight_time(10.0, 20)
