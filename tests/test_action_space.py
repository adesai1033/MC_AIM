import numpy as np
import pytest

from mcaim.action.space import (
    IDX_DX,
    IDX_DY,
    IDX_USE,
    N_FACTORS,
    ActionSpec,
    AgentAction,
    build_mouse_bins,
)
from mcaim.config import ActionConfig


def test_mouse_bins_are_symmetric_and_monotonic():
    bins = build_mouse_bins((0.0, 0.5, 1.0, 2.0))
    assert list(bins) == [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    assert np.all(np.diff(bins) > 0), "bins must be strictly increasing"
    assert np.allclose(bins, -bins[::-1]), "bins must be symmetric about zero"


def test_mouse_bins_are_denser_near_zero():
    """The non-linear spacing is the point: fine aim near zero, fast turns far out."""
    bins = build_mouse_bins((0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0))
    gaps = np.diff(bins[len(bins) // 2 :])
    assert np.all(np.diff(gaps) >= 0), "gaps must never shrink away from zero"
    assert gaps[-1] > 4 * gaps[0], "the far bins must be much coarser than the near ones"


def test_mouse_bins_reject_bad_input():
    with pytest.raises(ValueError):
        build_mouse_bins((0.5, 1.0))  # no zero
    with pytest.raises(ValueError):
        build_mouse_bins((0.0, -1.0))  # signed


def test_encode_decode_round_trip():
    spec = ActionSpec(ActionConfig())
    original = AgentAction(
        forward=True, left=False, back=False, right=True,
        jump=True, sprint=False, dx=4.0, dy=-8.0, attack=False, use=True,
    )
    assert spec.decode(spec.encode(original)) == original


def test_decode_validates_shape_and_range():
    spec = ActionSpec(ActionConfig())
    with pytest.raises(ValueError):
        spec.decode(np.zeros(N_FACTORS - 1, dtype=np.int64))
    bad = spec.noop()
    bad[IDX_DX] = spec.n_mouse_bins  # out of range
    with pytest.raises(ValueError):
        spec.decode(bad)


def test_noop_is_zero_camera_motion():
    spec = ActionSpec(ActionConfig())
    decoded = spec.decode(spec.noop())
    assert decoded.dx == 0.0 and decoded.dy == 0.0
    assert not decoded.use


def test_nearest_bin_snaps_to_closest():
    spec = ActionSpec(ActionConfig(mouse_magnitudes=(0.0, 1.0, 4.0)))
    assert spec.mouse_bins[spec.nearest_bin(0.4)] == 0.0
    assert spec.mouse_bins[spec.nearest_bin(0.6)] == 1.0
    assert spec.mouse_bins[spec.nearest_bin(-100.0)] == -4.0  # clamps to extreme


def test_use_is_an_independent_held_binary():
    """Charging must be expressible as `use` held across consecutive steps."""
    spec = ActionSpec(ActionConfig())
    held = spec.noop()
    held[IDX_USE] = 1
    for _ in range(30):
        assert spec.decode(held).use is True


def test_sample_is_always_in_range():
    spec = ActionSpec(ActionConfig())
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = spec.sample(rng)
        spec.decode(a)  # must not raise
        assert a.shape == (N_FACTORS,)


def test_disallowed_subactions_are_masked():
    spec = ActionSpec(ActionConfig(allow_jump=False, allow_sprint=False))
    a = spec.noop()
    a[4] = 1  # jump
    a[5] = 1  # sprint
    decoded = spec.decode(a)
    assert not decoded.jump and not decoded.sprint
