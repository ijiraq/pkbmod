"""Tests of the pixel flagging and packing shared by the data models."""

from __future__ import annotations

import numpy as np
import pytest

from pkbmod.stack_inputs import PER_IMAGE_KEYS, mask_variance, pack_inputs

SAT_BIT = 1
SAT = np.uint32(1 << SAT_BIT)


def make_small_inputs(n_im: int = 4, shape: tuple[int, int] = (6, 8)) -> dict:
    """Return unpacked inputs with flat images of unit variance."""
    return {
        "datas": [np.full(shape, 10.0, dtype=np.float32) for _ in range(n_im)],
        "masks": [np.zeros(shape, dtype=np.uint32) for _ in range(n_im)],
        "variances": [np.ones(shape, dtype=np.float32) for _ in range(n_im)],
        "dmjds": [0.01 * idx for idx in range(n_im)],
        "mjds": [60000.0 + 0.01 * idx for idx in range(n_im)],
        "psfs": [np.full((3, 3), 1.0 / 9.0, dtype=np.float32) for _ in range(n_im)],
        "fwhms": [4.0] * n_im,
        "im_nums": list(range(100, 100 + n_im)),
        "plants": None,
        "bitmask": {"BAD": 0, "SAT": SAT_BIT},
        "detection_frame": None,
    }


@pytest.mark.parametrize(
    "bad_data, bad_variance",
    [(np.nan, 1.0), (np.inf, 1.0), (-np.inf, 1.0), (8001.0, 1.0), (-10001.0, 1.0), (10.0, np.inf)],
)
def test_mask_variance_flags_unusable_pixels(bad_data, bad_variance):
    stack_inputs = make_small_inputs()
    stack_inputs["datas"][1][2, 3] = bad_data
    stack_inputs["variances"][1][2, 3] = bad_variance

    mask_variance(stack_inputs, variance_trim=1.3)

    assert stack_inputs["masks"][1][2, 3] == SAT
    assert stack_inputs["datas"][1][2, 3] == 0.0
    assert np.isnan(stack_inputs["variances"][1][2, 3])
    # Nothing else is touched.
    assert stack_inputs["masks"][1].sum() == SAT
    assert all(mask.sum() == 0 for idx, mask in enumerate(stack_inputs["masks"]) if idx != 1)
    assert len(stack_inputs["datas"]) == 4


def test_mask_variance_keeps_pixels_at_the_limits():
    stack_inputs = make_small_inputs()
    stack_inputs["datas"][0][0, 0] = 8000.0
    stack_inputs["datas"][0][0, 1] = -10000.0

    mask_variance(stack_inputs, variance_trim=1.3)

    assert stack_inputs["masks"][0].sum() == 0
    assert stack_inputs["datas"][0][0, 0] == 8000.0


def test_mask_variance_flags_high_variance():
    stack_inputs = make_small_inputs()
    stack_inputs["variances"][2][1, 1] = 1.31
    stack_inputs["variances"][2][1, 2] = 1.29

    mask_variance(stack_inputs, variance_trim=1.3)

    assert stack_inputs["masks"][2][1, 1] == SAT
    assert stack_inputs["masks"][2][1, 2] == 0
    # High-variance pixels are flagged but their values are kept.
    assert stack_inputs["datas"][2][1, 1] == 10.0
    assert stack_inputs["variances"][2][1, 1] == np.float32(1.31)


def test_mask_variance_preserves_existing_mask_bits():
    stack_inputs = make_small_inputs()
    stack_inputs["masks"][0][:] = 1
    stack_inputs["datas"][0][4, 4] = np.nan

    mask_variance(stack_inputs, variance_trim=1.3)

    assert stack_inputs["masks"][0][4, 4] == (SAT | 1)
    assert stack_inputs["masks"][0][0, 0] == 1


def test_mask_variance_drops_images_without_variance():
    stack_inputs = make_small_inputs(n_im=5)
    # Two neighbouring images and the last one have no usable pixel.
    for idx in (1, 2, 4):
        stack_inputs["datas"][idx][:] = np.nan

    mask_variance(stack_inputs, variance_trim=1.3)

    assert stack_inputs["im_nums"] == [100, 103]
    for key in PER_IMAGE_KEYS:
        assert len(stack_inputs[key]) == 2
    assert stack_inputs["dmjds"] == [0.0, 0.03]


def test_mask_variance_can_drop_every_image():
    stack_inputs = make_small_inputs(n_im=2)
    for variance in stack_inputs["variances"]:
        variance[:] = np.inf

    mask_variance(stack_inputs, variance_trim=1.3)

    for key in PER_IMAGE_KEYS:
        assert stack_inputs[key] == []


def test_mask_variance_without_mask_plane():
    stack_inputs = make_small_inputs()
    stack_inputs["bitmask"] = {"BAD": 0}
    stack_inputs["datas"][0][0, 0] = np.nan
    stack_inputs["variances"][0][1, 1] = 5.0

    mask_variance(stack_inputs, variance_trim=1.3)

    # Pixels are still cleaned, but there is no plane to record them in.
    assert stack_inputs["datas"][0][0, 0] == 0.0
    assert np.isnan(stack_inputs["variances"][0][0, 0])
    assert all(mask.sum() == 0 for mask in stack_inputs["masks"])


def test_mask_variance_uses_named_plane_and_limits():
    stack_inputs = make_small_inputs()
    stack_inputs["datas"][0][0, 0] = 50.0

    mask_variance(stack_inputs, 1.3, mask_plane="BAD", max_pix_value=20.0)

    assert stack_inputs["masks"][0][0, 0] == 1
    assert stack_inputs["datas"][0][0, 0] == 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_pack_inputs_types_and_shapes(dtype):
    stack_inputs = make_small_inputs(n_im=3)

    packed = pack_inputs(stack_inputs, data_dtype=dtype)

    assert packed is stack_inputs
    assert packed["datas"].shape == (3, 6, 8)
    assert packed["psfs"].shape == (3, 3, 3)
    for key in ("datas", "variances", "psfs", "fwhms"):
        assert packed[key].dtype == dtype
    # Absolute and relative times keep float64 so one second remains distinct.
    for key in ("dmjds", "mjds"):
        assert packed[key].dtype == np.float64
    assert packed["masks"].dtype == np.uint32
    assert packed["im_nums"].dtype == np.int32
    assert list(packed["im_nums"]) == [100, 101, 102]
    assert packed["bitmask"] == {"BAD": 0, "SAT": SAT_BIT}


def test_pack_inputs_keeps_one_second_of_mjd():
    """Absolute MJDs near 60000 need float64; float32 rounds by minutes."""
    mjd = 60523.25342861111
    one_second = 1.0 / 86400.0
    stack_inputs = make_small_inputs(n_im=2)
    stack_inputs["mjds"] = [mjd, mjd + one_second]
    stack_inputs["dmjds"] = [0.0, one_second]

    packed = pack_inputs(stack_inputs, data_dtype=np.float32)

    assert packed["mjds"][1] - packed["mjds"][0] == pytest.approx(one_second)
    assert float(np.float32(mjd + one_second)) - float(np.float32(mjd)) != pytest.approx(one_second)
    assert packed["dmjds"][1] == pytest.approx(one_second)
