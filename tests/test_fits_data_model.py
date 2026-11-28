"""Tests of reading search inputs from FITS files, without a Butler."""

from __future__ import annotations

import numpy as np
import pytest

from pkbmod.fits_data_model import ExtractedDataModel
from synthetic import (
    BITMASK,
    DMJDS,
    EXPOSURE_TIME,
    FIRST_VISIT,
    FWHM,
    MJD0,
    PLANT_RATES,
    PLANT_XY,
    make_stack_inputs,
    write_fits_tree,
)

HALF_EXPOSURE = EXPOSURE_TIME / 2.0 / 86400.0


@pytest.fixture(scope="module")
def truth():
    """Packed synthetic inputs, the content of the FITS files."""
    return make_stack_inputs()


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory, truth):
    """Directory tree of synthetic FITS files."""
    path = tmp_path_factory.mktemp("fits_tree")
    write_fits_tree(path, truth)
    return path


def make_model(base_dir, **kwargs) -> ExtractedDataModel:
    """Return a data model for the tree written by `write_fits_tree`."""
    # day_obs and chip are given as integers, as a caller might.
    return ExtractedDataModel(
        base_dir=base_dir,
        collections="DIFFS",
        day_obs=20240801,
        chip=7,
        dataset_type="diff_directWarp",
        **kwargs,
    )


def test_stack_inputs_match_files(base_dir, truth):
    model = make_model(base_dir)
    stack_inputs = model.stack_inputs
    model.close()

    assert stack_inputs["im_nums"] == list(truth["im_nums"])
    assert model.ref_visit == FIRST_VISIT
    for key in ("datas", "variances"):
        assert all(image.dtype == np.float32 for image in stack_inputs[key])
        np.testing.assert_array_equal(np.array(stack_inputs[key]), truth[key])
    assert all(mask.dtype == np.uint32 for mask in stack_inputs["masks"])
    np.testing.assert_array_equal(np.array(stack_inputs["masks"]), truth["masks"])
    for psf in stack_inputs["psfs"]:
        assert psf.sum() == pytest.approx(1.0, abs=1e-6)
    # Times run from the start of the first exposure to mid-exposure.
    np.testing.assert_allclose(stack_inputs["dmjds"], DMJDS + HALF_EXPOSURE, atol=1e-9)
    np.testing.assert_allclose(stack_inputs["mjds"], MJD0 + DMJDS, atol=1e-9)
    assert stack_inputs["fwhms"] == [FWHM] * len(DMJDS)


def test_bitmask_from_header(base_dir):
    model = make_model(base_dir)
    assert model.bitmask == BITMASK
    model.close()


def test_bitmask_from_file(base_dir, tmp_path):
    bitmask_filename = tmp_path / "bitmask.dat"
    bitmask_filename.write_text("# plane: bit\nBAD: 0\nSAT: 3\n")
    model = make_model(base_dir, bitmask_filename=str(bitmask_filename))
    assert model.bitmask == {"BAD": 0, "SAT": 3}


def test_plants_from_plant_list(base_dir):
    model = make_model(base_dir)
    plants = model.plants
    model.close()

    assert len(plants) == 3
    order = np.argsort(plants["plant_id"])
    assert list(plants["plant_id"][order]) == [1, 2, 3]
    np.testing.assert_allclose(plants["x0"][order], PLANT_XY[:, 0], atol=1e-3)
    np.testing.assert_allclose(plants["y0"][order], PLANT_XY[:, 1], atol=1e-3)
    np.testing.assert_allclose(plants["rate_x"][order], PLANT_RATES[:, 0], rtol=1e-4)
    np.testing.assert_allclose(plants["rate_y"][order], PLANT_RATES[:, 1], rtol=1e-4)


def test_detection_frame_gives_sky_positions(base_dir):
    model = make_model(base_dir)
    frame = model.stack_inputs["detection_frame"]
    plants = model.plants
    model.close()

    assert frame["source"] == "fits_warp"
    assert frame["reference_visit"] == FIRST_VISIT
    assert frame["parent_origin_xy"] == (0.0, 0.0)
    sky = frame["wcs_astropy"].pixel_to_world(plants["x0"], plants["y0"])
    np.testing.assert_allclose(sky.ra.deg, plants["ra"], atol=1e-7)
    np.testing.assert_allclose(sky.dec.deg, plants["dec"], atol=1e-7)


def test_mask_and_pack(tmp_path, truth):
    noisy = dict(truth)
    noisy["variances"] = truth["variances"].copy()
    noisy["variances"][3, 10:12, 20:22] = 5.0
    write_fits_tree(tmp_path, noisy)

    model = make_model(tmp_path)
    model.mask_variance(1.3)
    packed = model.pack_inputs()
    model.close()

    assert packed is model.stack_inputs
    assert packed["datas"].shape == truth["datas"].shape
    assert packed["masks"].dtype == np.uint32
    assert packed["im_nums"].dtype == np.int32
    # Only the four high-variance pixels are flagged, with the SAT plane.
    expected = np.zeros(truth["masks"].shape, dtype=np.uint32)
    expected[3, 10:12, 20:22] = 1 << BITMASK["SAT"]
    np.testing.assert_array_equal(packed["masks"], expected)


def test_missing_images(tmp_path):
    model = make_model(tmp_path)
    with pytest.raises(FileNotFoundError, match="No files match"):
        model.warps


def test_missing_plant_lists(tmp_path, truth):
    write_fits_tree(tmp_path, truth, with_plants=False)
    model = make_model(tmp_path)
    with pytest.raises(FileNotFoundError, match="No plant lists"):
        model.plants
    model.close()
