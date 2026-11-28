"""Tests of the PipelineTasks and of the exposure adapter they share."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

import lsst.afw.image as afwImage
import lsst.utils.tests
from lsst.daf.butler.tests import addDataIdValue, addDatasetType, makeTestCollection, makeTestRepo
from lsst.geom import Point2D
from lsst.pex.config import FieldValidationError
from lsst.pipe.base import NoWorkFound, Pipeline, testUtils

from pkbmod.stack_inputs import pack_inputs
from pkbmod.tasks import (
    PkbmodMotionStampsConfig,
    PkbmodMotionStampsTask,
    PkbmodStackConfig,
    PkbmodStackTask,
    load_stack_inputs,
    mid_exposure_mjd,
)
from synthetic import DMJDS, FIRST_VISIT, FWHM, MJD0, PLANT_RATES, PLANT_XY, make_stack_inputs
from synthetic_exposures import (
    DETECTORS,
    PATCH_DATA_ID,
    PATCH_ORIGIN,
    WARP_FWHM,
    make_detector_exposure,
    make_handles,
    make_injection_catalogs,
    make_patch_wcs,
    make_warp,
    make_warps,
)

PIPELINE = Path(__file__).parents[1] / "pipelines" / "PkbmodSearchAndStamps.yaml"

# Known warnings raised inside the search code itself; they are left for the
# planned review of the algorithm modules.
pytestmark = [
    pytest.mark.filterwarnings("ignore:__array_wrap__ must accept context:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:__array__ implementation doesn't accept a copy:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel lengths:UserWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning"),
]


def make_stack_config(**kwargs) -> PkbmodStackConfig:
    """Return the pipeline configuration, adapted to the synthetic images.

    The synthetic warps only carry the default afw mask planes, and are too
    few for the negative well of the detection kernel.
    """
    config = PkbmodStackConfig()
    config.badflags = ["BAD", "INTRP", "NO_DATA", "SAT"]
    config.use_negative_well = False
    config.low_mem_tile_w = 64
    config.update(**kwargs)
    return config


def make_unusable_warp(mjd_mid: float):
    """Return a warp whose pixels are all flagged ``NO_DATA``."""
    shape = (96, 96)
    no_data = afwImage.Mask.getPlaneBitMask("NO_DATA")
    return make_warp(np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, no_data), mjd_mid)


@pytest.fixture(scope="module")
def warps():
    """Synthetic warps keyed by visit."""
    return make_warps()


@pytest.fixture(scope="module")
def visits(warps):
    return sorted(warps)


@pytest.fixture(scope="module")
def psf_exposures(visits):
    """Detector images keyed by ``(visit, detector)``."""
    return {(visit, detector): make_detector_exposure(detector) for visit in visits for detector in DETECTORS}


@pytest.fixture(scope="module")
def injection_catalogs(visits):
    """Injection catalogs keyed by ``(visit, detector)``."""
    return make_injection_catalogs(visits)


@pytest.fixture(scope="module")
def stack_result(warps, psf_exposures, injection_catalogs):
    """Result of the search task on the synthetic datasets."""
    task = PkbmodStackTask(config=make_stack_config())
    return task.run(
        make_handles(warps, "ExposureF"),
        make_handles(psf_exposures, "ExposureF"),
        make_handles(injection_catalogs),
        data_id=PATCH_DATA_ID,
    )


# Configuration and connections


def test_stack_config_defaults_validate():
    config = PkbmodStackConfig()
    config.validate()
    params = config.make_stack_params()
    assert params["badflags"] == list(config.badflags)
    for name in ("min_snr", "trim_snr", "n_keep", "min_samp", "rate_fwhm_grid_step", "variance_trim"):
        assert params[name] == getattr(config, name)


@pytest.mark.parametrize("config_class", [PkbmodStackConfig, PkbmodMotionStampsConfig])
def test_float_precision_is_checked(config_class):
    config = config_class()
    config.float_precision = 16
    with pytest.raises(FieldValidationError):
        config.float_precision = 64


def test_tile_width_is_checked():
    config = PkbmodStackConfig()
    with pytest.raises(FieldValidationError):
        config.low_mem_tile_w = 0


def test_stack_connections():
    config = PkbmodStackConfig()
    connections = config.connections.ConnectionsClass(config=config)
    assert connections.inputs == {"warps", "psf_exposures", "injection_catalogs"}
    assert connections.outputs == {
        "detections",
        "plant_matches",
        "detection_matches",
        "search_stamps",
        "search_var_stamps",
        "stack_params",
    }
    # Every input is read through a handle, so nothing needs the Butler.
    for name in connections.inputs:
        assert getattr(connections, name).deferLoad


def test_stack_connections_are_pruned():
    config = PkbmodStackConfig()
    config.with_plants = False
    assert config.connections.ConnectionsClass(config=config).inputs == {"warps", "psf_exposures"}
    config.psf_from_warp = True
    assert config.connections.ConnectionsClass(config=config).inputs == {"warps"}


def test_motion_stamps_connections_are_pruned():
    config = PkbmodMotionStampsConfig()
    connections = config.connections.ConnectionsClass(config=config)
    assert connections.inputs == {"warps", "detections", "stack_params"}
    assert connections.outputs == {"motion_mean_21", "motion_median_21", "motion_mean_43", "motion_median_43"}
    config.write_wide = False
    connections = config.connections.ConnectionsClass(config=config)
    assert connections.outputs == {"motion_mean_21", "motion_median_21"}


def test_pipeline_builds_a_graph():
    graph = Pipeline.from_uri(str(PIPELINE)).to_graph()
    assert set(graph.tasks) == {"pkbmodStack", "pkbmodMotionStamps"}
    for name in ("pkbmodDetections", "pkbmodStackParams"):
        assert graph.producer_of(name).label == "pkbmodStack"
        assert [task.label for task in graph.consumers_of(name)] == ["pkbmodMotionStamps"]
    assert {task.label for task in graph.consumers_of("injected_diff_directWarp")} == set(graph.tasks)
    for name in ("injected_calexp", "sso_injection_catalog"):
        assert [task.label for task in graph.consumers_of(name)] == ["pkbmodStack"]


# Exposure adapter


def test_load_stack_inputs(warps, visits, psf_exposures, injection_catalogs):
    truth = make_stack_inputs()
    stack_inputs = load_stack_inputs(
        make_handles(warps, "ExposureF"),
        psf_exposures=make_handles(psf_exposures, "ExposureF"),
        injection_catalogs=make_handles(injection_catalogs),
        dataset_type="some_warp",
    )

    # The handles are given latest first; the images come back by visit.
    assert stack_inputs["im_nums"] == visits
    np.testing.assert_array_equal(np.array(stack_inputs["datas"]), truth["datas"])
    np.testing.assert_array_equal(np.array(stack_inputs["variances"]), truth["variances"])
    assert all(mask.dtype == np.uint32 for mask in stack_inputs["masks"])
    assert all(np.all(mask == afwImage.Mask.getPlaneBitMask("DETECTED")) for mask in stack_inputs["masks"])
    np.testing.assert_allclose(stack_inputs["dmjds"], DMJDS, atol=1e-8)
    np.testing.assert_allclose(stack_inputs["mjds"], MJD0 + DMJDS, atol=1e-8)
    assert stack_inputs["bitmask"]["SAT"] == 1
    assert stack_inputs["bitmask"]["NO_DATA"] == 8

    frame = stack_inputs["detection_frame"]
    assert frame["parent_origin_xy"] == PATCH_ORIGIN
    assert frame["reference_data_id"] == {"instrument": "HSC", "visit": FIRST_VISIT}
    assert frame["dataset_type"] == "some_warp"
    assert frame["wcs_astropy"] is not None


def test_mid_exposure_mjd_uses_visit_info_date(warps, visits):
    """VisitInfo.getDate() is already mid-exposure; do not add half again."""
    exposure = warps[visits[0]]
    assert mid_exposure_mjd(exposure) == pytest.approx(MJD0)


def test_packed_exposure_times_keep_one_second(warps, visits):
    one_second = 1.0 / 86400.0
    replaced = dict(warps)
    replaced[visits[1]] = make_warp(
        warps[visits[1]].image.array,
        warps[visits[1]].variance.array,
        warps[visits[1]].mask.array,
        MJD0 + one_second,
    )
    stack_inputs = load_stack_inputs(make_handles(replaced, "ExposureF"), with_psfs=False)
    packed = pack_inputs(stack_inputs, np.float32)

    assert packed["mjds"].dtype == np.float64
    assert packed["mjds"][1] - packed["mjds"][0] == pytest.approx(one_second)
    assert packed["dmjds"][1] == pytest.approx(one_second)


def test_psf_comes_from_the_covering_detector(warps, psf_exposures):
    stack_inputs = load_stack_inputs(
        make_handles(warps, "ExposureF"), psf_exposures=make_handles(psf_exposures, "ExposureF")
    )
    assert stack_inputs["fwhms"] == pytest.approx([FWHM] * len(warps))
    for kernel in stack_inputs["psfs"]:
        assert kernel.shape == (15, 15)
        assert kernel.sum() == pytest.approx(1.0)
        assert np.unravel_index(np.argmax(kernel), kernel.shape) == (7, 7)


def test_psf_falls_back_to_the_warp(warps, psf_exposures):
    handles = make_handles(warps, "ExposureF")
    assert load_stack_inputs(handles)["fwhms"] == pytest.approx([WARP_FWHM] * len(warps))

    # Neither a detector beside the patch nor one of another visit is used.
    beside = {key: exposure for key, exposure in psf_exposures.items() if key[1] == DETECTORS[0]}
    other_visit = {(key[0] + 1000, key[1]): exposure for key, exposure in psf_exposures.items()}
    for unsuitable in (beside, other_visit):
        stack_inputs = load_stack_inputs(handles, psf_exposures=make_handles(unsuitable, "ExposureF"))
        assert stack_inputs["fwhms"] == pytest.approx([WARP_FWHM] * len(warps))


def test_missing_psf_is_an_error():
    warps = make_warps(psf_fwhm=None)
    with pytest.raises(ValueError, match="No PSF model for visit"):
        load_stack_inputs(make_handles(warps, "ExposureF"))
    # Without PSFs the same images load, with no PSF entries.
    stack_inputs = load_stack_inputs(make_handles(warps, "ExposureF"), with_psfs=False)
    assert "psfs" not in stack_inputs and "fwhms" not in stack_inputs
    assert len(stack_inputs["datas"]) == len(warps)


def test_plants_from_injection_catalogs(warps, injection_catalogs):
    stack_inputs = load_stack_inputs(
        make_handles(warps, "ExposureF"), injection_catalogs=make_handles(injection_catalogs)
    )
    plants = stack_inputs["plants"]
    # One row per source on the patch: the repeat of source 2 and the
    # source beside the patch in the other detector's catalog are dropped.
    assert sorted(plants["plant_id"]) == [1, 2, 3]
    order = np.argsort(plants["plant_id"])
    np.testing.assert_allclose(plants["x0"][order], PLANT_XY[:, 0], atol=1e-6)
    np.testing.assert_allclose(plants["y0"][order], PLANT_XY[:, 1], atol=1e-6)
    np.testing.assert_allclose(plants["rate_x"][order], PLANT_RATES[:, 0], rtol=1e-6)
    np.testing.assert_allclose(plants["rate_y"][order], PLANT_RATES[:, 1], rtol=1e-6)


def test_no_catalogs_gives_empty_plants(warps):
    plants = load_stack_inputs(make_handles(warps, "ExposureF"))["plants"]
    assert len(plants) == 0
    assert {"plant_id", "x0", "y0", "rate_x", "rate_y", "mag"} <= set(plants.colnames)


def test_missing_reference_catalog_is_an_error(warps, injection_catalogs):
    later = {key: catalog for key, catalog in injection_catalogs.items() if key[0] != FIRST_VISIT}
    with pytest.raises(ValueError, match=f"No injection catalog for reference visit {FIRST_VISIT}"):
        load_stack_inputs(make_handles(warps, "ExposureF"), injection_catalogs=make_handles(later))


@pytest.mark.parametrize("with_psfs", [True, False])
def test_image_without_usable_pixels_is_skipped(warps, visits, injection_catalogs, with_psfs):
    replaced = dict(warps)
    replaced[visits[0]] = make_unusable_warp(MJD0 + DMJDS[0])
    replaced[visits[4]] = make_unusable_warp(MJD0 + DMJDS[4])

    stack_inputs = load_stack_inputs(
        make_handles(replaced, "ExposureF"),
        injection_catalogs=make_handles(injection_catalogs),
        with_psfs=with_psfs,
    )

    kept = [visit for idx, visit in enumerate(visits) if idx not in (0, 4)]
    assert stack_inputs["im_nums"] == kept
    # The second visit is now the reference for times and for the plants.
    np.testing.assert_allclose(stack_inputs["dmjds"], np.delete(DMJDS, [0, 4]) - DMJDS[1], atol=1e-8)
    assert stack_inputs["detection_frame"]["reference_data_id"]["visit"] == visits[1]
    plants = stack_inputs["plants"]
    order = np.argsort(plants["plant_id"])
    np.testing.assert_allclose(plants["x0"][order], (PLANT_XY + PLANT_RATES * DMJDS[1])[:, 0], atol=1e-6)


# Search task


def test_stack_run_outputs(stack_result, warps):
    detections = stack_result.detections
    assert isinstance(detections, Table)
    assert len(detections) >= 2
    for stamps in (stack_result.search_stamps, stack_result.search_var_stamps):
        assert stamps.dtype == np.float32
        assert stamps.shape == (len(detections), 15, 15)
    assert isinstance(stack_result.detection_matches, Table)

    params = stack_result.stack_params
    assert json.loads(json.dumps(params)) == params
    for key, value in PATCH_DATA_ID.items():
        assert params[key] == value
    assert params["n_warps"] == params["n_images"] == len(warps)
    assert params["n_detections"] == len(detections)
    assert params["badflags"] == ["BAD", "INTRP", "NO_DATA", "SAT"]


def test_stack_run_recovers_plants(stack_result):
    plants = stack_result.plant_matches
    assert sorted(plants["plant_id"]) == [1, 2, 3]
    assert np.sum(plants["num_match"] > 0) >= 2


def test_stack_run_sky_positions(stack_result):
    wcs = make_patch_wcs()
    for row in stack_result.detections:
        sky = wcs.pixelToSky(Point2D(row["x"] + PATCH_ORIGIN[0], row["y"] + PATCH_ORIGIN[1]))
        assert row["ra_deg"] == pytest.approx(sky.getRa().asDegrees(), abs=1e-9)
        assert row["dec_deg"] == pytest.approx(sky.getDec().asDegrees(), abs=1e-9)


def test_stack_run_without_usable_images(visits, injection_catalogs):
    unusable = {visit: make_unusable_warp(MJD0 + dmjd) for visit, dmjd in zip(visits, DMJDS)}
    task = PkbmodStackTask(config=make_stack_config())
    with pytest.raises(NoWorkFound, match="usable pixels"):
        task.run(make_handles(unusable, "ExposureF"), None, make_handles(injection_catalogs))


def test_stack_run_needs_catalogs_for_plants(warps):
    task = PkbmodStackTask(config=make_stack_config())
    with pytest.raises(ValueError, match="with_plants"):
        task.run(make_handles(warps, "ExposureF"))


@pytest.mark.xfail(strict=True, reason="search.run takes its grid of rates from the injected sources")
def test_stack_run_without_plants(warps):
    task = PkbmodStackTask(config=make_stack_config(with_plants=False, psf_from_warp=True))
    task.run(make_handles(warps, "ExposureF"))


# Motion stamps task


def test_motion_stamps_run(stack_result, warps):
    task = PkbmodMotionStampsTask()
    result = task.run(make_handles(warps, "ExposureF"), stack_result.detections, stack_result.stack_params)

    n_detections = len(stack_result.detections)
    assert set(result.getDict()) == {
        "motion_mean_21",
        "motion_median_21",
        "motion_mean_43",
        "motion_median_43",
    }
    for size in (21, 43):
        for statistic in ("mean", "median"):
            cube = getattr(result, f"motion_{statistic}_{size}")
            assert cube.dtype == np.float32
            assert cube.shape == (n_detections, size, size)
    # Each candidate is a point source at the centre of its cutout.
    for stamp in result.motion_mean_21:
        row, column = np.unravel_index(np.nanargmax(stamp), stamp.shape)
        assert abs(row - 10) <= 4 and abs(column - 10) <= 4


def test_motion_stamps_narrow_only(stack_result, warps):
    config = PkbmodMotionStampsConfig()
    config.write_wide = False
    config.badflags = ["BAD", "SAT"]
    task = PkbmodMotionStampsTask(config=config)
    # With no search parameters the task's own settings apply.
    result = task.run(make_handles(warps, "ExposureF"), stack_result.detections, {})
    assert set(result.getDict()) == {"motion_mean_21", "motion_median_21"}
    assert result.motion_mean_21.shape == (len(stack_result.detections), 21, 21)


def test_motion_stamps_without_usable_images(stack_result, visits):
    unusable = {visit: make_unusable_warp(MJD0 + dmjd) for visit, dmjd in zip(visits, DMJDS)}
    with pytest.raises(NoWorkFound, match="usable pixels"):
        PkbmodMotionStampsTask().run(
            make_handles(unusable, "ExposureF"), stack_result.detections, stack_result.stack_params
        )


# Butler wiring


def test_run_quantum(tmp_path, warps, visits, psf_exposures, injection_catalogs):
    """Run both tasks through ``runQuantum`` on a small on-disk repository.

    This checks what ``run`` cannot: that every input reaches the task
    through its connections and every output can be stored.
    """
    repo = makeTestRepo(str(tmp_path))
    for dimension, value in PATCH_DATA_ID.items():
        addDataIdValue(repo, dimension, value)
    addDataIdValue(repo, "physical_filter", "HSC-R")
    for detector in DETECTORS:
        addDataIdValue(repo, "detector", detector)
    for visit in visits:
        addDataIdValue(repo, "visit", visit)

    stack_task = PkbmodStackTask(config=make_stack_config())
    stamps_task = PkbmodMotionStampsTask()
    for task in (stack_task, stamps_task):
        connections = task.config.connections.ConnectionsClass(config=task.config)
        for name in connections.inputs | connections.outputs:
            connection = getattr(connections, name)
            addDatasetType(repo, connection.name, set(connection.dimensions), connection.storageClass)

    butler = makeTestCollection(repo)
    patch_keys = ("instrument", "skymap", "tract", "patch")
    warp_ids = [{**{key: PATCH_DATA_ID[key] for key in patch_keys}, "visit": visit} for visit in visits]
    detector_ids = [
        {"instrument": "HSC", "visit": visit, "detector": detector} for visit, detector in psf_exposures
    ]
    for data_id in warp_ids:
        butler.put(warps[data_id["visit"]], "injected_diff_directWarp", data_id)
    for data_id in detector_ids:
        key = (data_id["visit"], data_id["detector"])
        butler.put(psf_exposures[key], "injected_calexp", data_id)
        butler.put(injection_catalogs[key], "sso_injection_catalog", data_id)

    stack_outputs = (
        "detections",
        "plant_matches",
        "detection_matches",
        "search_stamps",
        "search_var_stamps",
        "stack_params",
    )
    quantum = testUtils.makeQuantum(
        stack_task,
        butler,
        PATCH_DATA_ID,
        {
            "warps": warp_ids,
            "psf_exposures": detector_ids,
            "injection_catalogs": detector_ids,
            **dict.fromkeys(stack_outputs, PATCH_DATA_ID),
        },
    )
    testUtils.runTestQuantum(stack_task, butler, quantum, mockRun=False)

    detections = butler.get("pkbmodDetections", PATCH_DATA_ID)
    assert len(detections) >= 2
    assert np.sum(butler.get("pkbmodPlantMatches", PATCH_DATA_ID)["num_match"] > 0) >= 2
    assert butler.get("pkbmodSearchStamps", PATCH_DATA_ID).shape == (len(detections), 15, 15)
    assert butler.get("pkbmodSearchVarStamps", PATCH_DATA_ID).shape == (len(detections), 15, 15)
    assert isinstance(butler.get("pkbmodDetectionMatches", PATCH_DATA_ID), Table)
    params = butler.get("pkbmodStackParams", PATCH_DATA_ID)
    for key, value in PATCH_DATA_ID.items():
        assert params[key] == value

    stamps_outputs = ("motion_mean_21", "motion_median_21", "motion_mean_43", "motion_median_43")
    quantum = testUtils.makeQuantum(
        stamps_task,
        butler,
        PATCH_DATA_ID,
        {
            "warps": warp_ids,
            "detections": PATCH_DATA_ID,
            "stack_params": PATCH_DATA_ID,
            **dict.fromkeys(stamps_outputs, PATCH_DATA_ID),
        },
    )
    testUtils.runTestQuantum(stamps_task, butler, quantum, mockRun=False)

    for size in (21, 43):
        for statistic in ("Mean", "Median"):
            cube = butler.get(f"pkbmodMotionStamp{statistic}{size}", PATCH_DATA_ID)
            assert cube.shape == (len(detections), size, size)


class MemoryTestCase(lsst.utils.tests.MemoryTestCase):
    """Check for resources leaked by the tests above."""


def setup_module(module):
    lsst.utils.tests.init()
