"""End-to-end characterization of the shift-and-stack search.

These tests pin what the search does today on small synthetic images so
that restructuring the package cannot change the results unnoticed.
"""

from __future__ import annotations

import numpy as np
import pytest

from pkbmod import search
from synthetic import BITMASK, make_stack_inputs, make_stack_params

# Known warnings raised inside the search code itself; they are left for the
# planned review of the algorithm modules.
pytestmark = [
    pytest.mark.filterwarnings("ignore:__array_wrap__ must accept context:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:__array__ implementation doesn't accept a copy:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel lengths:UserWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning"),
]

DETECTION_COLUMNS = [
    "snr",
    "flux",
    "x",
    "y",
    "x_v",
    "y_v",
    "flux_snr",
    "iv_flux_snr",
    "ra_deg",
    "dec_deg",
]
STAGE_COLUMNS = [
    "det_shift",
    "det_bright",
    "det_peak",
    "det_pvar",
    "det_clust",
    "det_snr",
    "det_pos",
]


def make_flagged_stack_inputs(**kwargs) -> dict:
    """Return synthetic inputs with a harmless mask plane set everywhere.

    The search only uses pixels whose mask value is non-zero after the bad
    planes are removed, so a plane outside the bad list has to be set for
    any pixel to be searched (see `test_search_uses_unflagged_pixels`).
    """
    stack_inputs = make_stack_inputs(**kwargs)
    stack_inputs["masks"] |= np.uint32(1 << BITMASK["DETECTED"])
    return stack_inputs


@pytest.fixture(scope="module")
def result():
    """Search result for the default synthetic images."""
    return search.run(
        stack_inputs=make_flagged_stack_inputs(),
        stack_params=make_stack_params(),
        low_mem_tile_w=64,
    )


def test_search_result_layout(result):
    n_det = len(result.detections)
    assert n_det > 0
    assert result.detections.colnames == DETECTION_COLUMNS
    assert result.stamps.shape == (n_det, 15, 15)
    assert result.var_stamps.shape == (n_det, 15, 15)
    assert list(np.argsort(result.detections["snr"])[::-1]) == list(range(n_det))
    # No detection frame was given, so sky positions are the sentinel.
    assert np.all(result.detections["ra_deg"] == 9999.0)
    assert result.params == make_stack_params()
    assert result.detection_frame is None


def test_search_recovers_plants(result):
    plants = result.plants
    assert len(plants) == 3
    for column in STAGE_COLUMNS + ["num_match", "min_dist_r", "min_dist_v", "flux", "snr"]:
        assert column in plants.colnames
    # Every plant is seen by the raw shift-and-stack stage.
    assert np.all(plants["det_shift"] == 1)
    found = plants["num_match"] > 0
    assert found.sum() >= 2
    assert np.all(plants["min_dist_r"][found] < 4.0)
    assert np.all(plants["min_dist_v"][found] < 60.0)
    assert np.all(plants["snr"][found] > 5.5)


def test_search_detections_are_plants(result):
    final = result.detection_matches[result.detection_matches["detection_type"] == "det_pos"]
    assert len(final) >= 2
    assert np.all(final["dist_r"] < 4.0)
    assert np.all(final["dist_v"] < 60.0)
    # Detections move the way the planted sources do.
    assert np.all(final["det_rate_x"] < 0.0)
    assert np.all(final["det_rate_y"] > 0.0)


@pytest.mark.xfail(
    strict=True,
    reason="search.run drops every pixel whose mask value is zero",
)
def test_search_uses_unflagged_pixels():
    result = search.run(
        stack_inputs=make_stack_inputs(),
        stack_params=make_stack_params(),
        low_mem_tile_w=64,
    )
    assert (result.plants["num_match"] > 0).sum() >= 2


@pytest.mark.xfail(
    strict=True,
    reason="search.run raises when no candidate survives the filters",
)
def test_search_without_sources_returns_empty_result():
    result = search.run(
        stack_inputs=make_flagged_stack_inputs(flux=0.0),
        stack_params=make_stack_params(),
        low_mem_tile_w=64,
    )
    assert len(result.detections) == 0
    assert result.stamps.shape[0] == 0
