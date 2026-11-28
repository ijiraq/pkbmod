"""Lightweight checks for StackResult detection table helpers."""

import numpy as np

from pkbmod.search import detections_array_to_table


def test_detections_array_to_table_ordering():
    # columns: x, y, rate_idx, flux_snr, flux, snr, iv_flux_snr
    detections = np.array(
        [
            [10.0, 20.0, 0.0, 1.0, 100.0, 50.0, 2.0],
            [11.0, 21.0, 1.0, 1.5, 200.0, 80.0, 3.0],
        ],
        dtype=np.float64,
    )
    rates = np.array([[1.0, -2.0], [3.0, -4.0]], dtype=np.float64)
    det_idx = np.array([1, 0], dtype=np.int64)
    table = detections_array_to_table(detections, rates, det_idx, detection_frame=None)
    assert len(table) == 2
    assert table["snr"][0] == 80.0
    assert table["x"][0] == 11.0
    assert table["x_v"][0] == 3.0
    assert table["ra_deg"][0] == 9999.0


def test_motion_detections_table_roundtrip():
    from pkbmod.motion_stamps import detections_table_to_arrays

    detections = np.array(
        [[5.0, 6.0, 0.0, 1.0, 10.0, 9.0, 1.0]],
        dtype=np.float64,
    )
    rates = np.array([[7.0, 8.0]], dtype=np.float64)
    table = detections_array_to_table(detections, rates, np.array([0]), None)
    dets = detections_table_to_arrays(table)
    assert dets["x"][0] == 5.0
    assert dets["y_v"][0] == 8.0
