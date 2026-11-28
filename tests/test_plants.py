"""Tests of the conversion of injection catalogs into plant tables."""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from pkbmod.plants import (
    dra_ddec_arcsec_h_to_rate_pix_day,
    empty_plants,
    merge_injection_catalogs,
    sso_catalog_to_plants,
)

PLANT_COLUMNS = ["plant_id", "ra", "dec", "x0", "y0", "rate_x", "rate_y", "mag"]


class _FakeWcs:
    """Identity-ish WCS: x ~ ra*scale, y ~ dec*scale (degrees → pixels)."""

    def __init__(self, scale_pix_per_deg: float = 3600.0 / 0.168):
        self.scale = float(scale_pix_per_deg)

    def skyToPixelArray(self, ra, dec, degrees=True):
        assert degrees
        ra = np.asarray(ra, dtype=np.float64)
        dec = np.asarray(dec, dtype=np.float64)
        return ra * self.scale, dec * self.scale


def test_dra_ddec_to_pix_day_finite_difference():
    wcs = _FakeWcs(scale_pix_per_deg=1000.0)
    # 1000 pix/deg is 1000/3600 pix/arcsec, so 1 arcsec/h is 24 times
    # that in pix/day.
    ra = np.array([10.0])
    dec = np.array([0.0])  # cos(dec)=1
    dra = np.array([1.0])  # arcsec/h east
    ddec = np.array([0.0])
    rx, ry = dra_ddec_arcsec_h_to_rate_pix_day(ra, dec, dra, ddec, wcs)
    assert np.isclose(rx[0], 1000.0 / 3600.0 * 24.0, rtol=1e-6)
    assert np.isclose(ry[0], 0.0, atol=1e-9)


def test_sso_catalog_to_plants_clip_and_columns():
    wcs = _FakeWcs(scale_pix_per_deg=100.0)
    # Place one plant inside bbox and one outside.
    cat = Table(
        {
            "injection_id": np.array([1, 2], dtype=np.int64),
            "ra": np.array([1.0, 50.0]),
            "dec": np.array([1.0, 1.0]),
            "dra": np.array([0.0, 0.0]),
            "ddec": np.array([1.0, 0.0]),
            "mag": np.array([22.0, 23.0]),
        }
    )
    plants = sso_catalog_to_plants(
        cat, wcs=wcs, xy0=(0.0, 0.0), bbox_width=200, bbox_height=200
    )
    assert len(plants) == 1
    assert plants["plant_id"][0] == 1
    assert set(plants.colnames) == {
        "plant_id",
        "ra",
        "dec",
        "x0",
        "y0",
        "rate_x",
        "rate_y",
        "mag",
    }
    assert plants["x0"][0] == 100.0
    assert plants["y0"][0] == 100.0
    # 1 arcsec/h north → 100/3600*24 pix/day in y
    assert np.isclose(plants["rate_y"][0], 100.0 / 3600.0 * 24.0, rtol=1e-6)


def test_empty_catalog_gives_empty_plants():
    plants = sso_catalog_to_plants(Table(), wcs=_FakeWcs(), xy0=(0.0, 0.0), bbox_width=10, bbox_height=10)
    assert len(plants) == 0
    assert plants.colnames == PLANT_COLUMNS
    assert empty_plants().colnames == PLANT_COLUMNS


def test_merge_injection_catalogs_keeps_one_row_per_source():
    first = Table({"injection_id": [3, 1], "mag": [23.0, 21.0]})
    second = Table({"injection_id": [1, 2], "mag": [99.0, 22.0]})
    merged = merge_injection_catalogs([first, Table(), second])
    assert list(merged["injection_id"]) == [3, 1, 2]
    assert list(merged["mag"]) == [23.0, 21.0, 22.0]


def test_merge_injection_catalogs_without_rows():
    assert len(merge_injection_catalogs([])) == 0
    assert len(merge_injection_catalogs([Table(), Table()])) == 0
