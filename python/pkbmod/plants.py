"""Conversion of ``sso_injection_catalog`` tables into search plant tables.

Catalogs are already propagated to the visit epoch (``ra``/``dec`` in deg,
``dra``/``ddec`` in arcsec/h). No orbital re-propagation is performed.

The WCS arguments are duck-typed (anything with the ``skyToPixelArray``
method of `lsst.afw.geom.SkyWcs`), so this module does not import ``lsst``.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import numpy as np
from astropy.table import Table, vstack

__all__ = [
    "dra_ddec_arcsec_h_to_rate_pix_day",
    "empty_plants",
    "merge_injection_catalogs",
    "sso_catalog_to_plants",
]

logger = logging.getLogger(__name__)


def empty_plants() -> Table:
    """Return a plant table with the search columns and no rows."""
    return Table(
        names=["plant_id", "ra", "dec", "x0", "y0", "rate_x", "rate_y", "mag"],
        dtype=["i8", "f8", "f8", "f8", "f8", "f8", "f8", "f8"],
    )


def dra_ddec_arcsec_h_to_rate_pix_day(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    dra_arcsec_h: np.ndarray,
    ddec_arcsec_h: np.ndarray,
    wcs: Any,
    *,
    dt_hours: float = 24.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert on-sky rates (arcsec/h east/north) to pixels/day via ``wcs``.

    Uses a finite difference: sky position now vs after ``dt_hours`` (default
    one day), then pixel offset / days → pixels/day.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    dra = np.asarray(dra_arcsec_h, dtype=np.float64)
    ddec = np.asarray(ddec_arcsec_h, dtype=np.float64)

    cos_dec = np.cos(np.deg2rad(dec))
    # Avoid divide-by-zero at the poles; rates there are ill-defined in RA.
    cos_dec = np.where(np.abs(cos_dec) < 1e-12, 1e-12, cos_dec)
    ra2 = ra + (dra * dt_hours / 3600.0) / cos_dec
    dec2 = dec + (ddec * dt_hours / 3600.0)

    x0, y0 = wcs.skyToPixelArray(ra.tolist(), dec.tolist(), degrees=True)
    x1, y1 = wcs.skyToPixelArray(ra2.tolist(), dec2.tolist(), degrees=True)
    days = dt_hours / 24.0
    return (np.asarray(x1) - np.asarray(x0)) / days, (np.asarray(y1) - np.asarray(y0)) / days


def sso_catalog_to_plants(
    catalog: Table,
    *,
    wcs: Any,
    xy0: tuple[float, float],
    bbox_width: int,
    bbox_height: int,
) -> Table:
    """Map an ``sso_injection_catalog`` table into stack plant columns.

    Parameters
    ----------
    catalog
        Visit-epoch SSO catalog with ``injection_id``, ``ra``, ``dec``,
        ``dra``, ``ddec``, ``mag``.
    wcs
        LSST ``SkyWcs`` for the reference Exposure.
    xy0
        ``(x, y)`` origin of the reference Exposure (``getXY0()``).
    bbox_width, bbox_height
        Reference Exposure bbox size for the on-image clip.
    """
    if len(catalog) == 0:
        return empty_plants()

    required = ("injection_id", "ra", "dec", "dra", "ddec", "mag")
    missing = [c for c in required if c not in catalog.colnames]
    if missing:
        raise ValueError(f"sso_injection_catalog missing columns: {missing}")

    ra = np.asarray(catalog["ra"], dtype=np.float64)
    dec = np.asarray(catalog["dec"], dtype=np.float64)
    x, y = wcs.skyToPixelArray(ra.tolist(), dec.tolist(), degrees=True)
    ox, oy = float(xy0[0]), float(xy0[1])
    x0 = np.asarray(x, dtype=np.float64) - ox
    y0 = np.asarray(y, dtype=np.float64) - oy
    rate_x, rate_y = dra_ddec_arcsec_h_to_rate_pix_day(
        ra, dec, catalog["dra"], catalog["ddec"], wcs
    )

    plants = Table(
        {
            "plant_id": np.asarray(catalog["injection_id"], dtype=np.int64),
            "ra": ra,
            "dec": dec,
            "x0": x0,
            "y0": y0,
            "rate_x": np.asarray(rate_x, dtype=np.float64),
            "rate_y": np.asarray(rate_y, dtype=np.float64),
            "mag": np.asarray(catalog["mag"], dtype=np.float64),
        }
    )
    on_image = (
        (plants["x0"] > 0)
        & (plants["x0"] < bbox_width)
        & (plants["y0"] > 0)
        & (plants["y0"] < bbox_height)
    )
    return plants[on_image]


def merge_injection_catalogs(catalogs: Iterable[Table]) -> Table:
    """Join the injection catalogs of one visit into a single table.

    Parameters
    ----------
    catalogs : `~collections.abc.Iterable` [`astropy.table.Table`]
        Catalogs of one visit, typically one per detector.

    Returns
    -------
    catalog : `astropy.table.Table`
        All rows, keeping the first of those that share an
        ``injection_id`` (the same source can be listed by more than one
        detector).
    """
    catalogs = [catalog for catalog in catalogs if len(catalog) > 0]
    if not catalogs:
        return Table()
    catalog = vstack(catalogs, metadata_conflicts="silent")
    if "injection_id" not in catalog.colnames:
        return catalog
    _, idx = np.unique(np.asarray(catalog["injection_id"]), return_index=True)
    return catalog[np.sort(idx)]
