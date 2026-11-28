"""Load NH ``sso_injection_catalog`` rows into the stack plant table.

Catalogs are already propagated to the visit epoch (``ra``/``dec`` in deg,
``dra``/``ddec`` in arcsec/h). No orbital re-propagation is performed.
"""
from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np
from astropy.table import Table, vstack
from lsst.daf.butler import DatasetRef

logger = logging.getLogger(__name__)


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
        return Table(
            names=["plant_id", "ra", "dec", "x0", "y0", "rate_x", "rate_y", "mag"],
            dtype=["i8", "f8", "f8", "f8", "f8", "f8", "f8", "f8"],
        )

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


def _dedupe_by_injection_id(catalog: Table) -> Table:
    if len(catalog) == 0 or "injection_id" not in catalog.colnames:
        return catalog
    _, idx = np.unique(np.asarray(catalog["injection_id"]), return_index=True)
    return catalog[np.sort(idx)]


def get_injected_source_catalog(
    day_obs: int,
    skymap: str,
    tract: int,
    patch: int,
    butler,
    collections: str | Sequence[str],
    injection_catalog_collections: str | Sequence[str] | None = None,
    instrument: str = "HSC",
    injection_catalog_dataset_type: str = "sso_injection_catalog",
    warp_refs: Sequence[DatasetRef] | None = None,
    warp_dataset_type: str = "injected_diff_directWarp",
):
    """Load ``sso_injection_catalog`` for the reference visit and map to plants.

    Catalogs are already at the visit epoch. Positions are projected into the
    reference Exposure pixel frame; ``dra``/``ddec`` (arcsec/h) become
    ``rate_x``/``rate_y`` (pixels/day).

    ``skymap``/``tract``/``patch`` are unused for the catalog query (visit-level
    dataset) but retained for call-site compatibility.
    """
    del skymap, tract, patch  # visit-level catalogs; kept in signature for callers

    plant_collections = injection_catalog_collections or collections

    if warp_refs is None:
        where = f"instrument='{instrument}' AND day_obs={day_obs}"
        warp_refs = sorted(
            butler.query_datasets(
                warp_dataset_type,
                collections=collections,
                where=where,
                order_by="visit",
            ),
            key=lambda r: int(r.dataId["visit"]),
        )
    else:
        warp_refs = sorted(list(warp_refs), key=lambda r: int(r.dataId["visit"]))

    if len(warp_refs) < 1:
        raise ValueError(
            f"No warp/exposure datasets for collections={collections!r} day_obs={day_obs}"
        )

    ref_visit = int(warp_refs[0].dataId["visit"])
    where = f"instrument='{instrument}' AND day_obs={day_obs} AND visit={ref_visit}"

    catalog_refs = list(
        butler.query_datasets(
            injection_catalog_dataset_type,
            collections=plant_collections,
            where=where,
            find_first=False,
        )
    )
    if not catalog_refs:
        raise ValueError(
            f"No datasets of type {injection_catalog_dataset_type!r} for "
            f"collections={plant_collections!r} where={where!r}"
        )

    catalog = vstack([butler.get(r) for r in catalog_refs], metadata_conflicts="silent")
    catalog = _dedupe_by_injection_id(catalog)
    logger.info(
        "Loaded %d %s rows for visit=%s (%d detector refs, after dedupe)",
        len(catalog),
        injection_catalog_dataset_type,
        ref_visit,
        len(catalog_refs),
    )

    reference = butler.get(warp_refs[0])
    bbox = reference.getBBox()
    xy0 = reference.getXY0()
    return sso_catalog_to_plants(
        catalog,
        wcs=reference.getWcs(),
        xy0=(xy0.getX(), xy0.getY()),
        bbox_width=bbox.getWidth(),
        bbox_height=bbox.getHeight(),
    )
