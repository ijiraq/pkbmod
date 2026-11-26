"""Tangent-plane sky geometry helpers for orbit-based stamp footprints (numpy-only)."""

from __future__ import annotations

import numpy as np
from astropy.wcs import WCS


def ellipse_2sigma_tangent_points(
    e_center_arcsec: float,
    n_center_arcsec: float,
    *,
    maj_arcsec_2sigma: float,
    min_arcsec_2sigma: float,
    pa_deg_east_of_north: float,
    n_phi: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the 2σ ellipse boundary in tangent plane `(east, north)` arcseconds.

    Major axis is ``pa_deg_east_of_north`` degrees east of north; ellipse semi-axes at 2σ.
    """
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi)
    pa = np.deg2rad(pa_deg_east_of_north)
    ue = np.sin(pa)
    un = np.cos(pa)
    ve = -np.cos(pa)
    vn = np.sin(pa)
    c = np.cos(phi)
    s = np.sin(phi)
    e = (
        float(e_center_arcsec)
        + maj_arcsec_2sigma * c * ue
        + min_arcsec_2sigma * s * ve
    )
    n = (
        float(n_center_arcsec)
        + maj_arcsec_2sigma * c * un
        + min_arcsec_2sigma * s * vn
    )
    return e.astype(np.float64), n.astype(np.float64)


def ra_dec_offsets_from_en_arcsec(
    ref_ra_deg: float,
    ref_dec_deg: float,
    east_arcsec: np.ndarray | float,
    north_arcsec: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    cos_ref = np.cos(np.deg2rad(ref_dec_deg))
    east = np.asarray(east_arcsec, dtype=np.float64)
    north = np.asarray(north_arcsec, dtype=np.float64)
    ra = np.asarray(ref_ra_deg, dtype=np.float64) + east / (3600.0 * cos_ref)
    dec = np.asarray(ref_dec_deg, dtype=np.float64) + north / 3600.0
    return ra, dec


def tangent_offsets_arcsec(
    ref_ra_deg: float,
    ref_dec_deg: float,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cos_ref = np.cos(np.deg2rad(ref_dec_deg))
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    e = (ra - ref_ra_deg) * cos_ref * 3600.0
    n = (dec - ref_dec_deg) * 3600.0
    return e, n


def union_footprint_radec_deg(
    ref_ra_deg: float,
    ref_dec_deg: float,
    ra_track: np.ndarray,
    dec_track: np.ndarray,
    dra_1sigma_arcsec: np.ndarray,
    ddec_1sigma_arcsec: np.ndarray,
    pa_deg: np.ndarray,
    *,
    margin_arcsec: float,
) -> tuple[float, float, float, float]:
    e_t, n_t = tangent_offsets_arcsec(ref_ra_deg, ref_dec_deg, ra_track, dec_track)
    maj2 = np.asarray(dra_1sigma_arcsec, dtype=np.float64) * 2.0
    min2 = np.asarray(ddec_1sigma_arcsec, dtype=np.float64) * 2.0
    pa_a = np.asarray(pa_deg, dtype=np.float64)
    pts_e = list(e_t.ravel())
    pts_n = list(n_t.ravel())
    for i in range(len(ra_track)):
        e_s, n_s = ellipse_2sigma_tangent_points(
            e_t[i],
            n_t[i],
            maj_arcsec_2sigma=maj2[i],
            min_arcsec_2sigma=min2[i],
            pa_deg_east_of_north=float(pa_a[i]),
        )
        pts_e.extend(list(e_s.ravel()))
        pts_n.extend(list(n_s.ravel()))
    e_lo = float(np.min(pts_e)) - margin_arcsec
    e_hi = float(np.max(pts_e)) + margin_arcsec
    n_lo = float(np.min(pts_n)) - margin_arcsec
    n_hi = float(np.max(pts_n)) + margin_arcsec
    corners_e = np.array([e_lo, e_lo, e_hi, e_hi])
    corners_n = np.array([n_lo, n_hi, n_lo, n_hi])
    ra_list, dec_list = ra_dec_offsets_from_en_arcsec(
        ref_ra_deg, ref_dec_deg, corners_e, corners_n
    )
    return (
        float(np.min(ra_list)),
        float(np.max(ra_list)),
        float(np.min(dec_list)),
        float(np.max(dec_list)),
    )


def tangent_halfwidth_arcsec_corners(
    ref_ra_deg: float,
    ref_dec_deg: float,
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
) -> tuple[float, float]:
    ra_c = np.array([ra_min, ra_min, ra_max, ra_max])
    dec_c = np.array([dec_min, dec_max, dec_min, dec_max])
    e, n = tangent_offsets_arcsec(ref_ra_deg, ref_dec_deg, ra_c, dec_c)
    return float(np.max(np.abs(e))), float(np.max(np.abs(n)))


def make_stamp_wcs_tan_deg(
    crval_ra_deg: float,
    crval_dec_deg: float,
    nx: int,
    ny: int,
    scale_arcsec_per_pix: float,
) -> WCS:
    w = WCS(naxis=2)
    cdelt = scale_arcsec_per_pix / 3600.0
    w.wcs.crpix = np.array([(nx + 1) / 2.0, (ny + 1) / 2.0])
    w.wcs.crval = np.array([crval_ra_deg, crval_dec_deg])
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = np.array([-cdelt, cdelt])
    w.wcs.cunit = ["deg", "deg"]
    return w


def odd_grid_extent(half_width_arcsec: float, scale_arcsec_per_pix: float) -> int:
    s = max(3, int(np.ceil(2.0 * half_width_arcsec / scale_arcsec_per_pix)))
    if s % 2 == 0:
        s += 1
    return s


def radec_arrays_from_stamp_wcs(wcs: WCS, ny: int, nx: int) -> tuple[np.ndarray, np.ndarray]:
    jj, ii = np.mgrid[0:ny, 0:nx]
    xx = ii.astype(np.float64)
    yy = jj.astype(np.float64)
    sc = wcs.pixel_to_world(xx.ravel(), yy.ravel())
    ra = np.asarray(sc.ra.deg, dtype=np.float64).reshape(ny, nx)
    dec = np.asarray(sc.dec.deg, dtype=np.float64).reshape(ny, nx)
    return ra, dec
