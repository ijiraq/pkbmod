"""Orbit-guided, ellipse-sized Butler stamps spanning multiple tract patches.

Loads difference warps for patches overlapping an ephemeris plus 2σ error envelope,
resamples each visit onto a common tangent WCS, deduplicates overlapping patch pixels
(lowest patch id wins), then writes coadded **science FITS exposures** compatible with
`lsst.afw.image.ExposureF` (SCI + variance + mask, SkyWcs, scalar PhotoCalib from the seed
warp at the stamp sky center).

Optionally Butler.put exposes each coadd into an output RUN as new DatasetTypes
``pkbmod_orbitStamp_mean`` and ``pkbmod_orbitStamp_median``, using the warp
dataset's DimensionGroup and StorageClass.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

import lsst.geom as geom_lsst
import numpy as np
import numpy.ma as ma
from astropy import units as u
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from lsst.afw.fits import readMetadata
from lsst.afw.geom import SkyWcs, makeSkyWcs
from lsst.afw.image import ExposureF, MaskedImageF, PhotoCalib
from lsst.daf.butler import Butler, DatasetType, MissingDatasetTypeError
from lsst.geom import SpherePoint
from lsst.sphgeom import Box
from mp_ephem.bk_orbit import BKOrbit
from scipy.ndimage import map_coordinates

from butler_data_model import (
    ButlerDataModel,
    _detection_frame_from_exposure,
    _exposure_to_arrays,
)
from detection_frame import radec_deg_to_detection_xy

from orbit_geometry import (
    make_stamp_wcs_tan_deg,
    odd_grid_extent,
    radec_arrays_from_stamp_wcs,
    tangent_halfwidth_arcsec_corners,
    union_footprint_radec_deg,
)

logger = logging.getLogger(__name__)

# Butler output dataset names (Exposure storage class mirrored from warp `dataset_type`).
DEFAULT_ORBIT_STAMP_MEAN_DATASET_TYPE = "pkbmod_orbitStamp_mean"
DEFAULT_ORBIT_STAMP_MEDIAN_DATASET_TYPE = "pkbmod_orbitStamp_median"


def patches_intersecting_radec_bbox(
    butler_repo: Butler,
    *,
    skymap: str,
    tract: int,
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
) -> list[int]:
    reg = butler_repo.registry
    sky_box = Box.fromDegrees(float(ra_min), float(dec_min), float(ra_max), float(dec_max))
    where = f"skymap = '{skymap}' AND tract = {int(tract)}"
    out = [
        rec.id for rec in reg.queryDimensionRecords("patch", where=where)
        if rec.region.intersects(sky_box)
    ]
    return sorted(set(out))


def sorted_refs_for_patch(
    butler_repo: Butler,
    *,
    collections: str | Sequence[str],
    instrument: str,
    day_obs: int,
    skymap: str,
    tract: int,
    patch_id: int,
    band: str,
    dataset_type: str,
) -> list[Any]:
    where = (
        f"instrument='{instrument}' "
        f"AND day_obs={day_obs} "
        f"AND skymap='{skymap}' "
        f"AND tract={tract} "
        f"AND patch={patch_id} "
        f"AND band='{band}'"
    )
    refs = sorted(
        butler_repo.query_datasets(
            dataset_type,
            collections=collections,
            where=where,
            limit=None,
        ),
        key=lambda r: int(r.dataId["visit"]),
    )
    return refs


# typing Any for refs - avoid cyclic import DatasetRef


def refs_by_visit_sorted(refs: Sequence[Any]) -> dict[int, Any]:
    return {int(ref.dataId["visit"]): ref for ref in refs}


def badflags_integer(flag_keys: Sequence[str], bitmask: dict[str, int]) -> int:
    bits = 0
    for name in flag_keys:
        if name not in bitmask:
            logger.warning(
                "Mask plane %r not in bitmask (available: %s)",
                name,
                sorted(bitmask.keys()),
            )
            continue
        bits |= 1 << int(bitmask[name])
    return bits


def nominal_pixel_scale_arcsec(detection_frame: Mapping[str, object]) -> float:
    aw = detection_frame.get("wcs_astropy")
    try:
        if aw is None:
            raise ValueError("missing wcs_astropy")
        scales = proj_plane_pixel_scales(aw)
        return float(np.mean(scales) * 3600.0)
    except Exception as exc:
        logger.warning(
            "Falling back to nominal 0.2 arcsec/pix scale (%s)",
            exc,
        )
        return 0.2


def lsst_skyc_from_astropy_stamp(w_astropy: WCS, ny: int, nx: int) -> SkyWcs:
    """Recover an LSST `SkyWcs` from Astropy tangent WCS (FITS standard via `makeSkyWcs`)."""
    hdr = w_astropy.to_header(relax=True)
    hdu_l = fits.HDUList(
        [
            fits.PrimaryHDU(data=np.zeros((ny, nx), dtype=np.float32), header=hdr),
        ]
    )
    fp = tempfile.NamedTemporaryFile(prefix="pkb_orbitstamp_", suffix=".fits", delete=False)
    fname = fp.name
    fp.close()
    try:
        hdu_l.writeto(fname, overwrite=True)
        md = readMetadata(fname, int(0))
        return makeSkyWcs(md)
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


def stacked_sample_variance(cube: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-pixel ddof=1 variance over epochs (~NaN-aware). Single epoch → NaN."""
    vc = cube.astype(np.float64)
    masked = ma.masked_where(~valid.astype(bool), vc)
    variance = ma.filled(ma.var(masked, axis=0, ddof=1), np.nan)
    counts = np.sum(valid.astype(bool), axis=0)
    variance[counts < 2] = np.nan
    return variance


def scalar_photoCalib_for_stamp(
    calibration_exposure: Any,
    ra_icrs_deg: float,
    dec_icrs_deg: float,
    stamp_bbox_lsst,
) -> tuple[PhotoCalib | None, float, float, float]:
    """Return `(PhotoCalib, mag_at_1ct_per_s, mean_cal, calibration_err)` for the stamp bbox."""
    warp_wcs = calibration_exposure.getWcs()
    pc = calibration_exposure.getPhotoCalib()
    nan4 = float("nan")
    if warp_wcs is None or pc is None:
        return None, nan4, nan4, nan4
    sphere = SpherePoint(
        float(ra_icrs_deg) * geom_lsst.degrees,
        float(dec_icrs_deg) * geom_lsst.degrees,
    )
    pt = warp_wcs.skyToPixel(sphere)
    try:
        mag1 = float(pc.instFluxToMagnitude(1.0, pt))
    except Exception:
        mag1 = float(pc.instFluxToMagnitude(1.0))
    try:
        lcal = float(pc.getLocalCalibration(pt))
        cerr = float(pc.getCalibrationErr())
    except Exception:
        try:
            lcal = float(pc.getCalibrationMean())
            cerr = float(pc.getCalibrationErr())
        except Exception:
            return None, mag1, nan4, nan4
    return PhotoCalib(lcal, cerr, bbox=stamp_bbox_lsst), mag1, lcal, cerr


def orbit_stamp_butler_put_data_id(calib_ref: Any) -> dict[str, Any]:
    """Dimension keys forwarded to Butler.put (seed warp calibration ref)."""
    return dict(calib_ref.dataId.mapping)


def _json_safe_butler_put_data_id(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """JSON-serializable Butler data_id for ``*_meta.json``."""
    out: dict[str, Any] = {}
    for k0, v in mapping.items():
        k = str(k0)
        if isinstance(v, (str, bool, type(None))):
            out[k] = v
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        else:
            out[k] = str(v)
    return out


def ensure_orbit_stamp_dataset_types(
    registry: Any,
    *,
    warp_dataset_type_name: str,
    mean_dataset_type: str | None = None,
    median_dataset_type: str | None = None,
) -> tuple[str, str]:
    """Ensure mean/median stamp types exist with the same dimensions as the warp."""
    tmpl = registry.getDatasetType(warp_dataset_type_name)
    mean_name = mean_dataset_type or DEFAULT_ORBIT_STAMP_MEAN_DATASET_TYPE
    median_name = median_dataset_type or DEFAULT_ORBIT_STAMP_MEDIAN_DATASET_TYPE

    for name in (mean_name, median_name):
        try:
            existing = registry.getDatasetType(name)
        except MissingDatasetTypeError:
            dt = DatasetType(name, tmpl.dimensions, tmpl.storageClass)
            registry.registerDatasetType(dt)
            logger.info(
                "Registered Butler DatasetType %r (dimensions=%s storage_class=%s)",
                name,
                tmpl.dimensions,
                tmpl.storageClass.name,
            )
        else:
            if existing.dimensions != tmpl.dimensions:
                raise ValueError(
                    f"Existing DatasetType {name!r} dimensions {existing.dimensions!r} "
                    f"differs from warp template {warp_dataset_type_name!r} {tmpl.dimensions!r}"
                )
            if existing.storageClass != tmpl.storageClass:
                raise ValueError(
                    f"Existing DatasetType {name!r} storage class {existing.storageClass!r} "
                    f"!= warp template storage class {tmpl.storageClass!r}"
                )

    return mean_name, median_name


def build_orbit_stamp_exposure(
    *,
    science: np.ndarray,
    sci_variance: np.ndarray,
    astro_wcs: WCS,
    calibration_exposure: Any,
    ra_icrs_center_deg: float,
    dec_icrs_center_deg: float,
    calib_seed_ref: Any,
    warp_dataset_type: str,
    orbit_ast_name: str,
    coadd_kind: str,
    overlap_patches: Sequence[int],
) -> ExposureF:
    """Assemble Butler-style ``ExposureF`` (science/variance/mask/WCS/metadata/PhotoCalib)."""
    if science.shape != sci_variance.shape:
        raise ValueError("science/variance shapes must match")
    ny, nx = science.shape

    sci32 = science.astype(np.float32, copy=False)
    var64 = sci_variance.astype(np.float64)
    finite_var = np.isfinite(var64) & (var64 > 0.0)
    ok_pix = np.isfinite(sci32.astype(np.float64)) & finite_var

    mi = MaskedImageF(int(nx), int(ny))
    mi.image.array[:, :] = np.where(ok_pix, sci32, 0.0).astype(np.float32)
    mi.variance.array[:, :] = np.where(
        ok_pix, np.clip(var64, 1e-20, np.inf).astype(np.float32), 0.0
    ).astype(np.float32)
    nod = mi.mask.getPlaneBitMask("NO_DATA")
    mi.mask.array[:, :] = 0
    mi.mask.array[~ok_pix] |= nod

    stamp_bbox_lsst = mi.getBBox()

    lsst_wcs = lsst_skyc_from_astropy_stamp(astro_wcs, int(ny), int(nx))
    exp = ExposureF(mi, lsst_wcs)

    pc_stamp, mag1, mean_cal_l, cerr = scalar_photoCalib_for_stamp(
        calibration_exposure,
        ra_icrs_center_deg,
        dec_icrs_center_deg,
        stamp_bbox_lsst,
    )
    if pc_stamp is not None:
        exp.setPhotoCalib(pc_stamp)

    md = exp.getMetadata()
    if math.isfinite(mag1):
        md.setDouble("FZPMAG1C", float(mag1))
    if math.isfinite(mean_cal_l):
        md.setDouble("FZPCALMN", float(mean_cal_l))
    if math.isfinite(cerr):
        md.setDouble("FZPCALER", float(cerr))
    md.setString("FZPCADD", coadd_kind)
    md.setString("FZPORBF", orbit_ast_name[:2048])
    md.setString("FZP_DS", warp_dataset_type)
    md.setString("FZPID", repr(calib_seed_ref.dataId.required)[:4096])
    md.setDouble("FZPCLRA", float(ra_icrs_center_deg))
    md.setDouble("FZPCLDE", float(dec_icrs_center_deg))
    patch_str = ",".join(str(int(p)) for p in overlap_patches)
    md.setString("FZPPATS", patch_str[:2048])

    return exp


def write_orbit_stamp_exposure(
    *,
    fits_path: Path,
    science: np.ndarray,
    sci_variance: np.ndarray,
    astro_wcs: WCS,
    calibration_exposure: Any,
    ra_icrs_center_deg: float,
    dec_icrs_center_deg: float,
    calib_seed_ref: Any,
    orbit_ast_name: str,
    dataset_type: str,
    coadd_kind: str,
    overlap_patches: Sequence[int],
) -> ExposureF:
    """Write Butler-style ``ExposureF`` stamp FITS; returns the in-memory exposure."""
    exp = build_orbit_stamp_exposure(
        science=science,
        sci_variance=sci_variance,
        astro_wcs=astro_wcs,
        calibration_exposure=calibration_exposure,
        ra_icrs_center_deg=ra_icrs_center_deg,
        dec_icrs_center_deg=dec_icrs_center_deg,
        calib_seed_ref=calib_seed_ref,
        warp_dataset_type=dataset_type,
        orbit_ast_name=orbit_ast_name,
        coadd_kind=coadd_kind,
        overlap_patches=overlap_patches,
    )
    exp.writeFits(str(fits_path))
    md = exp.getMetadata()
    mz = float(md.getScalar("FZPMAG1C")) if md.exists("FZPMAG1C") else float("nan")
    logger.info(
        "Wrote %s ExposureF stamp FITS FZPMAG1C=%s "
        "(instFluxToMagnitude(1,pos) AB mag from seed warp)",
        fits_path,
        mz,
    )
    return exp


def nn_resample_exposure_plane(
    data: np.ndarray,
    mask_uint32: np.ndarray,
    frame: Mapping[str, Any],
    *,
    badflags_int: int,
    ra_deg_grid: np.ndarray,
    dec_deg_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbour resample; returns (samples, validity)."""
    h, w = data.shape
    ra = np.asarray(ra_deg_grid, dtype=np.float64).ravel()
    dec = np.asarray(dec_deg_grid, dtype=np.float64).ravel()
    px, py = radec_deg_to_detection_xy(frame, ra, dec)
    if px is None or py is None:
        out = np.full(ra_deg_grid.shape, np.nan)
        ok = np.zeros(ra_deg_grid.shape, dtype=bool)
        return out, ok
    px = np.asarray(px, dtype=np.float64).reshape(ra_deg_grid.shape).ravel()
    py = np.asarray(py, dtype=np.float64).reshape(ra_deg_grid.shape).ravel()
    inside = (
        np.isfinite(px)
        & np.isfinite(py)
        & (px >= -0.5)
        & (px <= float(w - 0.501))
        & (py >= -0.5)
        & (py <= float(h - 0.501))
    )
    coords = np.vstack([py, px])
    sampled = map_coordinates(data, coords, order=0, mode="constant", cval=np.nan)
    samp_m = map_coordinates(
        mask_uint32.astype(np.float32),
        coords,
        order=0,
        mode="constant",
        cval=np.nan,
    )
    sm = np.asarray(samp_m, dtype=np.uint32).ravel()
    bad_mask = (((sm.astype(np.uint64)) & np.uint64(badflags_int)) != np.uint64(0)) | ~np.isfinite(
        sampled
    )
    good = (~bad_mask.reshape(ra_deg_grid.shape)) & inside.reshape(ra_deg_grid.shape)
    samp = sampled.reshape(ra_deg_grid.shape)
    return samp, good


def predict_ephemeris_track(
    orbit: BKOrbit, mjds: np.ndarray, obs_code: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    ra = []
    dec = []
    dar = []
    dde = []
    pa = []
    for mjd in np.asarray(mjds, dtype=np.float64):
        orbit.predict(Time(float(mjd), format="mjd", scale="utc"), obs_code=obs_code)
        ra.append(float(orbit.ra.to(u.deg).value))
        dec.append(float(orbit.dec.to(u.deg).value))
        dar.append(float(orbit.dra.to(u.arcsec).value))
        dde.append(float(orbit.ddec.to(u.arcsec).value))
        pa.append(float(orbit.pa.to(u.deg).value))
    return (
        np.asarray(ra, dtype=np.float64),
        np.asarray(dec, dtype=np.float64),
        np.asarray(dar, dtype=np.float64),
        np.asarray(dde, dtype=np.float64),
        np.asarray(pa, dtype=np.float64),
    )


def run_orbit_stamps_butler(
    *,
    butler: str | Path,
    collections: str,
    orbit_ast_path: str | Path,
    day_obs: int,
    skymap: str,
    tract: int,
    seed_patch: int,
    band: str,
    dataset_type: str,
    instrument: str,
    output_dir: str | Path | None,
    flag_keys: Sequence[str],
    variance_trim: float,
    data_dtype: np.dtype = np.float32,
    obs_code: int = 568,
    abg_path: str | Path | None = None,
    margin_arcsec: float | None = None,
    fwhm_arcsec_nominal: float = 1.5,
    output_run: str | None = None,
    orbit_stamp_mean_dataset_type: str | None = None,
    orbit_stamp_median_dataset_type: str | None = None,
) -> dict[str, Any]:
    """Build orbit-aligned multi-patch stamps; returns paths written and optional refs."""

    ast_path = Path(orbit_ast_path)
    orbit = BKOrbit(None, ast_filename=str(ast_path), abg_file=str(abg_path) if abg_path else None)

    seed_dm = ButlerDataModel(
        str(butler),
        collections,
        day_obs,
        skymap,
        tract,
        seed_patch,
        band=band,
        dataset_type=dataset_type,
        instrument=instrument,
        data_dtype=data_dtype,
        with_plants=False,
    )
    seed_dm.mask_variance(variance_trim)
    si = seed_dm.pack_inputs()
    mjds = np.asarray(si["mjds"], dtype=np.float64)
    visits = np.asarray(si["im_nums"]).astype(np.int64)
    det_seed = si["detection_frame"]
    bad_int = badflags_integer(flag_keys, si["bitmask"])

    bt = seed_dm.butler

    (
        ra_t,
        dec_t,
        dra_1sig,
        ddec_1sig,
        pa_t,
    ) = predict_ephemeris_track(orbit, mjds, obs_code)

    ref_ra = float(np.mean(ra_t))
    ref_dec = float(np.mean(dec_t))
    pix_scale_arcsec = nominal_pixel_scale_arcsec(det_seed)

    if margin_arcsec is None:
        margin_arcsec = float(fwhm_arcsec_nominal * pix_scale_arcsec)

    ra_min_u, ra_max_u, dec_min_u, dec_max_u = union_footprint_radec_deg(
        ref_ra,
        ref_dec,
        ra_t,
        dec_t,
        dra_1sig,
        ddec_1sig,
        pa_t,
        margin_arcsec=float(margin_arcsec),
    )
    overlap_patches = patches_intersecting_radec_bbox(
        bt,
        skymap=skymap,
        tract=tract,
        ra_min=ra_min_u,
        ra_max=ra_max_u,
        dec_min=dec_min_u,
        dec_max=dec_max_u,
    )
    if int(seed_patch) not in overlap_patches:
        overlap_patches.append(int(seed_patch))
    overlap_patches = sorted(set(overlap_patches))
    logger.info(
        "Orbit stamps: tract=%s patches=%s (from footprint intersection)",
        tract,
        overlap_patches,
    )

    half_e, half_n = tangent_halfwidth_arcsec_corners(
        ref_ra, ref_dec, ra_min_u, ra_max_u, dec_min_u, dec_max_u
    )
    nx = odd_grid_extent(half_e, pix_scale_arcsec)
    ny = odd_grid_extent(half_n, pix_scale_arcsec)

    stamp_wcs = make_stamp_wcs_tan_deg(ref_ra, ref_dec, nx, ny, pix_scale_arcsec)
    ra_grid, dec_grid = radec_arrays_from_stamp_wcs(stamp_wcs, ny, nx)

    refs_cache: MutableMapping[int, dict[int, Any]] = {}

    epochs_data: list[np.ndarray] = []
    epochs_ok: list[np.ndarray] = []

    for vid in visits:
        mosaic = np.full((ny, nx), np.nan, dtype=data_dtype)
        written = np.zeros((ny, nx), dtype=bool)
        for pid in overlap_patches:
            if pid not in refs_cache:
                refs_cache[pid] = refs_by_visit_sorted(
                    sorted_refs_for_patch(
                        bt,
                        collections=collections,
                        instrument=instrument,
                        day_obs=day_obs,
                        skymap=skymap,
                        tract=tract,
                        patch_id=pid,
                        band=band,
                        dataset_type=dataset_type,
                    )
                )
            ref_obj = refs_cache[pid].get(int(vid))
            if ref_obj is None:
                continue
            exp = bt.get(ref_obj)
            data, _, mask_u32 = _exposure_to_arrays(exp, np.dtype(data_dtype))
            frame_i = _detection_frame_from_exposure(
                exp, ref_obj.dataId.required, dataset_type
            )
            samp, ok = nn_resample_exposure_plane(
                data,
                mask_u32,
                frame_i,
                badflags_int=bad_int,
                ra_deg_grid=ra_grid,
                dec_deg_grid=dec_grid,
            )
            sel = ok & (~written)
            mosaic[sel] = samp[sel]
            written |= sel
        epochs_data.append(mosaic.copy())
        epochs_ok.append(np.isfinite(mosaic))

    if not epochs_data:
        raise RuntimeError(
            "orbit-stamps-butler: no warp epochs were assembled (visit list empty or no datasets found)."
        )

    cube = np.stack(epochs_data, axis=0)
    okcube = np.stack(epochs_ok, axis=0)
    valid = okcube & np.isfinite(cube)
    masked = ma.masked_where(~valid, cube)
    stacked_mean = np.ma.filled(np.ma.mean(masked, axis=0), np.nan).astype(np.float64)
    stacked_med = np.ma.filled(np.ma.median(masked, axis=0), np.nan).astype(np.float64)

    repo_path = Path(butler) if isinstance(butler, (str, Path)) else Path(".")
    out_base_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(
            "/".join([str(repo_path), collections, "pkbmod", str(day_obs), str(tract), str(seed_patch)])
        )
    )
    out_base_dir.mkdir(parents=True, exist_ok=True)

    base = f"stamps_orbit_tg_{day_obs}_{band}_{tract}_{seed_patch}_{nx}x{ny}"

    var_epoch = stacked_sample_variance(cube, valid)
    seed_ref_by_visit = refs_by_visit_sorted(
        sorted_refs_for_patch(
            bt,
            collections=collections,
            instrument=instrument,
            day_obs=day_obs,
            skymap=skymap,
            tract=tract,
            patch_id=int(seed_patch),
            band=band,
            dataset_type=dataset_type,
        )
    )
    calib_seed_ref = seed_ref_by_visit[int(visits[0])]
    calib_exposure = bt.get(calib_seed_ref)

    paths: dict[str, Any] = {}
    mean_path = out_base_dir / f"{base}_sr.fits"
    med_path = out_base_dir / f"{base}_sr_med.fits"
    meta_path = out_base_dir / f"{base}_meta.json"

    exp_mean = write_orbit_stamp_exposure(
        fits_path=mean_path,
        science=stacked_mean,
        sci_variance=var_epoch,
        astro_wcs=stamp_wcs,
        calibration_exposure=calib_exposure,
        ra_icrs_center_deg=ref_ra,
        dec_icrs_center_deg=ref_dec,
        calib_seed_ref=calib_seed_ref,
        orbit_ast_name=str(ast_path),
        dataset_type=dataset_type,
        coadd_kind="mean",
        overlap_patches=overlap_patches,
    )
    exp_med = write_orbit_stamp_exposure(
        fits_path=med_path,
        science=stacked_med,
        sci_variance=var_epoch,
        astro_wcs=stamp_wcs,
        calibration_exposure=calib_exposure,
        ra_icrs_center_deg=ref_ra,
        dec_icrs_center_deg=ref_dec,
        calib_seed_ref=calib_seed_ref,
        orbit_ast_name=str(ast_path),
        dataset_type=dataset_type,
        coadd_kind="median",
        overlap_patches=overlap_patches,
    )
    paths["mean"], paths["median"], paths["meta"] = mean_path, med_path, meta_path

    meta = {
        "nx": nx,
        "ny": ny,
        "orbit_ast_file": str(ast_path),
        "patches": overlap_patches,
        "pix_scale_arcsec": pix_scale_arcsec,
        "ref_ra_deg": ref_ra,
        "ref_dec_deg": ref_dec,
        "stamp_wcs_header_txt": str(stamp_wcs.to_header()),
        "mean_fits": str(mean_path),
        "median_fits": str(med_path),
        "warp_dataset_type": dataset_type,
        "photo_header_keys": {
            "FZPMAG1C": (
                "AB magnitude for instFlux=1 count/s at stamp sky center on seed warp "
                "(PhotoCalib.instFluxToMagnitude(1, skyToPixel(ICRS)))."
            ),
            "FZPCALMN": (
                "Scalar PhotoCalib.calibrationMean = getLocalCalibration at stamp center "
                "(nJy per count)."
            ),
            "FZPCALER": "PhotoCalib.getCalibrationErr() at construction time.",
            "FZPID": "Butler DatasetRef identifiers for calibration warp row.",
            "FZPCADD": "'mean' or 'median' coadd (variance_plane is ddof sample var over epochs).",
            "FZPPATS": "Comma-separated patch IDs combined for this orbit stamp.",
        },
        "median_uses_variance_of_mean_epochs": True,
    }

    if output_run is not None:
        repo_abs = repo_path.expanduser().resolve()
        write_bt = Butler(str(repo_abs), writeable=True)
        if not write_bt.registry.isWriteable():
            raise RuntimeError("Butler repository registry is read-only.")

        mn, median_dt = ensure_orbit_stamp_dataset_types(
            write_bt.registry,
            warp_dataset_type_name=dataset_type,
            mean_dataset_type=orbit_stamp_mean_dataset_type,
            median_dataset_type=orbit_stamp_median_dataset_type,
        )

        stamp_data_id_kw = orbit_stamp_butler_put_data_id(calib_seed_ref)
        ref_mean = write_bt.put(
            exp_mean,
            mn,
            data_id=stamp_data_id_kw,
            run=output_run,
        )
        ref_med = write_bt.put(
            exp_med,
            median_dt,
            data_id=stamp_data_id_kw,
            run=output_run,
        )
        paths["butler_mean_ref"] = ref_mean
        paths["butler_median_ref"] = ref_med

        meta["butler"] = {
            "run": output_run,
            "mean_dataset_type": mn,
            "median_dataset_type": median_dt,
            "warp_dataset_type_used_for_dimensions": dataset_type,
            "put_data_id": _json_safe_butler_put_data_id(stamp_data_id_kw),
            "mean_uuid": str(ref_mean.id),
            "median_uuid": str(ref_med.id),
        }

        logger.info(
            "Butler.put orbit stamps → run=%r mean=%s (%s), median=%s (%s)",
            output_run,
            mn,
            ref_mean.id,
            median_dt,
            ref_med.id,
        )

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info("Wrote mean/median orbit stamp ExposureF FITS (%s)", base)
    return paths
