"""Conversion of LSST exposures into the inputs of the search.

The search (`pkbmod.search`) and the motion stamps (`pkbmod.motion_stamps`)
work on plain arrays. The functions here build those arrays from the dataset
handles of a quantum, so the tasks share one definition of how an exposure
maps onto the search inputs.
"""

from __future__ import annotations

__all__ = [
    "evaluate_psf",
    "find_psf_exposure",
    "find_unmasked_sky_point",
    "load_plants",
    "load_stack_inputs",
    "make_detection_frame",
    "mid_exposure_mjd",
    "plain_data_id",
]

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from lsst.daf.base import DateTime
from lsst.geom import Box2D, Point2D
from lsst.meas.algorithms.installGaussianPsf import FwhmPerSigma
from lsst.utils.logging import getLogger

from ..plants import empty_plants, merge_injection_catalogs, sso_catalog_to_plants

_LOG = getLogger(__name__)

UNUSABLE_MASK_PLANES = ("BAD", "NO_DATA", "SUSPECT", "EDGE")
"""Mask planes a pixel must not have set for a PSF to be evaluated there."""


def _visit(handle: Any) -> int:
    """Return the visit of a dataset handle."""
    return int(handle.dataId["visit"])


def plain_data_id(data_id: Any) -> dict[str, Any]:
    """Return a data ID as a dictionary of plain Python values.

    Parameters
    ----------
    data_id : `lsst.daf.butler.DataCoordinate`, `dict` or `None`
        Data ID to convert.

    Returns
    -------
    values : `dict`
        The required dimension values, with any value that is not a
        string, number or `None` converted to a string.
    """
    if data_id is None:
        return {}
    mapping = getattr(data_id, "required", data_id)
    return {
        str(key): value if isinstance(value, (str, int, float, bool)) or value is None else str(value)
        for key, value in mapping.items()
    }


def find_unmasked_sky_point(exposure: Any) -> Any:
    """Find the sky position of the usable pixel nearest the image centre.

    Parameters
    ----------
    exposure : `lsst.afw.image.Exposure`
        Image to search; pixels with any of `UNUSABLE_MASK_PLANES` set are
        not usable.

    Returns
    -------
    sky_point : `lsst.geom.SpherePoint` or `None`
        Position of the pixel, or `None` if the image has no usable pixel.
    """
    mask = exposure.mask
    planes = mask.getMaskPlaneDict()
    unusable = mask.getPlaneBitMask([plane for plane in UNUSABLE_MASK_PLANES if plane in planes])
    rows, columns = np.nonzero((mask.array & unusable) == 0)
    if rows.size == 0:
        return None
    centre_row = 0.5 * (mask.array.shape[0] - 1)
    centre_column = 0.5 * (mask.array.shape[1] - 1)
    nearest = np.argmin((columns - centre_column) ** 2 + (rows - centre_row) ** 2)
    pixel = Point2D(float(columns[nearest]) + exposure.getX0(), float(rows[nearest]) + exposure.getY0())
    return exposure.getWcs().pixelToSky(pixel)


def evaluate_psf(psf: Any, wcs: Any, sky_point: Any) -> tuple[np.ndarray, float]:
    """Evaluate a PSF model at a sky position.

    Parameters
    ----------
    psf : `lsst.afw.detection.Psf`
        PSF model.
    wcs : `lsst.afw.geom.SkyWcs`
        WCS of the image the PSF model belongs to.
    sky_point : `lsst.geom.SpherePoint`
        Position at which to evaluate the model.

    Returns
    -------
    kernel : `numpy.ndarray`
        Image of the PSF, centred in the array.
    fwhm : `float`
        Full width at half maximum of the PSF, in pixels.
    """
    pixel = wcs.skyToPixel(sky_point)
    fwhm = psf.computeShape(pixel).getDeterminantRadius() * FwhmPerSigma
    return psf.computeKernelImage(pixel).array, float(fwhm)


def find_psf_exposure(psf_exposures: Iterable[Any], sky_point: Any) -> tuple[Any, Any] | None:
    """Find the exposure that covers a sky position and has a PSF model.

    Only the ``wcs``, ``bbox`` and ``psf`` components are read.

    Parameters
    ----------
    psf_exposures : `~collections.abc.Iterable`
        Handles of the candidate exposures, usually the detectors of one
        visit.
    sky_point : `lsst.geom.SpherePoint`
        Position that must lie on the exposure.

    Returns
    -------
    result : `tuple` or `None`
        The PSF model (`lsst.afw.detection.Psf`) and WCS
        (`lsst.afw.geom.SkyWcs`) of the first exposure that covers the
        position, or `None` if there is none.
    """
    for handle in psf_exposures:
        wcs = handle.get(component="wcs")
        if wcs is None:
            continue
        bbox = Box2D(handle.get(component="bbox"))
        if not bbox.contains(wcs.skyToPixel(sky_point)):
            continue
        psf = handle.get(component="psf")
        if psf is not None:
            return psf, wcs
    return None


def mid_exposure_mjd(exposure: Any) -> float:
    """Return the MJD the search uses as the time of an exposure.

    Parameters
    ----------
    exposure : `lsst.afw.image.Exposure`
        Exposure with visit information.

    Returns
    -------
    mjd : `float`
        Date of the visit information plus half the exposure time.
    """
    visit_info = exposure.getInfo().getVisitInfo()
    start = visit_info.getDate().get(DateTime.MJD)
    return float(start + 0.5 * visit_info.getExposureTime() / 86400.0)


def _sky_wcs_to_astropy(sky_wcs: Any) -> WCS | None:
    """Return a FITS approximation of an LSST WCS, or `None` on failure."""
    try:
        metadata = sky_wcs.getFitsMetadata(precise=False)
        header = fits.Header()
        for name in metadata.names():
            header[name] = metadata.get(name)
        return WCS(header)
    except Exception as exc:
        _LOG.warning("Could not build an Astropy WCS from the LSST WCS: %s", exc)
        return None


def make_detection_frame(exposure: Any, data_id: Any = None, dataset_type: str = "") -> dict[str, Any]:
    """Describe the pixel frame of an exposure for `pkbmod.detection_frame`.

    Parameters
    ----------
    exposure : `lsst.afw.image.Exposure`
        Reference exposure; detections are reported in the pixel frame of
        its image array.
    data_id : `~collections.abc.Mapping` or `None`, optional
        Data ID of the exposure, recorded for provenance.
    dataset_type : `str`, optional
        Dataset type name of the exposure, recorded for provenance.

    Returns
    -------
    frame : `dict`
        Frame with the LSST WCS, a FITS approximation of it and the origin
        of the image array in parent pixel coordinates.
    """
    sky_wcs = exposure.getWcs()
    frame: dict[str, Any] = {
        "source": "lsst_butler",
        "dataset_type": dataset_type,
        "reference_data_id": plain_data_id(data_id),
        "parent_origin_xy": (float(exposure.getX0()), float(exposure.getY0())),
        "lsst_sky_wcs": sky_wcs,
        "wcs_astropy": _sky_wcs_to_astropy(sky_wcs),
    }
    if frame["wcs_astropy"] is not None:
        frame["fits_header_text"] = str(frame["wcs_astropy"].to_header())
    return frame


def load_plants(injection_catalogs: Iterable[Any], visit: int, exposure: Any) -> Table:
    """Build the plant table of the search from the injection catalogs.

    Parameters
    ----------
    injection_catalogs : `~collections.abc.Iterable`
        Handles of ``sso_injection_catalog`` tables. Only those of ``visit``
        are read.
    visit : `int`
        Visit of the reference exposure. The catalogs give positions at the
        epoch of their visit, so only this visit applies.
    exposure : `lsst.afw.image.Exposure`
        Reference exposure, giving the pixel frame of the plants.

    Returns
    -------
    plants : `astropy.table.Table`
        Injected sources that fall on the reference exposure, with pixel
        positions and rates in pixels per day.

    Raises
    ------
    ValueError
        Raised if there is no injection catalog for ``visit``.
    """
    handles = [handle for handle in injection_catalogs if _visit(handle) == visit]
    if not handles:
        raise ValueError(f"No injection catalog for reference visit {visit}")
    catalog = merge_injection_catalogs(handle.get() for handle in handles)
    _LOG.info("Read %d injected sources of visit %d from %d catalogs", len(catalog), visit, len(handles))
    bbox = exposure.getBBox()
    return sso_catalog_to_plants(
        catalog,
        wcs=exposure.getWcs(),
        xy0=(exposure.getX0(), exposure.getY0()),
        bbox_width=bbox.getWidth(),
        bbox_height=bbox.getHeight(),
    )


def load_stack_inputs(
    warps: Sequence[Any],
    *,
    psf_exposures: Iterable[Any] | None = None,
    injection_catalogs: Iterable[Any] | None = None,
    dtype: type = np.float32,
    with_psfs: bool = True,
    dataset_type: str = "",
) -> dict[str, Any]:
    """Read exposures into the ``stack_inputs`` dictionary of the search.

    Images are ordered by visit. An image without a usable pixel is
    skipped. The first image kept is the reference: times are relative to
    it and it defines the pixel frame of detections and plants.

    Parameters
    ----------
    warps : `~collections.abc.Sequence`
        Handles of the images to search, one per visit, all on the same
        pixel grid. Each must have a ``visit`` in its data ID.
    psf_exposures : `~collections.abc.Iterable` or `None`, optional
        Handles of exposures to take PSF models from, with ``visit`` in
        their data IDs. The model of a visit comes from the exposure that
        covers the usable pixel nearest the image centre. An image with no
        such exposure uses its own PSF model.
    injection_catalogs : `~collections.abc.Iterable` or `None`, optional
        Handles of ``sso_injection_catalog`` tables, with ``visit`` in
        their data IDs. If `None` the plant table is empty.
    dtype : `type`, optional
        Floating point type of the image and variance arrays.
    with_psfs : `bool`, optional
        If `False` no PSF model is evaluated and the result has no ``psfs``
        or ``fwhms`` entries.
    dataset_type : `str`, optional
        Dataset type name of ``warps``, recorded for provenance.

    Returns
    -------
    stack_inputs : `dict`
        Inputs for `pkbmod.stack_inputs.mask_variance`, with one list entry
        per image under each per-image key.

    Raises
    ------
    ValueError
        Raised if injection catalogs are given but none is for the
        reference visit, or if no PSF model is available for an image.
    """
    psf_handles: dict[int, list[Any]] = defaultdict(list)
    for handle in psf_exposures or ():
        psf_handles[_visit(handle)].append(handle)

    stack_inputs: dict[str, Any] = {key: [] for key in ("datas", "masks", "variances", "dmjds", "mjds")}
    if with_psfs:
        stack_inputs.update(psfs=[], fwhms=[])
    stack_inputs.update(im_nums=[], plants=empty_plants(), bitmask={}, detection_frame=None)

    reference_mjd = None
    for handle in sorted(warps, key=_visit):
        visit = _visit(handle)
        exposure = handle.get()
        sky_point = find_unmasked_sky_point(exposure)
        if sky_point is None:
            _LOG.warning("Skipping visit %d: the image has no usable pixel", visit)
            continue

        if with_psfs:
            found = find_psf_exposure(psf_handles.get(visit, ()), sky_point)
            if found is None:
                _LOG.verbose("Visit %d: using the PSF model of the image itself", visit)
                if exposure.getPsf() is None:
                    raise ValueError(f"No PSF model for visit {visit}")
                found = (exposure.getPsf(), exposure.getWcs())
            kernel, fwhm = evaluate_psf(*found, sky_point)
            stack_inputs["psfs"].append(kernel)
            stack_inputs["fwhms"].append(fwhm)

        mjd = mid_exposure_mjd(exposure)
        if reference_mjd is None:
            reference_mjd = mjd
            stack_inputs["bitmask"] = {
                name: int(bit) for name, bit in exposure.mask.getMaskPlaneDict().items()
            }
            stack_inputs["detection_frame"] = make_detection_frame(exposure, handle.dataId, dataset_type)
            if injection_catalogs is not None:
                stack_inputs["plants"] = load_plants(injection_catalogs, visit, exposure)

        stack_inputs["datas"].append(np.asarray(exposure.image.array, dtype=dtype))
        stack_inputs["variances"].append(np.asarray(exposure.variance.array, dtype=dtype))
        stack_inputs["masks"].append(np.asarray(exposure.mask.array, dtype=np.uint32))
        stack_inputs["dmjds"].append(mjd - reference_mjd)
        stack_inputs["mjds"].append(mjd)
        stack_inputs["im_nums"].append(visit)

    return stack_inputs
