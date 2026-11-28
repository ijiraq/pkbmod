"""Synthetic LSST exposures and injection catalogs for the task tests.

The images are those of `synthetic.make_stack_inputs`, wrapped as the
datasets the tasks read: warps on a patch pixel grid, detector images that
carry the PSF models, and per-detector injection catalogs.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table

import lsst.afw.image as afwImage
from lsst.afw.detection import GaussianPsf
from lsst.afw.geom import makeCdMatrix, makeSkyWcs
from lsst.daf.base import DateTime
from lsst.geom import Box2I, Extent2I, Point2D, Point2I, SpherePoint, arcseconds, degrees
from lsst.pipe.base import InMemoryDatasetHandle

from synthetic import (
    DMJDS,
    EXPOSURE_TIME,
    FWHM,
    MJD0,
    PIXEL_SCALE,
    PLANT_RATES,
    PLANT_XY,
    SKY_ORIGIN,
    make_stack_inputs,
)

__all__ = [
    "DETECTORS",
    "MASK_PLANES",
    "PATCH_DATA_ID",
    "PATCH_ORIGIN",
    "WARP_FWHM",
    "make_detector_exposure",
    "make_handles",
    "make_injection_catalogs",
    "make_patch_wcs",
    "make_warp",
    "make_warps",
]

PATCH_ORIGIN = (12000, 8000)
"""Parent pixel coordinates of the first pixel of the warps."""

PATCH_DATA_ID = {
    "instrument": "HSC",
    "skymap": "nh",
    "tract": 0,
    "patch": 42,
    "band": "r",
    "day_obs": 20240801,
}
"""Data ID of the patch quantum."""

DETECTORS = (4, 5)
"""Detectors with images; only the second one covers the patch."""

WARP_FWHM = 6.0
"""FWHM of the PSF model attached to the warps, in pixels; deliberately
unlike the detector PSF model (`synthetic.FWHM`), which the images follow.
"""

MASK_PLANES = ("BAD", "SAT", "INTRP", "EDGE", "DETECTED", "NO_DATA")
"""Mask planes used by these tests; all are afw defaults."""

SIGMA_PER_FWHM = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def make_patch_wcs():
    """Return the WCS shared by the warps, with north up and east left."""
    return makeSkyWcs(
        crpix=Point2D(PATCH_ORIGIN[0] + 48.0, PATCH_ORIGIN[1] + 48.0),
        crval=SpherePoint(SKY_ORIGIN[0], SKY_ORIGIN[1], degrees),
        cdMatrix=makeCdMatrix(scale=PIXEL_SCALE * arcseconds),
    )


def _visit_info(mjd_mid: float):
    """Return visit information for an exposure centred on ``mjd_mid``.

    The tasks add half the exposure time to the recorded date, so the
    recorded date is that of the start of the exposure.
    """
    start = mjd_mid - 0.5 * EXPOSURE_TIME / 86400.0
    return afwImage.VisitInfo(exposureTime=EXPOSURE_TIME, date=DateTime(start, DateTime.MJD, DateTime.TAI))


def make_warp(data, variance, mask, mjd_mid, *, psf_fwhm=WARP_FWHM):
    """Return a warp holding the given arrays.

    Parameters
    ----------
    data, variance, mask : `numpy.ndarray`
        Image, variance and mask planes.
    mjd_mid : `float`
        MJD of the middle of the exposure.
    psf_fwhm : `float` or `None`, optional
        FWHM of the attached PSF model in pixels, or `None` for no model.

    Returns
    -------
    exposure : `lsst.afw.image.ExposureF`
        The warp.
    """
    height, width = data.shape
    exposure = afwImage.ExposureF(Box2I(Point2I(*PATCH_ORIGIN), Extent2I(width, height)))
    exposure.image.array[:] = data
    exposure.variance.array[:] = variance
    exposure.mask.array[:] = mask
    exposure.setWcs(make_patch_wcs())
    exposure.getInfo().setVisitInfo(_visit_info(mjd_mid))
    if psf_fwhm is not None:
        exposure.setPsf(GaussianPsf(15, 15, psf_fwhm * SIGMA_PER_FWHM))
    return exposure


def make_warps(stack_inputs=None, **kwargs):
    """Return one warp per image of ``stack_inputs``, keyed by visit.

    Parameters
    ----------
    stack_inputs : `dict` or `None`, optional
        Packed search inputs; by default those of
        `synthetic.make_stack_inputs` with the ``DETECTED`` plane set
        everywhere, since the search only uses pixels with a non-zero mask.
    **kwargs
        Passed to `make_warp`.

    Returns
    -------
    warps : `dict` [`int`, `lsst.afw.image.ExposureF`]
        The warps.
    """
    if stack_inputs is None:
        stack_inputs = make_stack_inputs()
        stack_inputs["masks"] |= np.uint32(afwImage.Mask.getPlaneBitMask("DETECTED"))
    return {
        int(visit): make_warp(
            stack_inputs["datas"][idx],
            stack_inputs["variances"][idx],
            stack_inputs["masks"][idx],
            # Not the packed "mjds", which are single precision.
            MJD0 + DMJDS[idx],
            **kwargs,
        )
        for idx, visit in enumerate(stack_inputs["im_nums"])
    }


def make_detector_exposure(detector: int):
    """Return a detector image that carries a PSF model and a WCS.

    Parameters
    ----------
    detector : `int`
        The second of `DETECTORS` covers the patch; any other is placed
        beside it.

    Returns
    -------
    exposure : `lsst.afw.image.ExposureF`
        Image with empty pixels and a PSF model of FWHM `synthetic.FWHM`.
    """
    exposure = afwImage.ExposureF(Box2I(Point2I(0, 0), Extent2I(200, 300)))
    # The patch centre is at detector pixel (100, 150), or 400 pixels off
    # the detector.
    offset = 0.0 if detector == DETECTORS[1] else 400.0
    exposure.setWcs(
        makeSkyWcs(
            crpix=Point2D(100.0 + offset, 150.0),
            crval=make_patch_wcs().pixelToSky(Point2D(PATCH_ORIGIN[0] + 48.0, PATCH_ORIGIN[1] + 48.0)),
            cdMatrix=makeCdMatrix(scale=PIXEL_SCALE * arcseconds, orientation=30.0 * degrees),
        )
    )
    exposure.setPsf(GaussianPsf(15, 15, FWHM * SIGMA_PER_FWHM))
    return exposure


def make_injection_catalogs(visits):
    """Return injection catalogs for each visit and detector.

    The sources of `synthetic.PLANT_XY` are in the catalog of the detector
    that covers the patch, at the position they have at each visit. The
    second source is repeated in the catalog of the other detector, which
    also lists a source far from the patch.

    Parameters
    ----------
    visits : `~collections.abc.Iterable` [`int`]
        Visits, in the order of `synthetic.DMJDS`.

    Returns
    -------
    catalogs : `dict` [`tuple`, `astropy.table.Table`]
        Catalogs keyed by ``(visit, detector)``.
    """
    wcs = make_patch_wcs()
    # East is to the left, so RA decreases with x.
    dra = -PLANT_RATES[:, 0] * PIXEL_SCALE / 24.0
    ddec = PLANT_RATES[:, 1] * PIXEL_SCALE / 24.0
    catalogs = {}
    for visit, dmjd in zip(visits, DMJDS):
        xy = PLANT_XY + PLANT_RATES * dmjd
        sky = [wcs.pixelToSky(Point2D(x + PATCH_ORIGIN[0], y + PATCH_ORIGIN[1])) for x, y in xy]
        on_patch = Table(
            {
                "injection_id": np.arange(1, len(xy) + 1, dtype=np.int64),
                "ra": [point.getRa().asDegrees() for point in sky],
                "dec": [point.getDec().asDegrees() for point in sky],
                "dra": dra,
                "ddec": ddec,
                "mag": np.full(len(xy), 24.0),
            }
        )
        beside_patch = on_patch[[1, 1]]
        beside_patch["injection_id"][1] = 99
        beside_patch["ra"][1] += 0.5
        catalogs[(int(visit), DETECTORS[0])] = beside_patch
        catalogs[(int(visit), DETECTORS[1])] = on_patch
    return catalogs


def make_handles(datasets, storage_class=None):
    """Wrap in-memory datasets as the handles a task's ``run`` expects.

    Parameters
    ----------
    datasets : `dict`
        Datasets keyed by visit, or by ``(visit, detector)``.
    storage_class : `str` or `None`, optional
        Storage class of the datasets, needed to read components.

    Returns
    -------
    handles : `list` [`lsst.pipe.base.InMemoryDatasetHandle`]
        Handles with the key as data ID, in reverse key order so callers
        cannot rely on the order.
    """
    handles = []
    for key in sorted(datasets, reverse=True):
        if isinstance(key, tuple):
            data_id = {"instrument": "HSC", "visit": key[0], "detector": key[1]}
        else:
            data_id = {"instrument": "HSC", "visit": key}
        handles.append(InMemoryDatasetHandle(datasets[key], storageClass=storage_class, dataId=data_id))
    return handles
