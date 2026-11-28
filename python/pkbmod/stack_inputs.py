"""Preparation of the ``stack_inputs`` dictionary used by the search.

A data model (FITS files or LSST exposures) first builds ``stack_inputs``
with one list entry per image. The functions here then flag unusable
pixels, drop unusable images and pack the lists into arrays, so every data
model prepares its images the same way.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np

__all__ = [
    "MAX_PIX_VALUE",
    "MIN_PIX_VALUE",
    "PER_IMAGE_KEYS",
    "VARIANCE_MASK_PLANE",
    "mask_variance",
    "pack_inputs",
]

logger = logging.getLogger(__name__)

PER_IMAGE_KEYS = (
    "datas",
    "masks",
    "variances",
    "dmjds",
    "mjds",
    "psfs",
    "fwhms",
    "im_nums",
)
"""Keys of ``stack_inputs`` that hold one entry per image."""

MAX_PIX_VALUE = 8000.0
"""Pixel values above this are flagged as unusable."""

MIN_PIX_VALUE = -10000.0
"""Pixel values below this are flagged as unusable."""

VARIANCE_MASK_PLANE = "SAT"
"""Mask plane set on pixels flagged by `mask_variance`."""


def mask_variance(
    stack_inputs: dict[str, Any],
    variance_trim: float,
    *,
    mask_plane: str = VARIANCE_MASK_PLANE,
    max_pix_value: float = MAX_PIX_VALUE,
    min_pix_value: float = MIN_PIX_VALUE,
) -> None:
    """Flag unusable pixels and drop images with no usable variance.

    Non-finite or out-of-range pixels have ``mask_plane`` set, their data
    zeroed and their variance set to NaN. Pixels whose variance exceeds
    ``variance_trim`` times the image median also have ``mask_plane`` set.
    An image whose variance is NaN everywhere is removed from every
    per-image list.

    Parameters
    ----------
    stack_inputs : `dict`
        Search inputs with one list entry per image under each of
        `PER_IMAGE_KEYS`, and the mask plane bit indices under
        ``bitmask``. Modified in place; call this before `pack_inputs`.
        The PSF entries (``psfs`` and ``fwhms``) may be absent.
    variance_trim : `float`
        Factor above the median variance beyond which a pixel is flagged.
    mask_plane : `str`, optional
        Name of the mask plane to set on flagged pixels. If the plane is
        not in ``bitmask`` no mask bit is set.
    max_pix_value : `float`, optional
        Largest usable pixel value.
    min_pix_value : `float`, optional
        Smallest usable pixel value.
    """
    datas = stack_inputs["datas"]
    variances = stack_inputs["variances"]
    masks = stack_inputs["masks"]
    im_nums = stack_inputs["im_nums"]
    bitmask = stack_inputs["bitmask"]

    if mask_plane in bitmask:
        mask_bit = np.uint32(1) << np.uint32(bitmask[mask_plane])
    else:
        logger.warning(
            "No mask plane %r in bitmask %s; flagged pixels get no mask bit",
            mask_plane,
            sorted(bitmask),
        )
        mask_bit = np.uint32(0)

    # Work backwards so removing an image does not shift those still to do.
    for idx in range(len(datas) - 1, -1, -1):
        unusable = (
            np.isinf(variances[idx])
            | ~np.isfinite(datas[idx])
            | (datas[idx] > max_pix_value)
            | (datas[idx] < min_pix_value)
        )
        masks[idx][unusable] |= mask_bit
        variances[idx][unusable] = np.nan
        datas[idx][unusable] = 0.0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
            median_variance = np.nanmedian(variances[idx])
        logger.debug("image %s median variance %s", im_nums[idx], median_variance)
        if np.isnan(median_variance):
            logger.info("Dropping image %s: no usable variance", im_nums[idx])
            if idx == 0:
                logger.warning(
                    "Dropping the reference image %s; sky coordinates of "
                    "detections still refer to it and may be inconsistent",
                    im_nums[idx],
                )
            for key in PER_IMAGE_KEYS:
                if key in stack_inputs:
                    stack_inputs[key].pop(idx)
        else:
            # NaN compares false, so pixels flagged above are not re-flagged.
            high_variance = variances[idx] > variance_trim * median_variance
            masks[idx][high_variance] |= mask_bit


def pack_inputs(stack_inputs: dict[str, Any], data_dtype: type = np.float32) -> dict[str, Any]:
    """Convert the per-image lists of ``stack_inputs`` into arrays.

    Absolute and relative times (``mjds``, ``dmjds``) are always packed as
    ``float64``. Around MJD 60000, ``float32`` only resolves times to a few
    minutes, while one second of motion is about ``1e-5`` day.

    Parameters
    ----------
    stack_inputs : `dict`
        Search inputs with one list entry per image under each of
        `PER_IMAGE_KEYS`. Modified in place. The PSF entries (``psfs`` and
        ``fwhms``) may be absent, for callers that do not need them.
    data_dtype : `type`, optional
        Floating point type for the image, variance, PSF and FWHM arrays.

    Returns
    -------
    stack_inputs : `dict`
        The same dictionary, with masks as ``uint32``, image numbers as
        ``int32``, times as ``float64`` and the image arrays as
        ``data_dtype``.
    """
    for key in ("datas", "variances", "psfs", "fwhms"):
        if key in stack_inputs:
            stack_inputs[key] = np.array(stack_inputs[key], dtype=data_dtype)
    for key in ("dmjds", "mjds"):
        if key in stack_inputs:
            stack_inputs[key] = np.array(stack_inputs[key], dtype=np.float64)
    stack_inputs["masks"] = np.array(stack_inputs["masks"], dtype=np.uint32)
    stack_inputs["im_nums"] = np.array(stack_inputs["im_nums"], dtype=np.int32)
    return stack_inputs
