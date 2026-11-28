"""Synthetic shift-and-stack inputs shared by the pkbmod tests.

The images are small Gaussian-noise frames holding a few point sources that
move linearly, so the truth (position and rate) is known analytically.
"""

from __future__ import annotations

import numpy as np
from astropy.table import Table

__all__ = [
    "BAD_FLAGS",
    "BITMASK",
    "DMJDS",
    "FWHM",
    "IMAGE_SHAPE",
    "PLANT_FLUX",
    "PLANT_RATES",
    "PLANT_XY",
    "gaussian_psf",
    "make_plants",
    "make_stack_inputs",
    "make_stack_params",
]

IMAGE_SHAPE = (96, 96)
"""Image shape as (ny, nx) pixels."""

FWHM = 4.0
"""PSF full width at half maximum in pixels."""

DMJDS = np.linspace(0.0, 0.15, 10)
"""Epoch offsets from the first image in days."""

PLANT_XY = np.array([[60.0, 40.0], [30.0, 70.0], [70.0, 75.0]])
"""Plant positions (x, y) on the first image in pixels."""

PLANT_RATES = np.array([[-150.0, 40.0], [-160.0, 45.0], [-140.0, 36.0]])
"""Plant rates of motion (x, y) in pixels per day."""

PLANT_FLUX = 60.0
"""Total flux of each plant in image counts."""

GAIN = 10.0
"""Counts per unit variance for the source shot-noise term."""

BITMASK = {
    "BAD": 0,
    "SAT": 1,
    "INTRP": 2,
    "EDGE": 4,
    "DETECTED": 5,
    "NO_DATA": 8,
    "STREAK": 10,
    "BRIGHT_OBJECT": 11,
    "UNMASKEDNAN": 16,
}
"""Mask plane name to bit index, as read from an LSST mask."""

BAD_FLAGS = ["BAD", "BRIGHT_OBJECT", "INTRP", "NO_DATA", "STREAK", "UNMASKEDNAN", "SAT"]
"""Mask planes treated as bad by the search."""

_FWHM_PER_SIGMA = 2.3548200450309493


def gaussian_psf(size: int = 15, fwhm: float = FWHM) -> np.ndarray:
    """Return a unit-sum Gaussian PSF image centred on its middle pixel.

    Parameters
    ----------
    size : `int`
        Width and height of the image in pixels (odd).
    fwhm : `float`
        Full width at half maximum in pixels.

    Returns
    -------
    psf : `numpy.ndarray`
        The PSF image, shape ``(size, size)``.
    """
    sigma = fwhm / _FWHM_PER_SIGMA
    y, x = np.mgrid[:size, :size]
    centre = size // 2
    psf = np.exp(-((x - centre) ** 2 + (y - centre) ** 2) / (2.0 * sigma**2))
    return psf / psf.sum()


def make_plants() -> Table:
    """Return the plant table in the layout the search expects.

    Returns
    -------
    plants : `astropy.table.Table`
        One row per planted source.
    """
    n = len(PLANT_XY)
    return Table(
        {
            "plant_id": np.arange(1, n + 1, dtype=np.int64),
            "ra": np.zeros(n),
            "dec": np.zeros(n),
            "x0": PLANT_XY[:, 0].copy(),
            "y0": PLANT_XY[:, 1].copy(),
            "rate_x": PLANT_RATES[:, 0].copy(),
            "rate_y": PLANT_RATES[:, 1].copy(),
            "mag": np.full(n, 22.0),
        }
    )


def make_stack_inputs(
    seed: int = 12345,
    flux: float = PLANT_FLUX,
    dtype: type = np.float32,
    packed: bool = True,
) -> dict:
    """Build a ``stack_inputs`` dictionary of moving point sources.

    Parameters
    ----------
    seed : `int`
        Seed for the noise realisation.
    flux : `float`
        Total flux of each planted source; zero gives pure noise.
    dtype : `type`
        Floating point type of the image arrays.
    packed : `bool`
        Return per-image values as arrays (`True`) or as lists with one
        entry per image (`False`), the form the data models build first.

    Returns
    -------
    stack_inputs : `dict`
        Values keyed as the search expects: ``datas``, ``masks``,
        ``variances``, ``psfs``, ``dmjds``, ``mjds``, ``fwhms``, ``im_nums``,
        ``plants``, ``bitmask`` and ``detection_frame``. Mask values are
        zero everywhere.
    """
    rng = np.random.default_rng(seed)
    ny, nx = IMAGE_SHAPE
    n_im = len(DMJDS)
    sigma = FWHM / _FWHM_PER_SIGMA
    y, x = np.mgrid[:ny, :nx]

    model = np.zeros((n_im, ny, nx))
    for (x0, y0), (rate_x, rate_y) in zip(PLANT_XY, PLANT_RATES):
        for idx, dmjd in enumerate(DMJDS):
            xc = x0 + rate_x * dmjd
            yc = y0 + rate_y * dmjd
            profile = np.exp(-((x - xc) ** 2 + (y - yc) ** 2) / (2.0 * sigma**2))
            model[idx] += flux * profile / (2.0 * np.pi * sigma**2)
    # Unit sky variance plus source shot noise, as in a real exposure.
    variances = 1.0 + model / GAIN
    datas = model + rng.normal(0.0, 1.0, size=model.shape) * np.sqrt(variances)

    psf = gaussian_psf()
    stack_inputs = {
        "datas": datas.astype(dtype),
        "masks": np.zeros((n_im, ny, nx), dtype=np.uint32),
        "variances": variances.astype(dtype),
        "psfs": np.array([psf] * n_im, dtype=dtype),
        "dmjds": DMJDS.astype(dtype),
        "mjds": (60000.0 + DMJDS).astype(dtype),
        "fwhms": np.full(n_im, FWHM, dtype=dtype),
        "im_nums": np.arange(100, 100 + n_im, dtype=np.int32),
    }
    if not packed:
        stack_inputs = {key: list(value) for key, value in stack_inputs.items()}
    stack_inputs["plants"] = make_plants()
    stack_inputs["bitmask"] = dict(BITMASK)
    stack_inputs["detection_frame"] = None
    return stack_inputs


def make_stack_params() -> dict:
    """Return search parameters for the synthetic images.

    Returns
    -------
    stack_params : `dict`
        Parameters accepted by the search ``run`` function. These are the
        pipeline defaults except for ``use_negative_well``, which is off
        because the image set is too short to build a useful trail.
    """
    return {
        "params_filename": "",
        "badflags": list(BAD_FLAGS),
        "dist_lim": 5.0,
        "dist_lim_x": 4,
        "dist_lim_y": 6,
        "dist_max": 4.0,
        "dist_rate_max": 60.0,
        "kernel_width": 14,
        "min_samp": 2,
        "min_snr": 4.5,
        "n_keep": 4,
        "peak_offset_max": 4.0,
        "rate_fwhm_grid_step": 0.4,
        "trim_snr": 5.5,
        "use_gaussian_kernel": False,
        "use_negative_well": False,
        "variance_trim": 1.3,
        "sat_dilate_pixels": 2,
    }
