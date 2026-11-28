"""Synthetic shift-and-stack inputs shared by the pkbmod tests.

The images are small Gaussian-noise frames holding a few point sources that
move linearly, so the truth (position and rate) is known analytically.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

__all__ = [
    "BAD_FLAGS",
    "BITMASK",
    "DMJDS",
    "EXPOSURE_TIME",
    "FIRST_VISIT",
    "FWHM",
    "IMAGE_SHAPE",
    "MJD0",
    "PIXEL_SCALE",
    "PLANT_FLUX",
    "PLANT_RATES",
    "PLANT_XY",
    "SKY_ORIGIN",
    "gaussian_psf",
    "make_fits_wcs",
    "make_plants",
    "make_stack_inputs",
    "make_stack_params",
    "write_fits_tree",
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

GAIN = 30.0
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

FIRST_VISIT = 300100
"""Visit number of the first image; later images count up from it."""

MJD0 = 60000.0
"""Mid-exposure MJD of the first image."""

EXPOSURE_TIME = 30.0
"""Exposure time of every image in seconds."""

PIXEL_SCALE = 0.17
"""Pixel scale in arcseconds."""

SKY_ORIGIN = (10.0, 0.0)
"""Right ascension and declination of the image centre in degrees."""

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
        # Times stay float64: float32 loses minutes of absolute MJD precision.
        "dmjds": DMJDS.astype(np.float64),
        "mjds": (MJD0 + DMJDS).astype(np.float64),
        "fwhms": np.full(n_im, FWHM, dtype=dtype),
        "im_nums": np.arange(FIRST_VISIT, FIRST_VISIT + n_im, dtype=np.int32),
    }
    if not packed:
        stack_inputs = {key: list(value) for key, value in stack_inputs.items()}
    stack_inputs["plants"] = make_plants()
    stack_inputs["bitmask"] = dict(BITMASK)
    stack_inputs["detection_frame"] = None
    return stack_inputs


def make_fits_wcs() -> WCS:
    """Return the tangent-plane WCS of the synthetic images.

    Returns
    -------
    wcs : `astropy.wcs.WCS`
        North up, east left, `PIXEL_SCALE` arcseconds per pixel, with
        `SKY_ORIGIN` at the centre of the image.
    """
    ny, nx = IMAGE_SHAPE
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = list(SKY_ORIGIN)
    wcs.wcs.crpix = [nx / 2.0 + 0.5, ny / 2.0 + 0.5]
    wcs.wcs.cdelt = [-PIXEL_SCALE / 3600.0, PIXEL_SCALE / 3600.0]
    return wcs


def write_fits_tree(
    base_dir: Path,
    stack_inputs: dict,
    *,
    collections: str = "DIFFS",
    day_obs: int = 20240801,
    chip: int = 7,
    dataset_type: str = "diff_directWarp",
    with_plants: bool = True,
) -> Path:
    """Write synthetic images in the layout the FITS data model reads.

    Parameters
    ----------
    base_dir : `pathlib.Path`
        Root of the directory tree to create.
    stack_inputs : `dict`
        Packed inputs from `make_stack_inputs`.
    collections, day_obs, chip : `str` or `int`
        Directory levels below ``base_dir``.
    dataset_type : `str`
        Prefix of the image file names.
    with_plants : `bool`
        Write the plant list of the first visit.

    Returns
    -------
    path : `pathlib.Path`
        Directory holding the files.
    """
    path = Path(base_dir) / collections / str(day_obs) / str(chip)
    path.mkdir(parents=True)
    wcs = make_fits_wcs()
    image_header = wcs.to_header()
    mask_header = fits.Header()
    for name, bit in stack_inputs["bitmask"].items():
        # Long plane names need the HIERARCH convention, as LSST writes them.
        mask_header[f"HIERARCH MP_{name}"] = bit

    half_exposure = EXPOSURE_TIME / 2.0 / 86400.0
    rows = []
    for idx, visit in enumerate(stack_inputs["im_nums"]):
        stem = f"{dataset_type}_{visit}_{chip}"
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                fits.ImageHDU(stack_inputs["datas"][idx], header=image_header, name="IMAGE"),
                fits.ImageHDU(stack_inputs["masks"][idx].astype(np.int32), header=mask_header, name="MASK"),
                fits.ImageHDU(stack_inputs["variances"][idx], name="VARIANCE"),
            ]
        ).writeto(path / f"{stem}.fits")
        fits.PrimaryHDU(stack_inputs["psfs"][idx]).writeto(path / f"{stem}.psf.fits")
        # The properties file gives the start of each exposure.
        rows.append((int(visit), repr(float(MJD0 + DMJDS[idx] - half_exposure)), FWHM, EXPOSURE_TIME))
    with open(path / f"properties_{chip}.txt", "w") as han:
        han.write("# visit mjd fwhm exposure_time\n")
        for row in rows:
            han.write(" ".join(str(value) for value in row) + "\n")

    if with_plants:
        # Sky position now and one hour later gives the rate in arcsec/hour.
        ra0, dec0 = wcs.all_pix2world(PLANT_XY[:, 0], PLANT_XY[:, 1], 0)
        later = PLANT_XY + PLANT_RATES / 24.0
        ra1, dec1 = wcs.all_pix2world(later[:, 0], later[:, 1], 0)
        plants = Table(
            {
                "index": np.arange(1, len(PLANT_XY) + 1),
                "ra": ra0,
                "dec": dec0,
                "rate_ra": (ra1 - ra0) * 3600.0,
                "rate_dec": (dec1 - dec0) * 3600.0,
                "mag": np.full(len(PLANT_XY), 22.0),
            }
        )
        stem = f"{dataset_type}_{stack_inputs['im_nums'][0]}_{chip}"
        plants.write(path / f"{stem}.plantList", format="ascii.commented_header")
    return path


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
