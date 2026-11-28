"""Load shift-and-stack inputs from FITS files on a filesystem.

The images are LSST exposure FITS files (image, mask and variance in HDUs
1 to 3) laid out as::

    BASE_DIR/COLLECTIONS/DAY_OBS/CHIP/DATASETTYPE_VISIT_CHIP.fits
    BASE_DIR/COLLECTIONS/DAY_OBS/CHIP/DATASETTYPE_VISIT_CHIP.psf.fits
    BASE_DIR/COLLECTIONS/DAY_OBS/CHIP/DATASETTYPE_VISIT_CHIP.plantList
    BASE_DIR/COLLECTIONS/DAY_OBS/CHIP/properties_CHIP.txt

No LSST software is needed to read them.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
from astropy.wcs import WCS

from . import stack_inputs as stack_inputs_utils

__all__ = ["ExtractedDataModel"]

logger = logging.getLogger(__name__)

_VISIT_RE = re.compile("_([0-9]{6})_")


class ExtractedDataModel:
    """Search inputs read from exposure FITS files in a directory tree.

    Parameters
    ----------
    base_dir : `str` or `pathlib.Path`
        Root directory of the data tree.
    collections : `str`
        Sub-directory of ``base_dir`` holding the images to stack.
    day_obs : `int` or `str`
        Observing day, the next directory level.
    chip : `int` or `str`
        Detector or patch identifier, the last directory level and the
        suffix of each file name.
    dataset_type : `str`
        Prefix of the image file names.
    bitmask_filename : `str`, optional
        File of ``NAME: bit`` lines giving the mask plane bit indices. By
        default they are read from the ``MP_*`` keywords of the mask HDU.
    data_dtype : `type`, optional
        Floating point type for the image arrays.
    """

    IMAGE_EXT = 1
    MASK_EXT = 2
    VARIANCE_EXT = 3
    PSF_EXT = 0
    MASK_PREFIX = "MP_"

    def __init__(
        self,
        base_dir,
        collections,
        day_obs,
        chip,
        dataset_type,
        bitmask_filename=None,
        data_dtype=np.float32,
    ):
        self.base_dir = Path(base_dir)
        self.collections = str(collections)
        self.day_obs = str(day_obs)
        self.chip = str(chip)
        self.dataset_type = dataset_type
        self.properties_dataset_type = "properties"
        self.bitmask_filename = bitmask_filename
        self.data_dtype = data_dtype
        self._warps = None
        self._psfs = None
        self._properties = None
        self._ref_wcs = None
        self._bitmask = None
        self._plants = None
        self._stack_inputs = None

    @property
    def path(self) -> Path:
        """Directory holding the files for this chip (`pathlib.Path`)."""
        return self.base_dir / self.collections / self.day_obs / self.chip

    def _open_by_visit(self, suffix: str) -> dict[int, fits.HDUList]:
        """Open the files with the given suffix, keyed and sorted by visit."""
        pattern = f"{self.dataset_type}_??????_{self.chip}{suffix}"
        filenames = sorted(self.path.glob(pattern))
        if not filenames:
            raise FileNotFoundError(f"No files match {self.path / pattern}")
        return {int(_VISIT_RE.search(name.name).group(1)): fits.open(name) for name in filenames}

    @property
    def warps(self) -> dict[int, fits.HDUList]:
        """Open image files keyed by visit number (`dict`)."""
        if self._warps is None:
            self._warps = self._open_by_visit(".fits")
            logger.info("Found %d images in %s", len(self._warps), self.path)
        return self._warps

    @property
    def psfs(self) -> dict[int, fits.HDUList]:
        """Open PSF image files keyed by visit number (`dict`)."""
        if self._psfs is None:
            self._psfs = self._open_by_visit(".psf.fits")
            logger.info("Found %d PSFs in %s", len(self._psfs), self.path)
        return self._psfs

    @property
    def ref_visit(self) -> int:
        """Visit number of the reference image, the first one (`int`)."""
        return next(iter(self.warps))

    @property
    def ref_header(self) -> fits.Header:
        """Image header of the reference visit (`astropy.io.fits.Header`)."""
        return self.warps[self.ref_visit][self.IMAGE_EXT].header

    @property
    def ref_wcs(self) -> WCS:
        """WCS of the reference visit (`astropy.wcs.WCS`)."""
        if self._ref_wcs is None:
            self._ref_wcs = WCS(self.ref_header)
        return self._ref_wcs

    @property
    def bitmask(self) -> dict[str, int]:
        """Mask plane name to bit index (`dict`)."""
        if self._bitmask is not None:
            return self._bitmask
        if self.bitmask_filename is not None:
            logger.debug("Reading mask planes from %s", self.bitmask_filename)
            self._bitmask = {}
            with open(self.bitmask_filename) as han:
                for line in han:
                    if line.startswith("#") or not line.strip():
                        continue
                    key, value = line.split(": ")
                    self._bitmask[key] = int(float(value))
        else:
            logger.debug("Reading mask planes from the header of visit %s", self.ref_visit)
            header = self.warps[self.ref_visit][self.MASK_EXT].header
            planes = header[f"{self.MASK_PREFIX}*"]
            self._bitmask = {key.removeprefix(self.MASK_PREFIX): int(planes[key]) for key in planes}
        logger.debug("Mask planes: %s", self._bitmask)
        return self._bitmask

    @property
    def properties(self) -> dict[int, dict[str, float]]:
        """Time and seeing of each visit, keyed by visit number (`dict`).

        Each value holds ``dmjd`` (days from mid-exposure of the reference
        visit to mid-exposure of this visit), ``mjd`` (mid-exposure) and
        ``fwhm``. The properties file records the start of each exposure;
        half the exposure time is added here.
        """
        if self._properties is not None:
            return self._properties
        filename = self.path / f"{self.properties_dataset_type}_{self.chip}.txt"
        logger.debug("Reading image properties from %s", filename)
        table = Table.read(filename, format="ascii.commented_header")
        properties = {}
        for row in table:
            visit = int(row["visit"])
            if visit in properties:
                continue
            half_exposure = float(row["exposure_time"]) / 2.0 / 86400.0
            properties[visit] = {
                "mjd": float(row["mjd"]) + half_exposure,
                "fwhm": float(row["fwhm"]),
            }
        mjd0 = properties[self.ref_visit]["mjd"]
        for visit_properties in properties.values():
            visit_properties["dmjd"] = visit_properties["mjd"] - mjd0
        logger.debug("Read properties of %d visits", len(properties))
        self._properties = properties
        return self._properties

    @property
    def plants(self) -> Table:
        """Sources planted in the reference image (`astropy.table.Table`).

        The plant lists of the reference visit give ``ra``, ``dec`` in
        degrees, ``rate_ra``, ``rate_dec`` in arcsec per hour and ``mag``.
        The columns ``x0``, ``y0`` (pixels on the reference image) and
        ``rate_x``, ``rate_y`` (pixels per day) are added, along with
        ``plant_id`` when the lists do not provide one.
        """
        if self._plants is not None:
            return self._plants
        pattern = f"*/{self.dataset_type}_{self.ref_visit}_*.plantList"
        filenames = sorted((self.base_dir / self.collections / self.day_obs).glob(pattern))
        if not filenames:
            raise FileNotFoundError(
                f"No plant lists match {self.path.parent / pattern}; the search "
                "builds its grid of rates from the planted sources"
            )
        plant_lists = []
        for filename in filenames:
            plants = Table.read(filename, format="ascii.commented_header")
            x0, y0 = self.ref_wcs.all_world2pix(plants["ra"], plants["dec"], 0)
            ra1 = plants["ra"] + plants["rate_ra"] / 3600.0
            dec1 = plants["dec"] + plants["rate_dec"] / 3600.0
            x1, y1 = self.ref_wcs.all_world2pix(ra1, dec1, 0)
            plants["x0"] = x0
            plants["y0"] = y0
            plants["rate_x"] = (x1 - x0) * 24.0
            plants["rate_y"] = (y1 - y0) * 24.0
            plant_lists.append(plants)
        plants = vstack(plant_lists, metadata_conflicts="silent")
        if "plant_id" not in plants.colnames:
            if "index" in plants.colnames:
                plants["plant_id"] = plants["index"]
            else:
                plants["plant_id"] = np.arange(len(plants))
        plants.sort("mag")
        self._plants = plants
        return self._plants

    @property
    def stack_inputs(self) -> dict[str, Any]:
        """Inputs for `pkbmod.search.run` (`dict`).

        Per-image entries are lists until `pack_inputs` is called.
        """
        if self._stack_inputs is not None:
            return self._stack_inputs
        datas, masks, variances = [], [], []
        dmjds, mjds, psfs, fwhms, im_nums = [], [], [], [], []
        for visit, hdul in self.warps.items():
            datas.append(np.array(hdul[self.IMAGE_EXT].data, dtype=self.data_dtype))
            masks.append(np.array(hdul[self.MASK_EXT].data, dtype=np.uint32))
            variances.append(np.array(hdul[self.VARIANCE_EXT].data, dtype=self.data_dtype))
            dmjds.append(self.properties[visit]["dmjd"])
            mjds.append(self.properties[visit]["mjd"])
            fwhms.append(self.properties[visit]["fwhm"])
            psf = np.asarray(self.psfs[visit][self.PSF_EXT].data, dtype=self.data_dtype)
            psfs.append(psf / np.sum(psf))
            im_nums.append(visit)
        logger.debug("Using %d images", len(datas))
        ref_header = self.ref_header.copy()
        self._stack_inputs = {
            "datas": datas,
            "masks": masks,
            "variances": variances,
            "dmjds": dmjds,
            "mjds": mjds,
            "psfs": psfs,
            "fwhms": fwhms,
            "im_nums": im_nums,
            "plants": self.plants,
            "bitmask": self.bitmask,
            "detection_frame": {
                "source": "fits_warp",
                "reference_visit": int(self.ref_visit),
                "parent_origin_xy": (0.0, 0.0),
                "wcs_astropy": WCS(ref_header),
                "fits_header_text": str(ref_header),
            },
        }
        return self._stack_inputs

    def mask_variance(self, variance_trim: float) -> None:
        """Flag unusable pixels and drop images with no usable variance.

        Parameters
        ----------
        variance_trim : `float`
            Factor above the median variance beyond which a pixel is
            flagged.

        See Also
        --------
        pkbmod.stack_inputs.mask_variance
        """
        stack_inputs_utils.mask_variance(self.stack_inputs, variance_trim)

    def pack_inputs(self) -> dict[str, Any]:
        """Convert the per-image lists of `stack_inputs` into arrays.

        Returns
        -------
        stack_inputs : `dict`
            The packed search inputs.
        """
        return stack_inputs_utils.pack_inputs(self.stack_inputs, self.data_dtype)

    def close(self) -> None:
        """Close the image and PSF files.

        Arrays already placed in `stack_inputs` remain valid.
        """
        for hdul_by_visit in (self._warps, self._psfs):
            for hdul in (hdul_by_visit or {}).values():
                hdul.close()
