"""Load shift-and-stack inputs from an LSST Gen3 Butler repository.

Requires the LSST Science Pipelines in the active Python environment. 

``dataset_type`` may be any Butler ``ExposureF`` product (default
``injected_diff_directWarp``). PSFs come from ``psf_dataset_type`` when
available, otherwise from the science Exposure via ``getPsf()``. Plants are
loaded from visit-level ``sso_injection_catalog`` rows (already at visit epoch).
"""
from astropy.table import Table
from lsst.afw.image import ImageOrigin
from lsst.daf.base import DateTime  # noqa: F401  # type: ignore[import-untyped]
from lsst.daf.butler import Butler
from lsst.geom import Point2D, SpherePoint
from lsst.meas.algorithms import installGaussianPsf
import logging
import numpy as np
from typing import Any, Mapping, Sequence

from astropy.io import fits
from astropy.wcs import WCS as AstropyWCS

from get_injection_catalog import get_injected_source_catalog

logger = logging.getLogger(__name__)


def _mask_plane_bitmask(mask) -> dict[str, int]:
    """Map LSST mask plane names to bit indices for :mod:`stack` compatibility."""
    out: dict[str, int] = {}
    for name, bit in mask.getMaskPlaneDict().items():
        out[name] = int(bit)
    return out


def _bad_mask_bits(mi) -> int:
    """Bit mask of planes treated as unusable for 'good' pixel tests."""
    bad = 0
    for plane in ("BAD", "NO_DATA", "SUSPECT", "EDGE"):
        try:
            bad |= mi.mask.getPlaneBitMask(plane)
        except Exception:
            continue
    return bad


def _good_point_near_image_center(image) -> "Any":
    """Pick a parent pixel that is unmasked and closest to the image bbox center."""

    mi = image.maskedImage
    wcs = image.getWcs()
    marr = mi.mask.array
    bad = _bad_mask_bits(mi)
    good = (marr & bad) == 0
    bbox = image.getBBox(ImageOrigin.LOCAL)
    cx = bbox.getCenter().getX()
    cy = bbox.getCenter().getY()
    if not np.any(good):
        raise ValueError(f"No unmasked pixels in image")
    ys, xs = np.where(good)
    d2 = (xs.astype(np.float64) - cx) ** 2 + (ys.astype(np.float64) - cy) ** 2
    j = int(np.argmin(d2))
    p=Point2D(float(xs[j])+image.getX0(), float(ys[j])+image.getY0())
    return wcs.pixelToSky(p)


def _exposure_to_arrays(exposure, dtype: np.dtype):
    """Return image, variance, mask (uint32) arrays from an Exposure."""
    mi = exposure.maskedImage
    data = np.asarray(mi.image.array, dtype=dtype)
    variance = np.asarray(mi.variance.array, dtype=dtype)
    mask = np.asarray(mi.mask.array, dtype=np.uint32)
    return data, variance, mask


def _skywcs_metadata_to_astropy_wcs(md: Any) -> "AstropyWCS | None":
    """Best-effort FITS header from LSST ``getFitsMetadata()`` for Astropy."""
    try:
        hdr = fits.Header()
        try:
            names = list(md.names())
        except Exception:
            names = list(md.paramNames(False))  # type: ignore[attr-defined]
        for name in names:
            hdr[name] = md.get(name)
        return AstropyWCS(hdr)
    except Exception as exc:
        logger.warning("Could not build Astropy WCS from LSST metadata: %s", exc)
        return None


def _detection_frame_from_exposure(
    exposure: Any, reference_data_id: Mapping[str, Any], dataset_type: str
) -> dict[str, Any]:
    """Frame for converting numpy detection x/y to sky (matches plant pixel convention)."""
    skywcs = exposure.getWcs()
    x0 = float(exposure.getX0())
    y0 = float(exposure.getY0())
    md = skywcs.getFitsMetadata(precise=False)
    awcs = _skywcs_metadata_to_astropy_wcs(md)
    ref = {str(k): _json_safe_data_id(v) for k, v in reference_data_id.items()}
    out: dict[str, Any] = {
        "source": "lsst_butler",
        "dataset_type": dataset_type,
        "reference_data_id": ref,
        "parent_origin_xy": (x0, y0),
        "lsst_sky_wcs": skywcs,
        "wcs_astropy": awcs,
    }
    if awcs is not None:
        out["fits_header_text"] = str(awcs.to_header())
    return out


def _json_safe_data_id(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return str(v)


def _visit_mjd_mid(exposure, DateTime) -> float:
    """MJD at mid-exposure (absolute)."""
    vi = exposure.getInfo().getVisitInfo()
    start = vi.getDate().get(DateTime.MJD)
    et = vi.getExposureTime()
    return float(start + et * 0.5 / 86400.0)


def count_datasets_for_patch(
    butler: str | Butler,
    *,
    collections: str | Sequence[str],
    dataset_type: str,
    instrument: str,
    day_obs: int,
    skymap: str,
    tract: int,
    patch: int,
    band: str,
) -> int:
    """Return the number of dataset refs for a patch (same query as :meth:`ButlerDataModel.refs`).

    This is a lightweight Butler registry query (no image I/O) used to size load reservations.
    """
    b: Butler = butler if isinstance(butler, Butler) else Butler(butler, collections=collections)
    where = (
        f"instrument='{instrument}' "
        f"AND day_obs={day_obs} "
        f"AND skymap='{skymap}' "
        f"AND tract={tract} "
        f"AND patch={patch} "
        f"AND band='{band}'"
    )
    refs = sorted(
        b.query_datasets(
            dataset_type,
            collections=collections,
            where=where,
            limit=None,
        ),
        key=lambda r: r.dataId["visit"],
    )
    if not refs:
        raise ValueError(
            f"No datasets of type {dataset_type} for collections={collections} where={where}"
        )
    return len(refs)


class ButlerDataModel:
    """Build the same ``stack_inputs`` dict as :class:`ExtractedDataModel`, from Butler queries.

    Plant ``rate_x`` / ``rate_y`` are pixels per day (see :attr:`plants`).
    """

    MAX_PIX_VALUE = 8000
    MIN_PIX_VALUE = -10000
    VARIANCE_BITMASK = "SAT"


    def __init__(
        self,
        butler: str,
        collections: str | Sequence[str],
        day_obs: int,
        skymap: str,
        tract: int,
        patch: int,
        band: str = 'gri',
        dataset_type: str = "injected_diff_directWarp",
        instrument: str = 'HSC',
        data_dtype: np.dtype = np.float32,
        psf_dataset_type: str = "injected_calexp",
        injection_catalog_dataset_type: str = "sso_injection_catalog",
        injection_catalog_collections: str | Sequence[str] | None = None,
        with_plants: bool = True,
    ) -> None:
        """
        Args:
            butler: An open ``lsst.daf.butler.Butler`` instance.
            collections: Collection(s) for science Exposures, PSFs, and stacking.
            injection_catalog_collections: Collection(s) for ``sso_injection_catalog``
                (default: same as ``collections`` when None).
            dataset_type: Any Butler ``ExposureF`` dataset type (default NH
                diff warps; override for ``injected_directWarp``, ``calexp``, …).
            data_dtype: Array dtype for science data and PSFs.
            psf_dataset_type: Optional calexp-like dataset for PSF kernels. If
                lookup fails, PSF is taken from the science Exposure via
                ``getPsf()``.
        """
        self._refs = None
        if isinstance(butler, Butler):
            self.butler = butler
        else:
            self.butler = Butler(butler, collections=collections)
        self.collections = collections
        self.dataset_type = dataset_type
        self.skymap = skymap
        self.tract = tract
        self.patch = patch
        self.band = band
        self.day_obs = day_obs
        self.instrument = instrument
        self.data_dtype = np.dtype(data_dtype)
        self.psf_dataset_type = psf_dataset_type
        self.injection_catalog_dataset_type = injection_catalog_dataset_type
        # Default: plants live in the same collections as the science inputs.
        self.injection_catalog_collections = (
            collections if injection_catalog_collections is None
            else injection_catalog_collections
        )
        self._with_plants = with_plants
        self._stack_inputs: dict | None = None
        self._bitmask: dict | None = None
        self._plants: Table | None = None

    def set_warp_refs(self, refs: Sequence) -> None:
        """Use graph-resolved warp refs instead of ``query_datasets``."""
        self._refs = sorted(list(refs), key=lambda r: int(r.dataId["visit"]))
        self._stack_inputs = None

    @staticmethod
    def minimal_plants_table() -> Table:
        """Empty plant table compatible with injection column layout."""
        return Table(
            names=[
                "plant_id",
                "ra",
                "dec",
                "x0",
                "y0",
                "rate_x",
                "rate_y",
                "mag",
            ],
            dtype=["i4", "f8", "f8", "f8", "f8", "f8", "f8", "f8"],
        )

    @property
    def plants(self) -> Table:
        """Injection truth table for :mod:`stack` / ``sns_data_nh``.

        Columns include ``plant_id``, ``ra``, ``dec``, ``x0``, ``y0`` (reference pixels),
        ``mag``, and ``rate_x``, ``rate_y``. The rate columns are average
        motion in **pixels per day**, consistent with ``dmjds`` (day offsets)
        and :func:`sns_data_nh.get_shift_rates`.
        """
        if self._plants is None:
            if self._with_plants:
                self._plants = self._get_injected_source_catalog()
            else:
                self._plants = self.minimal_plants_table()
        return self._plants

    @property
    def bitmask(self) -> dict[str, int]:
        if self._bitmask is None:
            self._load_from_butler()
        return self._bitmask

    @property
    def refs(self):
        if self._refs is None:
            self._refs = self._query_refs()
        return self._refs

    def _query_refs(self):
        where = (f"instrument='{self.instrument}' "
                 f"AND day_obs={self.day_obs} "
                 f"AND skymap='{self.skymap}' "
                 f"AND tract={self.tract} "
                 f"AND patch={self.patch} "
                 f"AND band='{self.band}'")
        limit = None
        # limit = 10 if logger.isEnabledFor(logging.DEBUG) else None
        logger.info(
            "Getting %s datasets using\n where:%s\n limit:%s",
            self.dataset_type,
            where,
            limit,
        )
        refs = sorted(
            self.butler.query_datasets(
                self.dataset_type,
                collections=self.collections,
                where=where,
                limit=limit,
            ),
            key=lambda r: r.dataId["visit"],
        )
        if not refs:
            raise ValueError(f"No datasets of type {self.dataset_type} for collections={self.collections} where={where}")
        return refs

    def _psf_from_exposure(self, exposure, point: SpherePoint):
        """Evaluate PSF kernel + FWHM at ``point`` on ``exposure``."""
        wcs = exposure.getWcs()
        p = wcs.skyToPixel(point)
        psf = exposure.getPsf()
        fwhm = psf.computeShape(p).getDeterminantRadius() * installGaussianPsf.FwhmPerSigma
        kernel = psf.computeKernelImage(p).array
        return kernel, fwhm

    def _get_psf_at_sky(self, dataId: dict, instrument: str, point: SpherePoint, exposure=None):
        """PSF from ``psf_dataset_type`` if available, else from science ``exposure``."""
        if (
            self.psf_dataset_type
            and self.psf_dataset_type != self.dataset_type
        ):
            try:
                dec = point.getDec().asDegrees()
                ra = point.getRa().asDegrees()
                where = (
                    f"instrument='{instrument}' AND "
                    f"visit_detector_region.region OVERLAPS POINT({ra}, {dec})"
                )
                dataset_ref = self.butler.query_datasets(
                    self.psf_dataset_type,
                    collections=self.collections,
                    data_id=dataId,
                    where=where,
                )
                if dataset_ref:
                    return self._psf_from_exposure(self.butler.get(dataset_ref[0]), point)
            except Exception as exc:
                logger.debug(
                    "PSF lookup via %s failed (%s); falling back to science Exposure",
                    self.psf_dataset_type,
                    exc,
                )
        if exposure is None:
            raise RuntimeError(
                "No PSF source: psf_dataset_type lookup failed and no science Exposure given"
            )
        return self._psf_from_exposure(exposure, point)

    def _get_injected_source_catalog(self):
        """Load ``sso_injection_catalog`` for the reference visit into plant columns.

        Catalog rows are already at the visit epoch; rates are converted from
        ``dra``/``ddec`` (arcsec/h) to pixels/day on the reference Exposure WCS.
        """
        return get_injected_source_catalog(
            day_obs=self.day_obs,
            skymap=self.skymap,
            tract=self.tract,
            patch=self.patch,
            butler=self.butler,
            collections=self.collections,
            injection_catalog_collections=self.injection_catalog_collections,
            instrument=self.instrument,
            injection_catalog_dataset_type=self.injection_catalog_dataset_type,
            warp_refs=self.refs,
            warp_dataset_type=self.dataset_type,
        )

    def _load_from_butler(self) -> dict[str, Any]:
        """Load the data from the butler and return a dictionary of arrays for stacking."""
        refs = self.refs
        datas: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        variances: list[np.ndarray] = []
        psfs: list[np.ndarray] = []
        dmjds: list[float] = []
        mjds: list[float] = []
        fwhms: list[float] = []
        im_nums: list[int] = []

        mjd0: float | None = None
        logger.info(f"Loading {len(refs)} datasets from {self.butler}")
        detection_frame: dict[str, Any] | None = None
        for ref in refs:
            exposure = self.butler.get(ref)
            if detection_frame is None:
                detection_frame = _detection_frame_from_exposure(
                    exposure, ref.dataId.required, self.dataset_type
                )
            data, variance, mask = _exposure_to_arrays(exposure, self.data_dtype)
            # get bitmask from exposure mask plane of first exposure
            if self._bitmask is None:
                self._bitmask = _mask_plane_bitmask(exposure.maskedImage.mask)
                logger.debug("Bitmask from exposure mask planes: %s", self._bitmask)

            point = _good_point_near_image_center(exposure)
            visit = int(ref.dataId["visit"])
            instrument = ref.dataId["instrument"]
            logger.debug(
                f"Warp sky location for PSF lookup: {point}"
            )
            psf_arr, fwhm = self._get_psf_at_sky(
                ref.dataId, instrument, point, exposure=exposure
            )
            mjd_mid = _visit_mjd_mid(exposure, DateTime)
            # first exposure mjd is the reference mjd
            if mjd0 is None:
                mjd0 = mjd_mid
            dmjd = mjd_mid - mjd0

            datas.append(data)
            masks.append(mask)
            variances.append(variance)
            psfs.append(psf_arr)
            dmjds.append(float(dmjd))
            mjds.append(float(mjd_mid))
            fwhms.append(fwhm)
            im_nums.append(visit)

        return {
            "datas": datas,
            "masks": masks,
            "variances": variances,
            "psfs": psfs,
            "dmjds": dmjds,
            "mjds": mjds,
            "fwhms": fwhms,
            "im_nums": im_nums,
            "plants": self.plants,
            "bitmask": self.bitmask,
            "detection_frame": detection_frame,
        }

    @property
    def stack_inputs(self) -> dict[str, Any]:
        if self._stack_inputs is None:
            self._stack_inputs = self._load_from_butler()
        return self._stack_inputs

    def mask_variance(self, variance_trim: float) -> None:
        """mask variance outliers and remove images that are fully masked"""
        if self._stack_inputs is None:
            _ = self.stack_inputs
        assert self._stack_inputs is not None
        datas = self._stack_inputs["datas"]
        variances = self._stack_inputs["variances"]
        masks = self._stack_inputs["masks"]
        dmjds = self._stack_inputs["dmjds"]
        im_nums = self._stack_inputs["im_nums"]
        bm = self.bitmask
        if self.VARIANCE_BITMASK not in bm:
            logging.warning(
                "No mask plane %r in bitmask %s; skipping variance trim mask bit",
                self.VARIANCE_BITMASK,
                list(bm.keys()),
            )
            mask_bit = np.uint32(0)
        else:
            mask_bit = np.uint32(1) << np.uint32(bm[self.VARIANCE_BITMASK])

        per_visit_keys = (
            "datas",
            "masks",
            "variances",
            "dmjds",
            "mjds",
            "psfs",
            "fwhms",
            "im_nums",
        )
        for idx in range(len(datas) - 1, -1, -1):
            w = np.where(
                (np.isinf(variances[idx]))
                | (np.isinf(datas[idx]))
                | (np.isnan(datas[idx]))
                | (datas[idx] > self.MAX_PIX_VALUE)
                | (datas[idx] < self.MIN_PIX_VALUE)
            )
            masks[idx][w] |= mask_bit
            variances[idx][w] = np.nan
            datas[idx][w] = 0.0
            nan_med_variance = np.nanmedian(variances[idx])
            logger.debug("%s %s %s", im_nums[idx], dmjds[idx], nan_med_variance)
            if np.isnan(nan_med_variance):
                logger.debug("Skipping image %s due to nans.", im_nums[idx])
                if idx == 0:
                    logger.warning(
                        "Removing the first stacked image (visit %s); "
                        "detection_frame WCS still refers to the original "
                        "reference warp — sky coordinates may be inconsistent.",
                        im_nums[idx],
                    )
                for key in per_visit_keys:
                    self._stack_inputs[key].pop(idx)
            else:
                w2 = np.where(variances[idx] > variance_trim * nan_med_variance)
                masks[idx][w2] |= mask_bit

    def pack_inputs(self) -> dict[str, Any]:
        """Convert lists of arrays to stacked arrays."""
        if self._stack_inputs is None:
            # this triggers _load_from_butler() if not already loaded
            _ = self.stack_inputs
        assert self._stack_inputs is not None
        for key in ["datas", "variances", "psfs", "dmjds", "mjds", "fwhms"]:
            self._stack_inputs[key] = np.array(
                self._stack_inputs[key], dtype=self.data_dtype
            )
        self._stack_inputs["masks"] = np.array(
            self._stack_inputs["masks"], dtype=np.uint32
        )
        self._stack_inputs["im_nums"] = np.array(
            self._stack_inputs["im_nums"], dtype=np.int32
        )
        return self._stack_inputs
