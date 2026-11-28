"""PipelineTask running the shift-and-stack search on one patch."""

from __future__ import annotations

__all__ = ["PkbmodStackConfig", "PkbmodStackConnections", "PkbmodStackTask"]

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

import lsst.pipe.base.connectionTypes as cT
from lsst.pex.config import ChoiceField, Field, ListField
from lsst.pipe.base import NoWorkFound, PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct

from .. import search
from ..params import DEFAULT_BAD_FLAGS, StackParams
from ..stack_inputs import mask_variance, pack_inputs
from .exposure_inputs import load_stack_inputs, plain_data_id

FLOAT_TYPES = {16: np.float16, 32: np.float32}
"""Array types selected by the ``float_precision`` configuration field."""


class PkbmodStackConnections(
    PipelineTaskConnections,
    dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
):
    """Connections of `PkbmodStackTask`."""

    warps = cT.Input(
        doc="Single-visit images of the patch to search, all on the patch pixel grid.",
        name="injected_diff_directWarp",
        storageClass="ExposureF",
        dimensions=("skymap", "tract", "patch", "instrument", "visit"),
        multiple=True,
        deferLoad=True,
    )
    psf_exposures = cT.Input(
        doc=(
            "Detector images that supply the PSF model of each visit. Only the PSF, WCS and "
            "bounding box are read. A visit with no detector covering the patch centre uses "
            "the PSF model of its warp."
        ),
        name="injected_calexp",
        storageClass="ExposureF",
        dimensions=("instrument", "visit", "detector"),
        multiple=True,
        deferLoad=True,
        minimum=0,
    )
    injection_catalogs = cT.Input(
        doc="Catalogs of the sources injected into each detector, at the epoch of their visit.",
        name="sso_injection_catalog",
        storageClass="ArrowAstropy",
        dimensions=("instrument", "visit", "detector"),
        multiple=True,
        deferLoad=True,
    )
    detections = cT.Output(
        doc="Moving-object candidates found by the search.",
        name="pkbmodDetections",
        storageClass="AstropyTable",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    plant_matches = cT.Output(
        doc="Injected sources, with the search stage at which each was last recovered.",
        name="pkbmodPlantMatches",
        storageClass="AstropyTable",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    detection_matches = cT.Output(
        doc="One row per matched pair of injected source and candidate.",
        name="pkbmodDetectionMatches",
        storageClass="AstropyTable",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    search_stamps = cT.Output(
        doc="Shifted and stacked image cutout of each candidate, in the order of the detections.",
        name="pkbmodSearchStamps",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    search_var_stamps = cT.Output(
        doc="Inverse-variance cutout of each candidate, in the order of the detections.",
        name="pkbmodSearchVarStamps",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    stack_params = cT.Output(
        doc="Search parameters and data ID of this quantum.",
        name="pkbmodStackParams",
        storageClass="StructuredDataDict",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if not config.with_plants:
            del self.injection_catalogs
        if config.psf_from_warp:
            del self.psf_exposures


class PkbmodStackConfig(PipelineTaskConfig, pipelineConnections=PkbmodStackConnections):
    """Configuration of `PkbmodStackTask`."""

    float_precision = ChoiceField(
        doc="Floating point precision of the image arrays.",
        dtype=int,
        default=32,
        allowed={16: "Half precision.", 32: "Single precision."},
    )
    low_mem = Field(doc="Use the low-memory shift-and-stack path.", dtype=bool, default=False)
    low_mem_tile_w = Field(
        doc="Tile width for the low-memory merge, in pixels.",
        dtype=int,
        default=256,
        check=lambda value: value > 0,
    )
    with_plants = Field(
        doc=(
            "Read the injected sources from the injection catalogs and match them to the "
            "candidates. The search takes its grid of rates from the injected sources, so it "
            "cannot run without them."
        ),
        dtype=bool,
        default=True,
    )
    psf_from_warp = Field(
        doc="Take the PSF model of each visit from its warp instead of from a detector image.",
        dtype=bool,
        default=False,
    )
    badflags = ListField(
        doc="Mask planes of pixels to exclude from the search.",
        dtype=str,
        default=list(DEFAULT_BAD_FLAGS),
    )
    dist_lim = Field(doc="Clustering candidate-line distance.", dtype=float, default=5.0)
    dist_lim_x = Field(doc="Max cluster distance in x.", dtype=int, default=4)
    dist_lim_y = Field(doc="Max cluster distance in y.", dtype=int, default=6)
    dist_max = Field(doc="Max spatial plant/detection separation.", dtype=float, default=4.0)
    dist_rate_max = Field(doc="Max rate plant/detection separation.", dtype=float, default=60.0)
    kernel_width = Field(doc="Kernel width in pixels.", dtype=int, default=14)
    min_samp = Field(doc="Minimum clustered detections.", dtype=int, default=2)
    min_snr = Field(doc="Minimum SNR for a detection.", dtype=float, default=4.5)
    n_keep = Field(doc="Sources to keep after initial search.", dtype=int, default=4)
    peak_offset_max = Field(doc="Max peak offset in stamps.", dtype=float, default=4.0)
    rate_fwhm_grid_step = Field(doc="Rate grid step in FWHM units.", dtype=float, default=0.4)
    trim_snr = Field(doc="Min SNR after clustering.", dtype=float, default=5.5)
    use_gaussian_kernel = Field(doc="Use Gaussian kernel instead of PSF.", dtype=bool, default=False)
    use_negative_well = Field(doc="Use negative well for detection.", dtype=bool, default=True)
    variance_trim = Field(doc="Variance trim factor above median.", dtype=float, default=1.3)
    sat_dilate_pixels = Field(doc="Grow SAT mask by N pixels; 0 disables.", dtype=int, default=2)

    def make_stack_params(self) -> dict[str, Any]:
        """Return the parameters of `pkbmod.search.run` set by this config.

        Returns
        -------
        stack_params : `dict`
            Search parameters, keyed as in `pkbmod.params.StackParams`.
        """
        return dict(
            StackParams(
                params_filename="",
                badflags=list(self.badflags),
                dist_lim=self.dist_lim,
                dist_lim_x=self.dist_lim_x,
                dist_lim_y=self.dist_lim_y,
                dist_max=self.dist_max,
                dist_rate_max=self.dist_rate_max,
                kernel_width=self.kernel_width,
                min_samp=self.min_samp,
                min_snr=self.min_snr,
                n_keep=self.n_keep,
                peak_offset_max=self.peak_offset_max,
                rate_fwhm_grid_step=self.rate_fwhm_grid_step,
                trim_snr=self.trim_snr,
                use_gaussian_kernel=self.use_gaussian_kernel,
                use_negative_well=self.use_negative_well,
                variance_trim=self.variance_trim,
                sat_dilate_pixels=self.sat_dilate_pixels,
            )
        )


class PkbmodStackTask(PipelineTask):
    """Search the single-visit images of a patch for moving objects.

    The images are shifted along a grid of rates of motion and stacked; see
    `pkbmod.search.run`. The task itself only converts the exposures to the
    arrays the search works on.
    """

    ConfigClass = PkbmodStackConfig
    _DefaultName = "pkbmodStack"

    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        inputs = butlerQC.get(inputRefs)
        outputs = self.run(**inputs, data_id=butlerQC.quantum.dataId)
        butlerQC.put(outputs, outputRefs)

    def run(
        self,
        warps: Sequence[Any],
        psf_exposures: Sequence[Any] | None = None,
        injection_catalogs: Sequence[Any] | None = None,
        data_id: Mapping[str, Any] | None = None,
    ) -> Struct:
        """Search a set of single-visit images for moving objects.

        Parameters
        ----------
        warps : `~collections.abc.Sequence`
            Handles of the images (`lsst.afw.image.ExposureF`), one per
            visit, all on the same pixel grid. Any object with a ``get``
            method and a ``dataId`` containing ``visit`` will do, such as
            `lsst.pipe.base.InMemoryDatasetHandle`.
        psf_exposures : `~collections.abc.Sequence` or `None`, optional
            Handles of detector images (`lsst.afw.image.ExposureF`) that
            supply the PSF models, with ``visit`` in their data IDs. A
            visit with no detector covering the patch centre, and every
            visit if this is `None`, uses the PSF model of its warp.
        injection_catalogs : `~collections.abc.Sequence` or `None`, optional
            Handles of the injection catalogs (`astropy.table.Table`),
            with ``visit`` in their data IDs. Ignored unless
            ``config.with_plants`` is set.
        data_id : `~collections.abc.Mapping` or `None`, optional
            Data ID of the patch, copied into ``stack_params``.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            Results, with attributes:

            ``detections``
                Candidates (`astropy.table.Table`).
            ``plant_matches``
                Injected sources and whether they were recovered
                (`astropy.table.Table`).
            ``detection_matches``
                Matched pairs of injected source and candidate
                (`astropy.table.Table`).
            ``search_stamps``
                Stacked cutout of each candidate (`numpy.ndarray`).
            ``search_var_stamps``
                Inverse-variance cutout of each candidate
                (`numpy.ndarray`).
            ``stack_params``
                Search parameters and ``data_id`` (`dict`).

        Raises
        ------
        lsst.pipe.base.NoWorkFound
            Raised if no image has usable pixels.
        ValueError
            Raised if injected sources are requested but there is no
            injection catalog for the first usable visit.
        """
        dtype = FLOAT_TYPES[self.config.float_precision]
        if self.config.psf_from_warp:
            psf_exposures = None
        if not self.config.with_plants:
            injection_catalogs = None
        elif injection_catalogs is None:
            raise ValueError("config.with_plants is set but no injection catalogs were given")

        stack_inputs = load_stack_inputs(
            warps,
            psf_exposures=psf_exposures,
            injection_catalogs=injection_catalogs,
            dtype=dtype,
            dataset_type=self.config.connections.warps,
        )
        mask_variance(stack_inputs, self.config.variance_trim)
        n_images = len(stack_inputs["im_nums"])
        if n_images == 0:
            raise NoWorkFound(f"None of the {len(warps)} input images has usable pixels")
        self.log.info(
            "Searching %d of %d images with %d injected sources",
            n_images,
            len(warps),
            len(stack_inputs["plants"]),
        )
        pack_inputs(stack_inputs, dtype)

        result = search.run(
            stack_inputs=stack_inputs,
            stack_params=self.config.make_stack_params(),
            low_mem=self.config.low_mem,
            low_mem_tile_w=self.config.low_mem_tile_w,
            dtype=dtype,
        )
        self.log.info("Found %d candidates", len(result.detections))

        stack_params = dict(result.params)
        stack_params.update(plain_data_id(data_id))
        stack_params["n_warps"] = len(warps)
        stack_params["n_images"] = n_images
        stack_params["n_detections"] = len(result.detections)

        return Struct(
            detections=result.detections,
            plant_matches=result.plants,
            detection_matches=result.detection_matches,
            search_stamps=np.asarray(result.stamps, dtype=np.float32),
            search_var_stamps=np.asarray(result.var_stamps, dtype=np.float32),
            stack_params=stack_params,
        )
