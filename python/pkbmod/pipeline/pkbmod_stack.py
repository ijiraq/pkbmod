"""Gen3 :class:`PipelineTask` wrapping `pkbmod.search.run` for one patch quantum."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from lsst.pex.config import Field, ListField
from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct
import lsst.pipe.base.connectionTypes as cT

logger = logging.getLogger(__name__)

def _dataset_ref(handle: Any) -> Any:
    return getattr(handle, "datasetRef", None) or getattr(handle, "ref", handle)


def _refs_or_empty(input_refs: Any, name: str) -> list[Any]:
    val = getattr(input_refs, name, None)
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return list(val)
    return [val]


class PkbmodStackConnections(
    PipelineTaskConnections,
    dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
):
    """Connections for :class:`PkbmodStackTask`."""

    warps = cT.Input(
        doc=(
            "Per-visit ExposureF inputs (default injected_diff_directWarp; "
            "override connections.warps for injected_directWarp, calexp, …)."
        ),
        name="injected_diff_directWarp",
        storageClass="ExposureF",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs", "visit"),
        multiple=True,
        deferLoad=True,
    )
    detections = cT.Output(
        doc="Final pkbmod detection catalogue (Astropy table).",
        name="pkbmodDetections",
        storageClass="AstropyTable",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    plant_matches = cT.Output(
        doc="Plant / detection match summary table.",
        name="pkbmodPlantMatches",
        storageClass="AstropyTable",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    detection_matches = cT.Output(
        doc="Long-form plant–detection join rows.",
        name="pkbmodDetectionMatches",
        storageClass="AstropyTable",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    search_stamps = cT.Output(
        doc="Search coadd stamps aligned with detection rows.",
        name="pkbmodSearchStamps",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    search_var_stamps = cT.Output(
        doc="Search inverse-variance stamps aligned with detection rows.",
        name="pkbmodSearchVarStamps",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    stack_params = cT.Output(
        doc="Stack parameters used for this quantum (JSON-serializable dict).",
        name="pkbmodStackParams",
        storageClass="StructuredDataDict",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )


class PkbmodStackConfig(PipelineTaskConfig, pipelineConnections=PkbmodStackConnections):
    """Configuration for :class:`PkbmodStackTask`."""

    float_precision = Field(doc="32 or 16 for array/tensor precision.", dtype=int, default=32)
    low_mem = Field(doc="Use the low-memory shift-and-stack path.", dtype=bool, default=False)
    low_mem_tile_w = Field(doc="Tile width for the low-memory merge.", dtype=int, default=256)
    with_plants = Field(
        doc="Load sso_injection_catalog plants for matching.",
        dtype=bool,
        default=True,
    )
    fakes_collection = Field(
        doc=(
            "Butler collection for sso_injection_catalog "
            "(empty → same collections as science inputs)."
        ),
        dtype=str,
        default="",
    )
    injection_catalog_dataset_type = Field(
        doc="Plant catalog dataset type.",
        dtype=str,
        default="sso_injection_catalog",
    )
    psf_dataset_type = Field(
        doc="Optional calexp-like PSF source; falls back to science Exposure getPsf().",
        dtype=str,
        default="injected_calexp",
    )
    badflags = ListField(
        doc="Mask plane names treated as bad.",
        dtype=str,
        default=["BAD", "BRIGHT_OBJECT", "INTRP", "NO_DATA", "STREAK", "UNMASKEDNAN", "SAT"],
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


class PkbmodStackTask(PipelineTask):
    """Run pkbmod shift-and-stack for one patch; put Butler products."""

    ConfigClass = PkbmodStackConfig
    _DefaultName = "pkbmodStack"

    def runQuantum(self, butlerQC: Any, inputRefs: Any, outputRefs: Any) -> None:
        from ..butler_data_model import ButlerDataModel
        from ..params import StackParams
        from .. import search as stack_mod

        warp_handles = _refs_or_empty(inputRefs, "warps")
        if not warp_handles:
            raise ValueError("No warp refs in this quantum; check the graph / inputs.")
        warp_refs = [_dataset_ref(h) for h in warp_handles]

        data_id = warp_refs[0].dataId
        day_obs = int(data_id["day_obs"])
        skymap = str(data_id["skymap"])
        tract = int(data_id["tract"])
        patch = int(data_id["patch"])
        band = str(data_id["band"])
        instrument = str(data_id["instrument"])

        dtype = np.float32 if self.config.float_precision == 32 else np.float16
        plant_collections = self.config.fakes_collection.strip() or None

        # Prefer the quantum butler (collections already bound by pipetask/BPS).
        butler = getattr(butlerQC, "butler", butlerQC)
        collections = getattr(butler, "collections", None)
        if hasattr(collections, "defaults"):
            collections = list(collections.defaults) or None
        if not collections:
            raise ValueError("No Butler collections available on quantum context")

        ds_type = str(_dataset_ref(warp_handles[0]).datasetType.name)
        dm = ButlerDataModel(
            butler=butler,
            collections=collections,
            day_obs=day_obs,
            skymap=skymap,
            tract=tract,
            patch=patch,
            band=band,
            instrument=instrument,
            dataset_type=ds_type,
            data_dtype=dtype,
            psf_dataset_type=self.config.psf_dataset_type,
            injection_catalog_dataset_type=self.config.injection_catalog_dataset_type,
            injection_catalog_collections=plant_collections,
            with_plants=bool(self.config.with_plants),
        )
        dm.set_warp_refs(warp_refs)
        dm.mask_variance(self.config.variance_trim)
        stack_inputs = dm.pack_inputs()

        stack_params = StackParams(
            params_filename="",
            badflags=list(self.config.badflags),
            dist_lim=self.config.dist_lim,
            dist_lim_x=self.config.dist_lim_x,
            dist_lim_y=self.config.dist_lim_y,
            dist_max=self.config.dist_max,
            dist_rate_max=self.config.dist_rate_max,
            kernel_width=self.config.kernel_width,
            min_samp=self.config.min_samp,
            min_snr=self.config.min_snr,
            n_keep=self.config.n_keep,
            peak_offset_max=self.config.peak_offset_max,
            rate_fwhm_grid_step=self.config.rate_fwhm_grid_step,
            trim_snr=self.config.trim_snr,
            use_gaussian_kernel=self.config.use_gaussian_kernel,
            use_negative_well=self.config.use_negative_well,
            variance_trim=self.config.variance_trim,
            sat_dilate_pixels=self.config.sat_dilate_pixels,
        )

        result = stack_mod.run(
            stack_inputs=stack_inputs,
            stack_params=dict(stack_params),
            results_filename=None,
            plant_matches_filename=None,
            low_mem=self.config.low_mem,
            low_mem_tile_w=self.config.low_mem_tile_w,
            dtype=dtype,
        )

        params_out = dict(result.params)
        params_out["day_obs"] = day_obs
        params_out["skymap"] = skymap
        params_out["tract"] = tract
        params_out["patch"] = patch
        params_out["band"] = band
        params_out["instrument"] = instrument
        params_out["n_warps"] = int(len(warp_refs))
        params_out["n_detections"] = int(len(result.detections))

        butlerQC.put(result.detections, outputRefs.detections)
        butlerQC.put(result.plants, outputRefs.plant_matches)
        butlerQC.put(result.detection_matches, outputRefs.detection_matches)
        butlerQC.put(np.asarray(result.stamps, dtype=np.float32), outputRefs.search_stamps)
        butlerQC.put(np.asarray(result.var_stamps, dtype=np.float32), outputRefs.search_var_stamps)
        butlerQC.put(params_out, outputRefs.stack_params)
        self.log.info(
            "pkbmodStack wrote %d detections for patch=%s day_obs=%s",
            len(result.detections),
            patch,
            day_obs,
        )

    def run(self, **kwargs):  # pragma: no cover - quantum entry is runQuantum
        return Struct(**kwargs)
