"""Gen3 :class:`PipelineTask` for CNN-ready motion-compensated stamps."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from lsst.pex.config import Field, ListField
from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct
import lsst.pipe.base.connectionTypes as cT

from pkbmod.pipeline.pkbmod_stack import _dataset_ref, _refs_or_empty

logger = logging.getLogger(__name__)


class PkbmodMotionStampsConnections(
    PipelineTaskConnections,
    dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
):
    """Connections for :class:`PkbmodMotionStampsTask`."""

    warps = cT.Input(
        doc=(
            "Per-visit ExposureF inputs (same connection override as stack; "
            "default injected_diff_directWarp)."
        ),
        name="injected_diff_directWarp",
        storageClass="ExposureF",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs", "visit"),
        multiple=True,
        deferLoad=True,
    )
    detections = cT.Input(
        doc="Detection catalogue from :class:`PkbmodStackTask`.",
        name="pkbmodDetections",
        storageClass="AstropyTable",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    stack_params = cT.Input(
        doc="Stack params (for variance_trim / badflags defaults).",
        name="pkbmodStackParams",
        storageClass="StructuredDataDict",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    motion_mean_21 = cT.Output(
        doc="Motion-compensated mean stamps, 21x21 (CNN narrow).",
        name="pkbmodMotionStampMean21",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    motion_median_21 = cT.Output(
        doc="Motion-compensated median stamps, 21x21.",
        name="pkbmodMotionStampMedian21",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    motion_mean_43 = cT.Output(
        doc="Motion-compensated mean stamps, 43x43.",
        name="pkbmodMotionStampMean43",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    motion_median_43 = cT.Output(
        doc="Motion-compensated median stamps, 43x43.",
        name="pkbmodMotionStampMedian43",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )


class PkbmodMotionStampsConfig(
    PipelineTaskConfig, pipelineConnections=PkbmodMotionStampsConnections
):
    """Configuration for :class:`PkbmodMotionStampsTask`."""

    float_precision = Field(doc="32 or 16 for warp array dtype.", dtype=int, default=32)
    psf_dataset_type = Field(
        doc="Unused for motion stamps but kept for ButlerDataModel compatibility.",
        dtype=str,
        default="injected_calexp",
    )
    badflags = ListField(
        doc="Mask planes (used when stack_params lacks badflags).",
        dtype=str,
        default=["BAD", "BRIGHT_OBJECT", "INTRP", "NO_DATA", "STREAK", "UNMASKEDNAN", "SAT"],
    )
    variance_trim = Field(
        doc="Variance trim; if <0, take from stack_params.",
        dtype=float,
        default=-1.0,
    )
    write_wide = Field(doc="Also write 43x43 wide stamps.", dtype=bool, default=True)


class PkbmodMotionStampsTask(PipelineTask):
    """Build motion-compensated stamps for CNN real/bogus."""

    ConfigClass = PkbmodMotionStampsConfig
    _DefaultName = "pkbmodMotionStamps"

    def runQuantum(self, butlerQC: Any, inputRefs: Any, outputRefs: Any) -> None:
        from butler_data_model import ButlerDataModel
        from motion_stamps_butler import (
            CUTOUT_NARROW,
            CUTOUT_WIDE,
            compute_motion_stamps,
            detections_table_to_arrays,
        )

        warp_handles = _refs_or_empty(inputRefs, "warps")
        if not warp_handles:
            raise ValueError("No warp refs in this quantum.")
        warp_refs = [_dataset_ref(h) for h in warp_handles]

        detections = butlerQC.get(inputRefs.detections)
        params = butlerQC.get(inputRefs.stack_params) or {}

        data_id = warp_refs[0].dataId
        day_obs = int(data_id["day_obs"])
        skymap = str(data_id["skymap"])
        tract = int(data_id["tract"])
        patch = int(data_id["patch"])
        band = str(data_id["band"])
        instrument = str(data_id["instrument"])

        dtype = np.float32 if self.config.float_precision == 32 else np.float16
        butler = getattr(butlerQC, "butler", butlerQC)
        collections = getattr(butler, "collections", None)
        if hasattr(collections, "defaults"):
            collections = list(collections.defaults) or []

        variance_trim = float(self.config.variance_trim)
        if variance_trim < 0:
            variance_trim = float(params.get("variance_trim", 1.3))
        badflags = list(params.get("badflags") or self.config.badflags)

        dm = ButlerDataModel(
            butler=butler,
            collections=collections,
            day_obs=day_obs,
            skymap=skymap,
            tract=tract,
            patch=patch,
            band=band,
            instrument=instrument,
            dataset_type=_dataset_ref(warp_handles[0]).datasetType.name,
            data_dtype=dtype,
            psf_dataset_type=self.config.psf_dataset_type,
            with_plants=False,
        )
        dm.set_warp_refs(warp_refs)
        dm.mask_variance(variance_trim)
        si = dm.pack_inputs()

        cutout_sizes: tuple[int, ...] = (CUTOUT_NARROW,)
        if self.config.write_wide:
            cutout_sizes = (CUTOUT_NARROW, CUTOUT_WIDE)

        dets = detections_table_to_arrays(detections)
        cubes = compute_motion_stamps(
            dets=dets,
            datas=si["datas"],
            masks=si["masks"],
            dmjds=si["dmjds"],
            bitmask=si["bitmask"],
            flag_keys=badflags,
            cutout_sizes=cutout_sizes,
        )

        empty21 = np.zeros((0, CUTOUT_NARROW, CUTOUT_NARROW), dtype=np.float32)
        empty43 = np.zeros((0, CUTOUT_WIDE, CUTOUT_WIDE), dtype=np.float32)

        butlerQC.put(
            np.asarray(cubes.get(f"mean_{CUTOUT_NARROW}", empty21), dtype=np.float32),
            outputRefs.motion_mean_21,
        )
        butlerQC.put(
            np.asarray(cubes.get(f"median_{CUTOUT_NARROW}", empty21), dtype=np.float32),
            outputRefs.motion_median_21,
        )
        butlerQC.put(
            np.asarray(cubes.get(f"mean_{CUTOUT_WIDE}", empty43), dtype=np.float32),
            outputRefs.motion_mean_43,
        )
        butlerQC.put(
            np.asarray(cubes.get(f"median_{CUTOUT_WIDE}", empty43), dtype=np.float32),
            outputRefs.motion_median_43,
        )
        self.log.info(
            "pkbmodMotionStamps wrote stamps for %d detections (patch=%s)",
            len(detections),
            patch,
        )

    def run(self, **kwargs):  # pragma: no cover
        return Struct(**kwargs)
