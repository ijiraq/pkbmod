"""PipelineTask making motion-compensated cutouts of search candidates."""

from __future__ import annotations

__all__ = [
    "PkbmodMotionStampsConfig",
    "PkbmodMotionStampsConnections",
    "PkbmodMotionStampsTask",
]

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from astropy.table import Table

import lsst.pipe.base.connectionTypes as cT
from lsst.pex.config import ChoiceField, Field, ListField
from lsst.pipe.base import NoWorkFound, PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct

from ..motion_stamps import CUTOUT_NARROW, CUTOUT_WIDE, compute_motion_stamps, detections_table_to_arrays
from ..params import DEFAULT_BAD_FLAGS
from ..stack_inputs import mask_variance, pack_inputs
from .exposure_inputs import load_stack_inputs
from .pkbmod_stack import FLOAT_TYPES


class PkbmodMotionStampsConnections(
    PipelineTaskConnections,
    dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
):
    """Connections of `PkbmodMotionStampsTask`."""

    warps = cT.Input(
        doc="Single-visit images of the patch that were searched by PkbmodStackTask.",
        name="injected_diff_directWarp",
        storageClass="ExposureF",
        dimensions=("skymap", "tract", "patch", "instrument", "visit"),
        multiple=True,
        deferLoad=True,
    )
    detections = cT.Input(
        doc="Moving-object candidates found by PkbmodStackTask.",
        name="pkbmodDetections",
        storageClass="AstropyTable",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    stack_params = cT.Input(
        doc="Search parameters used by PkbmodStackTask.",
        name="pkbmodStackParams",
        storageClass="StructuredDataDict",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    motion_mean_21 = cT.Output(
        doc="Mean of the images shifted at the rate of each candidate, 21x21 pixels.",
        name="pkbmodMotionStampMean21",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    motion_median_21 = cT.Output(
        doc="Median of the images shifted at the rate of each candidate, 21x21 pixels.",
        name="pkbmodMotionStampMedian21",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    motion_mean_43 = cT.Output(
        doc="Mean of the images shifted at the rate of each candidate, 43x43 pixels.",
        name="pkbmodMotionStampMean43",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )
    motion_median_43 = cT.Output(
        doc="Median of the images shifted at the rate of each candidate, 43x43 pixels.",
        name="pkbmodMotionStampMedian43",
        storageClass="NumpyArray",
        dimensions=("skymap", "tract", "patch", "band", "instrument", "day_obs"),
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if not config.write_wide:
            del self.motion_mean_43
            del self.motion_median_43


class PkbmodMotionStampsConfig(PipelineTaskConfig, pipelineConnections=PkbmodMotionStampsConnections):
    """Configuration of `PkbmodMotionStampsTask`."""

    float_precision = ChoiceField(
        doc="Floating point precision of the image arrays.",
        dtype=int,
        default=32,
        allowed={16: "Half precision.", 32: "Single precision."},
    )
    badflags = ListField(
        doc="Mask planes of pixels to exclude, used when the search parameters list none.",
        dtype=str,
        default=list(DEFAULT_BAD_FLAGS),
    )
    variance_trim = Field(
        doc="Variance trim factor above median; if negative, the value used by the search.",
        dtype=float,
        default=-1.0,
    )
    default_variance_trim = Field(
        doc="Variance trim factor to use when neither variance_trim nor the search parameters give one.",
        dtype=float,
        default=1.3,
    )
    write_wide = Field(doc="Also write the 43x43 pixel cutouts.", dtype=bool, default=True)


class PkbmodMotionStampsTask(PipelineTask):
    """Make cutouts of search candidates from images shifted at their rates.

    The cutouts are the inputs of the real/bogus classifier; see
    `pkbmod.motion_stamps.compute_motion_stamps`.
    """

    ConfigClass = PkbmodMotionStampsConfig
    _DefaultName = "pkbmodMotionStamps"

    def run(self, warps: Sequence[Any], detections: Table, stack_params: Mapping[str, Any]) -> Struct:
        """Make motion-compensated cutouts of each candidate.

        Parameters
        ----------
        warps : `~collections.abc.Sequence`
            Handles of the searched images (`lsst.afw.image.ExposureF`),
            one per visit. Any object with a ``get`` method and a
            ``dataId`` containing ``visit`` will do, such as
            `lsst.pipe.base.InMemoryDatasetHandle`.
        detections : `astropy.table.Table`
            Candidates, with positions in pixels of the first usable image
            and rates in pixels per day.
        stack_params : `~collections.abc.Mapping`
            Parameters the search ran with; ``variance_trim`` and
            ``badflags`` are used so the images are prepared as they were
            for the search.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            Results, with attributes:

            ``motion_mean_21``, ``motion_median_21``
                Mean and median 21x21 pixel cutouts, one per candidate
                (`numpy.ndarray`).
            ``motion_mean_43``, ``motion_median_43``
                Mean and median 43x43 pixel cutouts; only present if
                ``config.write_wide`` is set (`numpy.ndarray`).

        Raises
        ------
        lsst.pipe.base.NoWorkFound
            Raised if no image has usable pixels.
        """
        stack_params = stack_params or {}
        dtype = FLOAT_TYPES[self.config.float_precision]
        variance_trim = self.config.variance_trim
        if variance_trim < 0:
            variance_trim = float(stack_params.get("variance_trim", self.config.default_variance_trim))
        badflags = list(stack_params.get("badflags") or self.config.badflags)
        cutout_sizes = (CUTOUT_NARROW, CUTOUT_WIDE) if self.config.write_wide else (CUTOUT_NARROW,)

        stack_inputs = load_stack_inputs(warps, dtype=dtype, with_psfs=False)
        mask_variance(stack_inputs, variance_trim)
        if not stack_inputs["im_nums"]:
            raise NoWorkFound(f"None of the {len(warps)} input images has usable pixels")
        pack_inputs(stack_inputs, dtype)

        cubes = compute_motion_stamps(
            dets=detections_table_to_arrays(detections),
            datas=stack_inputs["datas"],
            masks=stack_inputs["masks"],
            dmjds=stack_inputs["dmjds"],
            bitmask=stack_inputs["bitmask"],
            flag_keys=badflags,
            cutout_sizes=cutout_sizes,
        )
        self.log.info(
            "Made cutouts of %d candidates from %d images", len(detections), len(stack_inputs["im_nums"])
        )

        result = Struct()
        for size in cutout_sizes:
            empty = np.zeros((0, size, size), dtype=np.float32)
            for statistic in ("mean", "median"):
                cube = np.asarray(cubes.get(f"{statistic}_{size}", empty), dtype=np.float32)
                setattr(result, f"motion_{statistic}_{size}", cube)
        return result
