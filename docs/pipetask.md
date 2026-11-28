# Running pkbmod with `pipetask` and BPS

## Tasks

[`pipelines/PkbmodSearchAndStamps.yaml`](../pipelines/PkbmodSearchAndStamps.yaml)
runs two tasks, each on one quantum per
`(instrument, skymap, tract, patch, band, day_obs)`.

1. **`pkbmodStack`** (`pkbmod.tasks.PkbmodStackTask`): the shift-and-stack
   search.
2. **`pkbmodMotionStamps`** (`pkbmod.tasks.PkbmodMotionStampsTask`): cutouts
   of each candidate from the images shifted at its rate, for real/bogus
   classification.

## Inputs

| Connection | Default dataset type | Dimensions | Use |
|------------|----------------------|------------|-----|
| `warps` (both tasks) | `injected_diff_directWarp` | patch, visit | Images to search: any `ExposureF` on the patch pixel grid, one per visit. |
| `psf_exposures` | `injected_calexp` | visit, detector | PSF model of each visit, from the detector that covers the usable pixel nearest the patch centre. Only the PSF, WCS and bounding box are read. |
| `injection_catalogs` | `sso_injection_catalog` | visit, detector | Injected sources. The catalogs of the first visit give the plant table; `dra`/`ddec` (arcsec per hour) are converted to pixels per day with the WCS of the first warp. |

All inputs are found in the input collections given to `pipetask`. The tasks
do not query the Butler themselves.

- A visit with no detector covering the patch centre uses the PSF model of its
  warp. Set `psf_from_warp: true` to do so for every visit; `psf_exposures` is
  then not an input.
- With `with_plants: false`, `injection_catalogs` is not an input. The search
  currently takes its grid of rates from the injected sources, so it cannot
  yet run this way.
- A warp with no usable pixel is skipped. If none is usable the quantum ends
  with `NoWorkFound`.

To search another dataset type, set the connection for both tasks:

```bash
-c pkbmodStack:connections.warps=injected_directWarp \
-c pkbmodMotionStamps:connections.warps=injected_directWarp
```

## Outputs

| Dataset type | Storage class | Content |
|--------------|---------------|---------|
| `pkbmodDetections` | `AstropyTable` | Candidates. |
| `pkbmodPlantMatches` | `AstropyTable` | Injected sources and the stages at which each was recovered; see [`det_columns.md`](det_columns.md). |
| `pkbmodDetectionMatches` | `AstropyTable` | One row per matched pair of injected source and candidate. |
| `pkbmodSearchStamps`, `pkbmodSearchVarStamps` | `NumpyArray` | Stacked cutout and inverse-variance cutout of each candidate. |
| `pkbmodStackParams` | `StructuredDataDict` | Search parameters and data ID. |
| `pkbmodMotionStampMean21`, `pkbmodMotionStampMedian21` | `NumpyArray` | 21x21 pixel cutouts. `pkbmodMotionStampMean21` is the classifier input. |
| `pkbmodMotionStampMean43`, `pkbmodMotionStampMedian43` | `NumpyArray` | 43x43 pixel cutouts; not written with `write_wide: false`. |

## Running

```bash
setup -r ${PKBMOD_SRC}

pipetask --log-level INFO run --register-dataset-types \
  -b ${BUTLER_DIR} \
  -i ${INPUT_COLLECTIONS} \
  -o ${OUTPUT_COLLECTION} \
  -p ${PKBMOD_DIR}/pipelines/PkbmodSearchAndStamps.yaml \
  -d "instrument='HSC' AND skymap='${SKYMAP}' AND tract=${TRACT} AND patch=${PATCH} AND band='${BAND}' AND day_obs=${DAY_OBS}"
```

`--register-dataset-types` registers the output dataset types the first time.
`${INPUT_COLLECTIONS}` must hold the warps, the detector images and the
injection catalogs.

The search parameters are config fields of `pkbmodStack`; list them with

```bash
pipetask build -p ${PKBMOD_DIR}/pipelines/PkbmodSearchAndStamps.yaml --show config
```

For BPS, name the same pipeline file as `pipelineYaml` in the submit YAML.

## Using the tasks from Python

`run()` takes dataset handles, so the tasks can be used without a Butler:

```python
from lsst.pipe.base import InMemoryDatasetHandle
from pkbmod.tasks import PkbmodStackConfig, PkbmodStackTask

config = PkbmodStackConfig()
config.psf_from_warp = True
task = PkbmodStackTask(config=config)
warps = [
    InMemoryDatasetHandle(exposure, dataId={"visit": visit})
    for visit, exposure in exposures.items()
]
catalogs = [
    InMemoryDatasetHandle(table, dataId={"visit": visit, "detector": detector})
    for (visit, detector), table in tables.items()
]
result = task.run(warps, injection_catalogs=catalogs)
```
