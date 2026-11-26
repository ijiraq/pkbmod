# pkbmod Gen3 `pipetask` / BPS

## Overview

Two `PipelineTask`s:

1. **`PkbmodStackTask`** — shift-and-stack search; puts detections, plant matches, search stamps, params.
2. **`PkbmodMotionStampsTask`** — motion-compensated 21×21 / 43×43 stamp cubes for CNN real/bogus.

Pipeline YAML: [`pipelines/PkbmodSearchAndStamps.yaml`](../pipelines/PkbmodSearchAndStamps.yaml).

Upstream NH science path (do not edit from pkbmod):  
`/arc/projects/NewHorizons/lsst_deep_mop/pipelines/NewHorizons.yaml`.

## Inputs

- **Science:** any Butler **`ExposureF`** dataset type. Default connection name
  `injected_diff_directWarp`. Override in pipeline YAML, e.g.
  `connections.warps: injected_directWarp`.
- **Plants:** visit-level **`sso_injection_catalog`** (already at visit epoch).
  Mapped to `plant_id, ra, dec, x0, y0, rate_x, rate_y, mag` via reference
  Exposure WCS (`dra`/`ddec` arcsec/h → pixels/day). No orbital re-propagation.
- **PSF:** optional `injected_calexp` (or similar); falls back to science
  `Exposure.getPsf()`.

## Setup

```bash
source /arc/projects/NewHorizons/env.sh   # setup -r $PKBMOD_SRC (EUPS sets PKBMOD_DIR)
# or: setup -r /arc/home/jkavelaars/Develop/pkbmod -t $USER
```

Register dataset types once per Butler repo (or pass `--register-dataset-types` to `pipetask run`):

```bash
${PKBMOD_DIR}/bin/register_pkbmod_dataset_types.sh ${BUTLER_DIR}
```

## Interactive run

```bash
pipetask --log-level INFO run --register-dataset-types \
  -b ${BUTLER_DIR} \
  -i <NH_science_collections> \
  -o u/NH/pkbmod/${day_obs} \
  -p ${PKBMOD_DIR}/pipelines/PkbmodSearchAndStamps.yaml \
  -d "instrument='HSC' AND day_obs=${day_obs} AND skymap='…' AND tract=0 AND patch=… AND band='…'"
```

To stack a different ExposureF type:

```yaml
# in pipeline YAML under pkbmodStack / pkbmodMotionStamps config:
connections.warps: injected_directWarp
```

## Legacy PG2 smoke

[`bin/smoke_pkbmod_1125.sh`](../bin/smoke_pkbmod_1125.sh) targets the archived
PG2 butler (`u/NH/coadd` + old `fakes/master-fakes`). That path is **legacy**
after the NH `sso_injection` cutover; prefer clean_horizons once patch warps
exist there.

## CNN product

Use **`pkbmodMotionStampMean21`** (narrow mean) — same role as historical `stamps_tg_*_sr.npy`.
