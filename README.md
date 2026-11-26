# pkbmod

Predictive Clustering Kernel-Based Moving Object Detection.

## CLI

```bash
python cli.py --help
```

Butler shift-and-stack and motion stamps remain available as CLI modes (`butler`, `stamps-butler`).

## Gen3 PipelineTask / BPS

First-class LSST tasks (search + CNN motion stamps):

- Setup: `source /arc/projects/NewHorizons/env.sh` (runs `setup -r $PKBMOD_SRC`)
- Docs: [`docs/pipetask.md`](docs/pipetask.md)
- Pipeline: [`pipelines/PkbmodSearchAndStamps.yaml`](pipelines/PkbmodSearchAndStamps.yaml)
- Plants: visit-level `sso_injection_catalog` (NH); science input any `ExposureF`
- BPS example (may be stale vs NH cutover): `/arc/projects/NewHorizons/ctrl_bps_canfar/examples/nh_pkbmod_patch.yaml`
