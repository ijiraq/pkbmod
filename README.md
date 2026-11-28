# pkbmod

Predictive Clustering Kernel-Based Moving Object Detection: a shift-and-stack
search for moving objects in a set of single-visit images.

The package has two layers.

- **The search** works on plain arrays and FITS files. It needs `numpy`,
  `scipy`, `astropy` and `torch`, and no LSST software.
- **`pkbmod.tasks`** wraps the search in two LSST `PipelineTask`s that read
  their inputs from a Butler. This is the only part that needs the LSST
  Science Pipelines.

```
python/pkbmod/
    search.py, sns_utils.py, sns_data.py    the search
    motion_stamps.py                        cutouts of candidates
    plants.py, detection_frame.py           injected sources, sky positions
    params.py, stack_inputs.py              parameters, image preparation
    fits_data_model.py, cli.py              FITS input and command line
    tasks/                                  PipelineTasks (LSST only)
pipelines/PkbmodSearchAndStamps.yaml        pipeline of the two tasks
ups/pkbmod.table                            EUPS dependencies
tests/                                      pytest tests on synthetic data
```

## Searching FITS files

```bash
pkbmod filesystem DAY_OBS CHIP --base-dir BASE_DIR
```

or `python -m pkbmod ...`. Inputs are read from
`BASE_DIR/COLLECTIONS/DAY_OBS/CHIP/` and results are written to
`BASE_DIR/pkbmod/DAY_OBS/results_CHIP/` unless `--output-dir` is given. See
`pkbmod --help` and `pkbmod filesystem --help` for the options, and
[`docs/det_columns.md`](docs/det_columns.md) for how they affect each stage of
the search.

The input directory holds, for each six-digit visit number `VISIT`:

| File | Content |
|------|---------|
| `DATASETTYPE_VISIT_CHIP.fits` | Image, mask and variance in HDUs 1 to 3, with a WCS in the image header and the mask plane bits as `MP_*` keywords in the mask header (the layout of an LSST exposure file). |
| `DATASETTYPE_VISIT_CHIP.psf.fits` | Image of the PSF in the primary HDU. |
| `properties_CHIP.txt` | One row per visit with a commented header naming the columns `visit`, `mjd` (start of exposure), `fwhm` (pixels) and `exposure_time` (seconds). |
| `DATASETTYPE_VISIT_CHIP.plantList` | For the first visit only: sources injected into the images, with a commented header naming `ra`, `dec` (degrees), `rate_ra`, `rate_dec` (arcsec per hour), `mag` and optionally `index`. Lists in the directories of other chips of the same `DAY_OBS` are read as well. |

`COLLECTIONS` defaults to `DIFFS` and `DATASETTYPE` to `diff_directWarp`.

The search takes its grid of rates of motion from the injected sources, so at
least two of them are needed.

## Searching Butler datasets

See [`docs/pipetask.md`](docs/pipetask.md).

## Installing

In an LSST stack, as an EUPS package:

```bash
setup -r ${PKBMOD_SRC}      # sets PKBMOD_DIR
cd ${PKBMOD_DIR} && scons   # writes version.py and bin/pkbmod, runs the tests
```

Without LSST software:

```bash
pip install ${PKBMOD_SRC}
```

## Testing

```bash
pytest tests
```

The tests of `pkbmod.tasks` need the LSST Science Pipelines; the others do not.
`tests/test_core_imports.py` checks that the search runs when `lsst` cannot be
imported.
