# Plant `det_*` columns and parameter mapping

The search (`pkbmod.search.run`) reduces its list of candidates in stages. The
plant table records, for each injected source, whether a candidate matching it
was still present after each stage. This page relates those columns to the
stages and to the parameters that control them.

Parameters are given as command line options of `pkbmod` or as config fields
of `PkbmodStackTask`; both end up in the same parameter dictionary
(`pkbmod.params.StackParams`), which is written to `params.json` by the command
line and to `pkbmodStackParams` by the task.

## Outputs

| Content | Command line | PipelineTask |
|---------|--------------|--------------|
| Plant table | `plant_matches.txt` | `pkbmodPlantMatches` |
| Matched pairs | `plant_matches.detection_matches.txt` | `pkbmodDetectionMatches` |

The plant table has the binary columns `det_shift`, `det_bright`, `det_peak`,
`det_pvar`, `det_clust`, `det_snr` and `det_pos`, and `num_match`,
`min_dist_r`, `min_dist_v`, `flux` and `snr`. The last five refer to the final
stage, `det_pos`. The matched-pairs table has one row per pair of plant and
candidate, with the stage in `detection_type`.

## What each `det_*` column means

A column is 1 for a plant if at least one candidate that survived that stage
lies within `dist_max` pixels of it and within `dist_rate_max` of its rate
(pixels per day). Each stage works on the survivors of the one before.

| Column | Candidates |
|--------|------------|
| `det_shift` | The initial shift-and-stack list, with positive flux only. |
| `det_bright` | Those that pass the brightness test. |
| `det_peak` | Those whose stacked cutout peaks within `peak_offset_max` pixels of its centre. |
| `det_pvar` | Those whose variance cutout passes the same test. |
| `det_clust` | One representative per cluster from the predictive line clustering. |
| `det_snr` | Those with SNR of at least `trim_snr`. |
| `det_pos` | Those that pass the position filter. These are the detections reported. |

## Stages and controls

Names are config fields; the command line option is given where it differs
from the field name with `--` and hyphens.

### Preparing the images

| Effect | Control |
|--------|---------|
| Mask planes excluded from the search | `badflags` (`--flagkeys`, a comma-separated list or a file with one name per line) |
| Pixels with variance above this factor times the image median are flagged | `variance_trim` |
| Growth of the saturation mask, in pixels | `sat_dilate_pixels` |
| Array precision | `float_precision` |

Pixels that are not finite, above 8000 or below -10000 are also flagged
(`pkbmod.stack_inputs`).

### `det_shift`

| Effect | Control |
|--------|---------|
| Minimum SNR of a stacked pixel | `min_snr` (`--min_snr`) |
| Number of rates kept per pixel | `n_keep` |
| Spacing of the grid of rates, in units of the FWHM | `rate_fwhm_grid_step` (`--rate_fwhm_grid_step`) |
| Detection kernel with a negative well | `use_negative_well` (off with `--dontUseNegativeWell`) |
| Kernel width in pixels | `kernel_width` |
| Gaussian kernel instead of the PSF | `use_gaussian_kernel` |
| Tiled, low-memory merge | `low_mem`, `low_mem_tile_w` |

The range of the grid of rates is derived from the rates of the injected
sources.

### `det_bright`

The test scales a template over 10 steps from 0.85 to 1.15 times the measured
flux. These values are fixed in `search.run`.

### `det_peak` and `det_pvar`

| Effect | Control |
|--------|---------|
| Largest offset of the cutout peak from its centre, in pixels | `peak_offset_max` |

### `det_clust`

| Effect | Control |
|--------|---------|
| Tolerance of the predictive line test | `dist_lim` (`--clust-dist-lim`) |
| Minimum number of members of a cluster | `min_samp` (`--clust-min-samp`) |

The radius within which neighbours are considered, 60 pixels, is fixed in
`search.run`.

### `det_snr`

| Effect | Control |
|--------|---------|
| Minimum SNR after clustering | `trim_snr` |

### `det_pos`

The position filter uses a grid of 11 offsets, fixed in `search.run`.

## Matching plants to candidates

| Effect | Control |
|--------|---------|
| Largest separation in pixels | `dist_max` |
| Largest separation in rate, in pixels per day | `dist_rate_max` |

## Defaults

The command line and the task have different defaults for three parameters.

| Parameter | Command line | `PkbmodStackTask` |
|-----------|--------------|-------------------|
| `dist_lim` | 4.0 | 5.0 |
| `rate_fwhm_grid_step` | 0.75 | 0.4 |
| `low_mem_tile_w` | 512 | 256 |
