# Plant `det_*` columns and parameter mapping

This page describes how detection filtering stages relate to columns on the matched-plants output and how to control them via the `pkbmod` CLI, `params.json`, and hardcoded constants in `stack.py`.

## Output files

- **Plants table** (`plant_matches.txt` in filesystem mode; under the Butler output patch directory in Butler mode) includes binary columns **`det_shift`**, **`det_filt`**, **`det_gird`**, **`det_final`** plus **`num_match`**, **`min_dist_r`**, **`min_dist_v`**, **`flux`**, **`snr`**, etc.
- **`plant_matches.detection_matches.txt`** (same basename, `.detection_matches.txt`): long-form join rows with **`detection_type`** for each plant–detection pair.

Naming note: **`det_gird`** is the identifier used in **`stack.py`** (likely shorthand for “grid” / positional refinement). Older notes may mention **`det_clust`** as a plant column; the current pipeline uses **`det_gird`** and **`det_final`**, not **`det_clust`**, on the plants table.

## What each `det_*` column means

For each stage, **`summarize_plant_matches`** sets **`det_*` = 1** for a plant if **at least one** detection in that stage’s catalogue lies within **`dist_max`** pixels (spatial) and **`dist_rate_max`** in rate space (difference between detector motion rate and planted rate).

| Column       | Candidate subset |
|-------------|------------------|
| **`det_shift`** | All rows after initial shift-and-stack and **positive flux** only (`trim_negative_flux`). |
| **`det_filt`**  | Rows that also pass **brightness template** filtering and **`peak_offset_max`** stamping. |
| **`det_gird`**  | Cluster representatives after **predictive line clustering**, then **`trim_snr`**. |
| **`det_final`** | Final list written to **`sns_*_detections.txt`** after optional position-grid refinement; with **`position_filter` disabled** in `stack.run`, **`det_final`** matches **`det_gird`**. |

## Pipeline stages and controls

Parameters are merged in **`cli._apply_stack_params_from_args`** into **`StackParams`**, saved to **`params.json`**, and passed into **`stack.run`** as a dict unless noted otherwise.

### Preprocessing (before stacking)

| Effect | Control |
|--------|---------|
| Mask bit planes treated as bad for stacking | **`--flagkeys`** (path to `flagkeys` file or comma-separated names) → stored as **`badflags`** |
| Pixels with variance above median × factor | **`--variance-trim`** → **`variance_trim`** (applied when building **`stack_inputs`**, e.g. **`mask_variance`**) |

### **`det_shift`** — initial catalogue

| Effect | Control |
|--------|---------|
| Minimum stacked SNR per pixel/rate before entering top‑k merge | **`--min_snr`** → **`min_snr`** |
| Number of highest-SNR hypotheses kept per pixel across rates | **`--n-keep`** → **`n_keep`** |
| Spacing of motion hypotheses on the grid | **`--rate_fwhm_grid_step`** → **`rate_fwhm_grid_step`** |
| Kernel choice (negative-well vs alternate) | **`--dontUseNegativeWell`** (**inverted**) → **`use_negative_well`** |
| Convolution footprint | **`--kernel-width`** → **`kernel_width`** |
| Use Gaussian kernel vs PSF-based kernel | **`--use-gaussian-kernel`** → **`use_gaussian_kernel`** |
| Stack/array numeric dtype | **`--float-precision`** `16`\|`32`** → **`stack.run(..., dtype=...)`** |
| Brightness clustering / tiling (implementation) | **`--low-mem`**, **`--low-mem-tile-w`** |

There is **no** separate CLI flag for **`trim_negative_flux`** (non-positive flux discarded).

### **`det_filt`**

| Effect | Control |
|--------|---------|
| Multi-scale template match around estimated flux (**10** steps, **0.85–1.15×** nominal flux) | **Hardcoded** in **`stack.run`** (`brightness_filter_fast` kwargs); adjust in code |
| Stamp peak must lie within **`peak_offset_max`** px of stamp center | **`--peak-offset-max`** → **`peak_offset_max`** |

### **`det_gird`**

| Effect | Control |
|--------|---------|
| Tolerance along predictive line statistic | **`--clust-dist-lim`** → **`dist_lim`** |
| Minimum cluster size to retain a representative | **`--clust-min-samp`** → **`min_samp`** |
| SNR cutoff on clustered representatives | **`--trim-snr`** → **`trim_snr`** |
| Neighbour search radius (pixels) before line test | **`init_select_proc_distance=60`** — **Hardcoded** in **`stack.run`** |

### **`det_final`**

When **`stack.run`** skips **`position_filter`**, **`det_final`** indexes match **`det_gird`**. Grid search parameters (**`n_offsets`**, etc.) are only relevant if that block is re-enabled in **`stack.py`**.

## Plant ↔ detection distance thresholds (**all** `det_*` columns)

Spatial and rate matching use **`dist_max`** and **`dist_rate_max`** from **`StackParams`**. **`--dist-max`** (default **`4.0`** pixels) and **`--dist-rate-max`** (default **`60.0`**, same units as plant **`rate_x` / `rate_y`**) merge into **`params.json`** like other SNS options.

## Quick reference table

| `det_*`   | CLI / params |
|-----------|----------------|
| **`det_shift`** | **`--min-snr`, `--n-keep`, `--rate_fwhm_grid_step`, `--dontUseNegativeWell`, `--kernel-width`, `--use-gaussian-kernel`, `--variance-trim`, `--flagkeys`, `--float-precision`, `--low-mem`, `--low-mem-tile-w`** |
| **`det_filt`**  | **`--peak-offset-max`** + brightness scale grid in **`stack.run`** |
| **`det_gird`**  | **`--clust-dist-lim`, `--clust-min-samp`, `--trim-snr`** + hardcoded clustering radius |
| **`det_final`** | Same catalogue as **`det_gird`** when position filter off |
| **Any flag = 1** | **`--dist-max`, `--dist-rate-max`** (also in **`params.json`**) |

## Butler vs filesystem

Filesystem and Butler modes both call **`_apply_stack_params_from_args`** before **`stack.run`**. **`stamps-butler`** uses detection lists and **`params.json`** beside the detection file but does **not** re-run this detection pipeline.
