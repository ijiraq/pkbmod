import gc
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.table import Table, vstack
from pathlib import Path
from torch.nn import functional
import torch
from time import perf_counter
from . import sns_data as data
from . import sns_utils as utils
from .detection_frame import detection_xy_to_radec_deg, write_detection_frame_sidecar

logger = logging.getLogger(__name__)

EXTENSION_WITH_WCS = 1
VARIANCE_MASK = 'SAT'


@dataclass
class StackResult:
    """In-memory products from :func:`run` (Butler-puttable)."""

    detections: Table
    plants: Table
    detection_matches: Table
    stamps: np.ndarray
    var_stamps: np.ndarray
    params: dict[str, Any] = field(default_factory=dict)
    detection_frame: dict[str, Any] | None = None


def detections_array_to_table(
    detections: np.ndarray,
    rates: np.ndarray,
    det_idx: np.ndarray,
    detection_frame: dict[str, Any] | None,
) -> Table:
    """Build an Astropy table matching ``sns_*_detections.txt`` columns."""
    rows = {
        "snr": [],
        "flux": [],
        "x": [],
        "y": [],
        "x_v": [],
        "y_v": [],
        "flux_snr": [],
        "iv_flux_snr": [],
        "ra_deg": [],
        "dec_deg": [],
    }
    for i in range(len(det_idx)):
        ix = int(det_idx[i])
        rx = rates[round(detections[ix, 2]), 0]
        ry = rates[round(detections[ix, 2]), 1]
        x, y = float(detections[ix, 0]), float(detections[ix, 1])
        ra_deg, dec_deg = detection_xy_to_radec_deg(detection_frame, x, y)
        rows["snr"].append(float(detections[ix, 5]))
        rows["flux"].append(float(detections[ix, 4]))
        rows["x"].append(x)
        rows["y"].append(y)
        rows["x_v"].append(float(rx))
        rows["y_v"].append(float(ry))
        rows["flux_snr"].append(float(detections[ix, 3]))
        rows["iv_flux_snr"].append(float(detections[ix, 6]))
        rows["ra_deg"].append(9999.0 if ra_deg is None else float(ra_deg))
        rows["dec_deg"].append(9999.0 if dec_deg is None else float(dec_deg))
    return Table(rows)

def _detection_rates(detections: np.ndarray,
                     rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return x/y rates of motion based on index stored in a 
    detection table."""
    rate_idx = np.round(detections[:, 2]).astype("int")
    return rates[rate_idx, 0], rates[rate_idx, 1]


def match_detections_to_plants(plants: Table,
                               detections: np.ndarray,
                               detection_indices: np.ndarray,
                               rates: np.ndarray,
                               dist_max: float,
                               dist_rate_max: float,
                               detection_type: str) -> Table:
    """Create a join table between plants and matched detections."""
    columns = {
        'index': [],
        'detection_index': [],
        'detection_type': [],
        'dist_r': [],
        'dist_v': [],
        'plant_id': [],
        'plant_ra': [],
        'plant_dec': [],
        'plant_x0': [],
        'plant_y0': [],
        'plant_rate_x': [],
        'plant_rate_y': [],
        'plant_mag': [],
        'det_x': [],
        'det_y': [],
        'det_rate_x': [],
        'det_rate_y': [],
        'det_flux': [],
        'det_snr': [],
    }

    if len(detections) == 0 or len(plants) == 0:
        return Table(columns)

    det_rx, det_ry = _detection_rates(detections, rates)
    det_x = detections[:, 0]
    det_y = detections[:, 1]

    for idx in range(len(plants)):
        dist_sq = ((plants['x0'][idx] - det_x)**2 +
                   (plants['y0'][idx] - det_y)**2)
        dist_rate_sq = ((plants['rate_x'][idx] - det_rx)**2 +
                        (plants['rate_y'][idx] - det_ry)**2)
        matched = np.where((dist_sq < dist_max**2) &
                           (dist_rate_sq < dist_rate_max**2))[0]
        for detection_index in matched:
            columns['index'].append(idx)
            columns['detection_index'].append(int(detection_indices[detection_index]))
            columns['plant_id'].append(plants['plant_id'][idx])
            columns['detection_type'].append(detection_type)
            columns['dist_r'].append(float(np.sqrt(dist_sq[detection_index])))
            columns['dist_v'].append(
                float(np.sqrt(dist_rate_sq[detection_index])))
            columns['plant_ra'].append(float(plants['ra'][idx]))
            columns['plant_dec'].append(float(plants['dec'][idx]))
            columns['plant_x0'].append(float(plants['x0'][idx]))
            columns['plant_y0'].append(float(plants['y0'][idx]))
            columns['plant_rate_x'].append(float(plants['rate_x'][idx]))
            columns['plant_rate_y'].append(float(plants['rate_y'][idx]))
            columns['plant_mag'].append(float(plants['mag'][idx]))
            columns['det_x'].append(float(det_x[detection_index]))
            columns['det_y'].append(float(det_y[detection_index]))
            columns['det_rate_x'].append(float(det_rx[detection_index]))
            columns['det_rate_y'].append(float(det_ry[detection_index]))
            columns['det_flux'].append(float(detections[detection_index, 4]))
            columns['det_snr'].append(float(detections[detection_index, 5]))

    return Table(columns)


def summarize_plant_matches(plants: Table,
                            detection_types: dict[str, np.ndarray],
                            detections: np.ndarray,
                            rates: np.ndarray,
                            dist_max: float,
                            dist_rate_max: float) -> tuple[Table, Table]:
    """Annotate plants with per-stage match flags and return a join table.

    For each plant, ``flux`` and ``snr`` are taken from the ``det_final`` match
    with highest ``det_snr`` when at least one such match exists; otherwise NaN.
    """
    for column in ["min_dist_r", "min_dist_v", "flux", "snr"]:
        plants[column] = np.nan
    for column in detection_types:
        plants[column] = 0
    plants['num_match'] = 0

    match_tables = []
    final_detection_type = next(reversed(detection_types))
    final_matches = None

    # ``detection_types`` maps stage name -> row indices into the master
    # ``detections`` table (must not shadow that array in the loop).
    master_detections = detections
    for detection_type, row_indices in detection_types.items():
        row_indices = np.asarray(row_indices, dtype=int)
        sub_detections = master_detections[row_indices]
        match_table = match_detections_to_plants(
            plants=plants,
            detections=sub_detections,
            detection_indices=row_indices,
            rates=rates,
            dist_max=dist_max,
            dist_rate_max=dist_rate_max,
            detection_type=detection_type)
        if len(match_table) > 0:
            match_tables.append(match_table)
            matched_plants = np.unique(match_table['index'])
        else:
            matched_plants = np.array([], dtype=int)
        plants[detection_type][:] = 0
        if len(matched_plants) > 0:
            plants[detection_type][matched_plants] = 1
        if detection_type == final_detection_type:
            final_matches = match_table

    if final_matches is None:
        final_matches = Table({
            'index': [],
            'plant_id': [],
            'detection_index': [],
            'detection_type': [],
            'dist_r': [],
            'dist_v': [],
            'plant_ra': [],
            'plant_dec': [],
            'plant_x0': [],
            'plant_y0': [],
            'plant_rate_x': [],
            'plant_rate_y': [],
            'plant_mag': [],
            'det_x': [],
            'det_y': [],
            'det_rate_x': [],
            'det_rate_y': [],
            'det_flux': [],
            'det_snr': [],
        })

    final_detections = master_detections[detection_types[final_detection_type]]
    if len(final_detections) > 0:
        final_rx, final_ry = _detection_rates(final_detections, rates)
        for idx in range(len(plants)):
            dist_sq = ((plants['x0'][idx] - final_detections[:, 0])**2 +
                       (plants['y0'][idx] - final_detections[:, 1])**2)
            dist_rate_sq = ((plants['rate_x'][idx] - final_rx)**2 +
                            (plants['rate_y'][idx] - final_ry)**2)
            plants['min_dist_r'][idx] = np.min(dist_sq)**0.5
            plants['min_dist_v'][idx] = np.min(dist_rate_sq)**0.5
            if len(final_matches) > 0:
                matched = final_matches['plant_id'] == plants['plant_id'][idx]
                plants['num_match'][idx] = int(np.sum(matched))
                if plants['num_match'][idx] > 0:
                    sub = final_matches[matched]
                    imax = int(np.argmax(sub['det_snr']))
                    plants['flux'][idx] = float(sub['det_flux'][imax])
                    plants['snr'][idx] = float(sub['det_snr'][imax])
    all_matches = vstack(match_tables, metadata_conflicts='silent') if match_tables else final_matches.copy()
    return plants, all_matches


def run(stack_inputs: dict, stack_params: dict,
        results_filename: str | None = None,
        plant_matches_filename: str | None = None,
        low_mem: bool = False, low_mem_tile_w: int = 256,
        dtype=np.float32) -> StackResult:
    """Given the data load and stacking parameters run the shift-and-stack
    search.

    Args:
        stack_inputs (dict): dictionary of np.arrays for stacking: datas, etc.
        stack_params (dict): parameters to use the sns search
        results_filename: optional path for ``sns_*_detections.txt`` (+ stamps)
        plant_matches_filename: optional path for plant match tables

    Returns:
        :class:`StackResult` with tables and stamp cubes (also written when
        filenames are provided).
    """
    # now map to the array variables used in rest of code
    datas = stack_inputs['datas']
    masks = stack_inputs['masks']
    variances = stack_inputs['variances']
    dmjds = stack_inputs['dmjds']
    fwhms = stack_inputs['fwhms']
    im_nums = stack_inputs['im_nums']
    psfs = stack_inputs['psfs']
    plants = stack_inputs['plants']
    bitmask = stack_inputs['bitmask']
    detection_frame = stack_inputs.get('detection_frame')

    # now define the parameters based on stackparams dictionary.
    badflags = stack_params['badflags']
    rate_fwhm_grid_step = stack_params['rate_fwhm_grid_step']
    n_keep = stack_params['n_keep']
    kernel_width = stack_params['kernel_width']
    khw = kernel_width//2
    use_gaussian_kernel = stack_params['use_gaussian_kernel']
    use_negative_well = stack_params['use_negative_well']
    peak_offset_max = stack_params['peak_offset_max']
    dist_lim = stack_params['dist_lim']
    min_samp = stack_params['min_samp']
    min_snr = stack_params['min_snr']
    trim_snr = stack_params['trim_snr']
    dist_max = stack_params['dist_max']
    dist_rate_max = stack_params['dist_rate_max']
    sat_dilate_pixels = stack_params.get('sat_dilate_pixels', 2)
    dtype = np.dtype(dtype)

    if dtype == np.float16:
        torch_dtype = torch.float16
    elif dtype == np.float32:
        torch_dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype {dtype}; use np.float16 or np.float32")

    rates = data.get_shift_rates(
        plants=plants,
        fwhms=fwhms,
        dmjds=dmjds,
        rate_fwhm_grid_step=rate_fwhm_grid_step)

    logger.debug(("Creating the convolution kernel:"
                   f" Use Guassian:{use_gaussian_kernel}"))

    kernel = data.create_kernel(
        psfs=psfs,
        dmjds=dmjds,
        rates=rates,
        useNegativeWell=use_negative_well,
        useGaussianKernel=use_gaussian_kernel,
        kernel_width=kernel_width,
        im_nums=im_nums,
        dtype=dtype)

    (A, B) = datas[0].shape

    np_datas = np.expand_dims(np.expand_dims(
        np.asarray(datas, dtype=dtype), 0), 0)
    np_variances = np.asarray(variances, dtype=dtype)
    np.reciprocal(np_variances, out=np_variances, where=np_variances != 0)
    np_inv_variances = np.expand_dims(np.expand_dims(np_variances, 0), 0)
    del np_variances
    np_masks = np.expand_dims(np.expand_dims(
        np.asarray(masks, dtype=np.uint32), 0), 0)

    if sat_dilate_pixels > 0 and VARIANCE_MASK in bitmask:
        sat_bit = np.uint32(1) << np.uint32(bitmask[VARIANCE_MASK])
        utils.dilate_sat_bitmask(np_masks, sat_bit, sat_dilate_pixels)
        logger.debug("Dilated SAT mask by %d pixels", sat_dilate_pixels)

    # (np_masks & badflags) == 0 is FALSE when masks matches a badflag value
    # ~((np_masks & badflags) == 0) is TRUE when mask matches a badflag value
    # ~((np_masks & badflags) == 0) | np.isnan(datas)
    # is TRUE when a mask matches a badflag or is nans

    # Set masked/nan pixels values to 0 to ignore in shift-and-stack
    # below is original line based on logic in comment above
    # which appears to be wrong?
    # w = np.where(~((np_masks & badmask) == 0) | np.isnan(datas))
    logging.debug("Masking the np arrays that will be used for stacking.")
    badflags = np.array([2**bitmask[flag] for flag in badflags]).sum()
    bad_pixels = (np_masks & badflags) != 0
    bad_pixels |= ~np.isfinite(np_datas)
    np.copyto(np_datas, 0.0, where=bad_pixels)
    np.copyto(np_inv_variances, 0.0, where=bad_pixels)
    np_masks[bad_pixels] = np.uint32(0)
    del bad_pixels
    # masks with 1 are GOOD pixels, 0 are BAD pixels
    np.clip(np_masks, 0, 1, out=np_masks)
    np_masks = np_masks.astype(np.uint8, copy=False)

    # using logical & value of mask > 0 if mask holds value in bits
    # w = (np_masks & badvalue > 0) | np.isnan(datas)
    # np_datas[w] = 0.0
    # np_inv_variances[w] = 0.0
    # for shift-and-stack routines masks with 1 are GOOD pixels
    # np_masks[w] = 0
    # np_masks = np.clip(np_masks, 0, 1)

    # Always use the low-memory shift-and-stack path. Keep the post-shift
    # stages in fp16 as well to reduce resident GPU memory.
    post_torch_dtype = torch.float32
    logger.debug(("Dtypes: initial_shift=%s, post_shift=%s, low_mem_tile_w=%s"),
                  torch_dtype, post_torch_dtype, low_mem_tile_w)

    # set device value based on gpu availability.
    device = data.get_device()
    # push the data to the device for tourch shift-and-stack
    logger.debug(f"Loading data onto {device}")
    datas = torch.as_tensor(np_datas, dtype=torch_dtype, device=device)
    inv_variances = torch.as_tensor(np_inv_variances,
                                    dtype=torch_dtype, device=device)
    n_im = int(datas.size()[2])

    _ = torch.rot90(kernel, k=2, dims=(3, 4))

    # convolve pixels and variances with the kernels.
    logger.info(f"Convolving {n_im} images and variances with kernel")
    for ir in range(n_im):
        datas[0, 0, ir, :, :] = torch.conv2d(
            datas[:, :, ir, :, :]*inv_variances[:, :, ir, :, :],
            kernel[:, :, ir, :, :], padding='same')
        inv_variances[0, 0, ir, :, :] = torch.conv2d(
            inv_variances[:, :, ir, :, :],
            kernel[:, :, ir, :, :]*kernel[:, :, ir, :, :],
            padding='same')

        # multiple by the mask to remove masked pixels from detection
        datas[0, 0, ir] *= np_masks[0, 0, ir]
        inv_variances[0, 0, ir] *= np_masks[0, 0, ir]

    if n_keep > len(rates):
        logger.warning((f"Number of stack rate: {len(rates)}"
                      f"is smaller than request n_keep {n_keep}. "
                      f"Only keeping {len(rates)} detections per pixel"))
        n_keep = min(n_keep, len(rates))

    logger.info("Using low-memory initial shift-and-stack stage")
    logger.debug("run_shifts_topk dtype: work=%s output=%s",
                  torch_dtype, torch_dtype)
    start_time = perf_counter()
    logger.info(f"Starting shift-and-stack")
    top_snr, top_flux_snr, top_iv_flux_snr, top_alpha, top_rate_idx = utils.run_shifts_topk(
        datas=datas,
        inv_variances=inv_variances,
        rates=rates,
        dmjds=dmjds,
        min_snr=min_snr,
        n_keep=n_keep,
        tile_w=low_mem_tile_w,
        work_dtype=torch_dtype,
        output_dtype=torch_dtype)
    
    detections = utils.topk_to_detections(
        top_snr=top_snr,
        top_flux_snr=top_flux_snr,
        top_iv_flux_snr=top_iv_flux_snr,
        top_alpha=top_alpha,
        top_rate_idx=top_rate_idx,
        rates=rates,
        dtype=dtype)
    end_time = perf_counter()
    logger.info(f"Shift and stack on {len(dmjds)} images took {end_time-start_time:.1f} seconds")
    utils.log_snr_debug_samples(
        detections=detections,
        datas=datas,
        inv_variances=inv_variances,
        dmjds=dmjds,
        rates=rates,
        n_im=n_im,
        khw=khw,
        stage="post_topk_convolved",
        run_id="post-fix",
    )
    
    del top_snr, top_flux_snr, top_iv_flux_snr, top_alpha, top_rate_idx
    del datas
    del inv_variances
    gc.collect()
    torch.cuda.empty_cache()

    # trim the flux negative sources
    detections = utils.trim_negative_flux(detections)
    det_idx = np.arange(len(detections))
    det_type = 'det_shift'
    det_types = {det_type: det_idx}
    
    # now apply the brightness filter.
    # Check n_bright_test values between test_low and
    # test_high fraction of the estimated value
    # pad the data and variance arrays
    logger.debug("Post-shift tensor dtype: %s", post_torch_dtype)
    logger.debug(f"Creating im_datas, im_masks and inv_vars with padding on shape {np_datas.shape}")
    
    im_datas = functional.pad(torch.as_tensor(np_datas,
                                              dtype=post_torch_dtype,
                                              device=device),
                              (khw, khw, khw, khw))
    im_masks = functional.pad(torch.as_tensor(np_masks,
                                              dtype=post_torch_dtype,
                                              device=device),
                              (khw, khw, khw, khw))
    inv_vars = functional.pad(
        torch.as_tensor(
            np.asarray(0.5, dtype=dtype) * np_inv_variances,
            dtype=post_torch_dtype,
            device=device), (khw, khw, khw, khw))

    # the np (no padding) versions of these arrays are no used again
    del np_datas 
    del np_inv_variances 
    del np_masks 
    gc.collect()

    c = torch.zeros_like(im_datas)
    c[0, 0, 0] = im_datas[0, 0, 0]
    cv = torch.zeros_like(inv_vars)
    cv[0, 0, 0] = inv_vars[0, 0, 0]
    cm = torch.zeros_like(im_masks)
    cm[0, 0, 0] = im_masks[0, 0, 0]

    start_time = perf_counter()
    logger.info("Staring brightness filter")
    keeps = utils.brightness_filter_fast(im_datas, inv_vars, c, cv, kernel,
                                         dmjds, rates, detections, khw, n_im,
                                         n_bright_test=10,
                                         test_high=1.15,
                                         test_low=0.85,
                                         word_dtype=post_torch_dtype)
    logger.info(f"filter took {perf_counter()-start_time:.1f} seconds")
    logger.info(f"Number of detections: {len(detections)}")
    logger.info(f"Number kept: {len(keeps)}")
    # filt_detections = np.copy(detections[keeps])
    det_idx = det_idx[keeps]
    det_type = 'det_bright'
    det_types[det_type] = det_idx
    del keeps

    # Stamps are built only for the brightness-filtered subset; row k matches
    # ``det_idx[k]`` in the master ``detections`` table.
    mean_stamps = utils.create_stamps(im_datas, im_masks,
                                      c, cm, dmjds, rates,
                                      detections[det_idx], khw)
    var_stamps = 1/utils.create_stamps(inv_vars, im_masks,
                                       cv, cm, dmjds, rates,
                                       detections[det_idx], khw)
    gc.collect()
    torch.cuda.empty_cache()

    stamps = mean_stamps
    # trim the candidates with peak offset more than peak_offset_max pixels
    start_time = perf_counter()
    logger.info("Starting peak offset filter")
    peak_keep = utils.peak_offset_filter(stamps, peak_offset_max)
    logger.info(f"Peak offset filter took: {perf_counter()-start_time:.1f} seconds")
    stamps = stamps[peak_keep]
    det_idx = det_idx[peak_keep]
    det_type = 'det_peak'
    det_types[det_type] = det_idx

    var_stamps = var_stamps[peak_keep]
    peak_keep = utils.peak_offset_filter(var_stamps, peak_offset_max)
    stamps = stamps[peak_keep]
    det_idx = det_idx[peak_keep]
    det_type = 'det_pvar'
    det_types[det_type] = det_idx
    
    logger.info(("Number of sources kept after "
                  f"brightness and peak location filtering: {len(det_idx)}."))

    save_filt_detections = False
    if save_filt_detections:
        with open('filt_detections.npy', 'wb') as han:
            np.save(han, detections[det_idx])

    # Clustering indices are into the current filt subset (parallel to stamps).
    start_time = perf_counter()
    logger.info("Starting predictive line filter.")
    clust_filt_idx = utils.predictive_line_cluster_indices(
        detections[det_idx], dmjds, dist_lim, rates, min_samp,
        init_select_proc_distance=60)
    logger.info(f"Predictive line filter took {perf_counter()-start_time:.1f} seconds")
    stamps = stamps[clust_filt_idx]
    det_idx = det_idx[clust_filt_idx]
    det_type = 'det_clust'
    det_types[det_type] = det_idx
    del clust_filt_idx
    logger.info(("Number of sources kept after "
                 f"predictive line filter: {len(det_idx)}"))    

    # trim low 'snr' detctions from all indices
    snr_trim = np.where(detections[det_idx, 5] >= trim_snr)[0]
    stamps = stamps[snr_trim]
    det_idx = det_idx[snr_trim]
    det_type = 'det_snr'
    det_types[det_type] = det_idx
    del snr_trim
    logger.info(("Number of sources kept after "
                 f"SNR trim: {len(det_idx)}"))

    if True:
        pos_filt_idx = utils.position_filter(detections[det_idx],
                                             stamps,
                                             im_datas,
                                             inv_vars,
                                             c,
                                             cv,
                                             kernel,
                                             dmjds,
                                             rates,
                                             khw,
                                             n_offsets=11)
        stamps = stamps[pos_filt_idx]
        det_idx = det_idx[pos_filt_idx]
        det_type = "det_pos"
        det_types[det_type] = det_idx
        logger.info(("Number of sources left after "
                     f"position filter: {len(det_idx)}"))

    plants, detection_matches = summarize_plant_matches(
        plants=plants,
        detection_types=det_types,
        detections=detections,
        rates=rates,
        dist_max=dist_max,
        dist_rate_max=dist_rate_max)

    logger.info(f"Numer of plants found {(plants['num_match'] > 0).sum()}")
    if plant_matches_filename:
        plants.write(plant_matches_filename,
                     format='ascii.commented_header',
                     overwrite=True)
        detection_matches_filename = (
            plant_matches_filename.rsplit('.', 1)[0] + '.detection_matches.txt'
        )
        detection_matches.write(detection_matches_filename,
                                format='ascii.commented_header',
                                overwrite=True)
        logger.info("Wrote plant/detection join table to: %s",
                     detection_matches_filename)

    order = np.argsort(detections[det_idx, 5])[::-1]
    det_idx = det_idx[order]

    c = torch.zeros_like(im_datas)
    c[0, 0, 0] = im_datas[0, 0, 0]
    cv = torch.zeros_like(inv_vars)
    cv[0, 0, 0] = inv_vars[0, 0, 0]
    cm = torch.zeros_like(im_masks)
    cm[0, 0, 0] = im_masks[0, 0, 0]
    
    stamps = utils.create_stamps(im_datas, im_masks,
                                 c, cm, dmjds, rates,
                                 detections[det_idx], khw)
    var_stamps = utils.create_stamps(inv_vars, im_masks,
                                     c, cm, dmjds, rates,
                                     detections[det_idx], khw)

    # #region agent log — compare reported SNR to raw-coadd stamp appearance
    utils.log_snr_debug_samples(
        detections=detections[det_idx],
        datas=im_datas,
        inv_variances=inv_vars,
        dmjds=dmjds,
        rates=rates,
        n_im=n_im,
        khw=khw,
        stamps=stamps,
        stage=det_type,
        run_id="post-fix",
        recompute_convolved=False,
    )
    # #endregion

    det_table = detections_array_to_table(
        detections, rates, det_idx, detection_frame
    )

    if results_filename:
        if detection_frame is not None:
            frame_sidecar = results_filename.rsplit('.', 1)[0] + '_detection_frame.json'
            write_detection_frame_sidecar(frame_sidecar, detection_frame)

        logger.info(f"Saving to: {results_filename}")
        with open(results_filename, 'w') as han:
            for row in det_table:
                han.write(
                    f"snr: {row['snr']} flux: {row['flux']} x: {row['x']} y: {row['y']} "
                    f"x_v: {row['x_v']} y_v: {row['y_v']} "
                    f"flux_snr: {row['flux_snr']} iv_flux_snr: {row['iv_flux_snr']} "
                    f"ra_deg: {row['ra_deg']} dec_deg: {row['dec_deg']}\n"
                )

        stamps_filename = results_filename.rsplit('.', 1)[0] + '_stamps.npy'
        logger.info(
            "Writing stamps to: %s. Detections are in order as specified in %s",
            stamps_filename,
            results_filename,
        )
        np.save(stamps_filename, stamps)
        stamps_filename = results_filename.rsplit('.', 1)[0] + '_var_stamps.npy'
        logger.info(
            "Writing stamps to: %s. Detections are in order as specified in %s",
            stamps_filename,
            results_filename,
        )
        np.save(stamps_filename, var_stamps)

    return StackResult(
        detections=det_table,
        plants=plants,
        detection_matches=detection_matches,
        stamps=np.asarray(stamps),
        var_stamps=np.asarray(var_stamps),
        params=dict(stack_params),
        detection_frame=detection_frame,
    )
