from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
import logging
import numpy as np
import os
import sys
import textwrap
from pathlib import Path
from data_models import StackParams
from data_models import read_flag_list_from_file
import stack

APP_NAME = 'pkbmod'
EXTENSION_WITH_WCS = 1
_PKG_DIR = Path(__file__).resolve().parent
_DEFAULT_FLAGKEYS = _PKG_DIR / "data" / "flagkeys_nh.dat"

logger = logging.getLogger(__name__)


def resolve_flagkeys_path(flagkeys: str) -> Path:
    """Resolve --flagkeys relative to cwd, then the package directory."""
    path = Path(flagkeys)
    if path.is_file():
        return path.resolve()
    pkg_path = _PKG_DIR / path
    if pkg_path.is_file():
        return pkg_path
    return path


def load_badflags(flagkeys: str) -> list[str]:
    """Load mask plane names from a file path or comma-separated list."""
    flagkeys_path = resolve_flagkeys_path(flagkeys)
    if flagkeys_path.is_file():
        return read_flag_list_from_file(flagkeys_path)
    if "/" in flagkeys or flagkeys.endswith(".dat"):
        logger.warning(
            "Flagkeys file not found: %s (cwd=%s, package=%s)",
            flagkeys,
            os.getcwd(),
            _PKG_DIR,
        )
    return [f.strip() for f in flagkeys.split(",") if f.strip()]


def configure_cli_logging(level_name: str, filename: str, *, no_tty: bool = False) -> None:
    """Configure the *root* logger so library ``logging.getLogger(__name__)`` records propagate.

    - **File**: receives every record at or above ``--log-level`` (the usual behavior).
    - **stderr**: receives INFO and above, or only stricter levels if ``--log-level`` is
      above INFO (e.g. WARNING → stderr shows WARNING+ only). Disabled with ``--no-tty``.
    """
    file_level = getattr(logging, level_name.upper(), logging.INFO)
    # At least INFO on the console unless user chose something stricter
    stream_level = max(logging.INFO, file_level)

    file_formatter = logging.Formatter(
        "%(asctime)s %(filename)s:%(lineno)d %(module)-12s: %(levelname)-8s %(message)s"
    )
    stream_formatter = logging.Formatter(
        "%(asctime)s %(filename)s:%(lineno)d %(module)s.%(funcName)s: %(levelname)-8s %(message)s"
    )

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    fh = logging.FileHandler(filename, mode="a", encoding="utf-8")
    fh.setLevel(file_level)
    fh.setFormatter(file_formatter)
    root.addHandler(fh)

    if not no_tty:
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(stream_level)
        sh.setFormatter(stream_formatter)
        root.addHandler(sh)


def _apply_stack_params_from_args(stack_params: StackParams, args) -> None:
    stack_params.use_negative_well = not args.dontUseNegativeWell
    stack_params.kernel_width = args.kernel_width
    stack_params.use_gaussian_kernel = args.use_gaussian_kernel
    stack_params.min_snr = args.min_snr
    stack_params.rate_fwhm_grid_step = args.rate_fwhm_grid_step
    stack_params.n_keep = args.n_keep
    stack_params.dist_lim = args.clust_dist_lim
    stack_params.min_samp = args.clust_min_samp
    stack_params.trim_snr = args.trim_snr
    stack_params.dist_lim_x = 4
    stack_params.dist_lim_y = 6
    stack_params.peak_offset_max = args.peak_offset_max
    stack_params.dist_max = args.dist_max
    stack_params.dist_rate_max = args.dist_rate_max
    stack_params.variance_trim = args.variance_trim
    stack_params.sat_dilate_pixels = args.sat_dilate_pixels
    stack_params.badflags = args.badflags


def main():
    parser = ArgumentParser(
        formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument('--log-level', default='INFO',
                        type=str,
                        help="Configure the logging level.",
                        choices=logging.getLevelNamesMapping().keys())
    parser.add_argument('--no-tty', default=False, action='store_true')
    parser.add_argument(
        '--flagkeys',
        default=str(_DEFAULT_FLAGKEYS),
        type=str,
        help='File with list or comma-separated mask plane names.',
    )
    parser.add_argument(
        '--clust-dist-lim',
        default=4.0,
        help="maximum distance between candidate and linear motion",
        type=float)
    parser.add_argument(
        '--clust-min-samp',
        default=2,
        type=int,
        help="minimum number of clustered detections required")
    parser.add_argument('--dontUseNegativeWell',
                        action='store_true',
                        default=False,
                        help="Use negative well as detection criterion")
    parser.add_argument('--kernel-width',
                        type=int,
                        default=14,
                        help="Width of the psf kernel",)
    parser.add_argument('--min_snr',
                        type=float,
                        default=4.5,
                        help="Minimum SNR to be considered a detection")
    parser.add_argument(
        '--trim-snr',
        help="After clustering, trim candidates with SNR below this value",
        default=5.5, type=float)
    parser.add_argument(
        '--n-keep',
        help="For each pixel examine the n-keep rates with highest SNR",
        default=4, type=int)
    parser.add_argument(
        '--peak-offset-max',
        help="max distance between peak and centre of stamp",
        default=4.0, type=float)
    parser.add_argument(
        '--dist-max',
        type=float,
        default=4.0,
        help=(
            "Max pixel distance (planted x0/y0 vs detection) "
            "for a plant-detection association and det_* match flags."
        ),
    )
    parser.add_argument(
        '--dist-rate-max',
        type=float,
        default=60.0,
        help=(
            "Max Euclidean separation in rate space (planted rate vs "
            "detection rate grid) for association; units match StackParams.rate_x/y."
        ),
    )
    parser.add_argument(
        '--rate_fwhm_grid_step',
        help="width of rate grid steps in units of FWHM",
        default=0.75, type=float)
    parser.add_argument(
        '--read-from-params',
        action='store_true',
        default=False,
        help=(f'Read from ROOT_DIR/{APP_NAME}/params.txt and '
              'ignore command line inputs'))
    parser.add_argument(
        '--use-gaussian-kernel',
        action='store_true',
        default=False,
        help="Don't use a PSF model file, build kernel using guassian.")
    parser.add_argument(
        '--low-mem',
        action='store_true',
        default=False,
        help="Use low-memory shift-and-stack implementation.")
    parser.add_argument(
        '--low-mem-tile-w',
        type=int,
        default=512,
        help="X-axis tile width used by low-memory top-k merge.")
    parser.add_argument('--variance-trim', default=1.3, type=float,
                        help="factor above median variance to mask pixels",
                        )
    parser.add_argument(
        '--sat-dilate-pixels',
        type=int,
        default=2,
        help="Grow SAT mask by N pixels in all directions; 0 disables.",
    )
    parser.add_argument(
        '--float-precision',
        type=int,
        choices=[16, 32],
        default=32,
        help="Floating-point precision for CLI workflow arrays/tensors.")

    sp = parser.add_subparsers(dest='mode')

    fsargs = sp.add_parser('filesystem', help="Find inputs in pre-defined filesystem paths",
                           formatter_class=ArgumentDefaultsHelpFormatter,
                           )
            # If --rt is used, {APP_NAME} will be replaced with rt{APP_NAME}
    fsargs.add_argument('day_obs', type=int, help='day_obs', default=20240811)
    fsargs.add_argument('chip', type=int, help='Chip')
    fsargs.add_argument('--collections',
                        type=str,
                        help="name of collection/sub-dir with warps to stack")
    fsargs.add_argument('--dataset-type', type=str,
                        help="dataset type of difference images to stack")
    fsargs.add_argument('--rt', action='store_true',
                        default=False,
                        help='Run on the reverse time diff images instead.')
    fsargs.add_argument('--base-dir',
                        default="/arc/projects/NewHorizons/HSC_2024/",
                        help=textwrap.dedent(f"""\
            BASE_DIR is the file system path to the data storage directory.
            Path for inputs and outputs are logically given by .......\n
            warps: BASE_DIR/COLLECTIONS/DAY_OBS/CHIP ........... \n
            properties: BASE_DIR/COLLECTIONS/DAY_OBS/CHIP ........... \n
            results: BASE_DIR/{APP_NAME}/DAY_OBS/CHIP/sns_DAY_OBS_cCHIP_detections.txt ........... \n
            inputs: BASE_DIR/{APP_NAME}/DAY_OBS/CHIP/params.json ........... \n
            log: BASE_DIR/{APP_NAME}/DAY_OBS/CHIP/log.txt files to ........
            """),
                        metavar='BASE_DIR')
    fsargs.set_defaults(collections="DIFFS",
                        dataset_type="diff_directWarp")
    fsargs.add_argument('--bitmask-filename', type=str,
                        help=('The bitmask used with these data. '
                              '(ommit to read keys from mask extension.)'))

    args = parser.parse_args()

    # what level of floating point to use (float16 to lower memory footprint)
    run_dtype = np.float16 if args.float_precision == 16 else np.float32

    badflags = load_badflags(args.flagkeys)
    args.badflags = badflags

    # add mode specific args and set the model
    if args.mode == 'filesystem':
        from data_models import ExtractedDataModel as DataModel
        data_model_args = {'day_obs': args.day_obs,
                           'collections': args.collections,
                           'dataset_type': args.dataset_type,
                           'bitmask_filename': args.bitmask_filename,
                           'data_dtype': run_dtype,
                           'chip': args.chip,
                           'base_dir': args.base_dir,
                           }
        output_path = "/".join([f"{data_model_args['base_dir']}",
                                f"{APP_NAME}",
                                f"{data_model_args['day_obs']}",
                                f"results_{data_model_args['chip']}"])
        os.makedirs(output_path, exist_ok=True)
        results_basename = f"sns_{args.day_obs}_c{args.chip}_detections.txt"

        logfilname = f"{output_path}/log.txt"
        configure_cli_logging(args.log_level, logfilname, no_tty=args.no_tty)
        logger.debug("Args: %r", args)
        params_filename = f"{output_path}/params.json"
        results_filename = f"{output_path}/{results_basename}"
        plants_match_filename = f"{output_path}/plant_matches.txt"
        logger.info("Saving parameters to %s", params_filename)
        logger.info("Saving results to %s", results_filename)
        logger.info("Saving matched plants to %s", plants_match_filename)

        stack_params = StackParams(params_filename)
        _apply_stack_params_from_args(stack_params, args)
        stack_params.badflags = badflags
        stack_params.save()

        logger.info("Saving log to %s", logfilname)

        data_model = DataModel(**data_model_args)
        data_model.mask_variance(stack_params.variance_trim)
        data_model.pack_inputs()

        stack.run(stack_inputs=data_model.stack_inputs,
                  stack_params=dict(stack_params),
                  results_filename=results_filename,
                  plant_matches_filename=plants_match_filename,
                  low_mem=args.low_mem,
                  low_mem_tile_w=args.low_mem_tile_w,
                  dtype=run_dtype)
        return

    parser.error("Choose a mode: filesystem")


if __name__ == '__main__':
    main()
