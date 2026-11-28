"""Command line interface: run the search on FITS files, without a Butler."""

from __future__ import annotations

import logging
import os
import sys
import textwrap
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path
from typing import Sequence

import numpy as np

from .params import DEFAULT_BAD_FLAGS, StackParams, read_flag_list_from_file

__all__ = ["build_parser", "main"]

APP_NAME = "pkbmod"

logger = logging.getLogger(__name__)


def load_badflags(flagkeys: str) -> list[str]:
    """Return mask plane names from a file or a comma-separated list.

    Parameters
    ----------
    flagkeys : `str`
        Path of a file with one mask plane name per line, or the names
        separated by commas.

    Returns
    -------
    badflags : `list` [`str`]
        The mask plane names.
    """
    if Path(flagkeys).is_file():
        return read_flag_list_from_file(flagkeys)
    if "/" in flagkeys or flagkeys.endswith(".dat"):
        logger.warning("Flagkeys file not found: %s (cwd=%s)", flagkeys, os.getcwd())
    return [flag.strip() for flag in flagkeys.split(",") if flag.strip()]


def configure_cli_logging(level_name: str, filename: str, *, no_tty: bool = False) -> None:
    """Send log records to a file and, optionally, to the terminal.

    Parameters
    ----------
    level_name : `str`
        Lowest level written to the file. The terminal shows this level
        or INFO, whichever is higher.
    filename : `str`
        Log file, appended to.
    no_tty : `bool`, optional
        Do not log to the terminal.
    """
    file_level = getattr(logging, level_name.upper(), logging.INFO)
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

    file_handler = logging.FileHandler(filename, mode="a", encoding="utf-8")
    file_handler.setLevel(file_level)
    file_handler.setFormatter(file_formatter)
    root.addHandler(file_handler)

    if not no_tty:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setLevel(stream_level)
        stream_handler.setFormatter(stream_formatter)
        root.addHandler(stream_handler)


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


def build_parser() -> ArgumentParser:
    """Build the command line parser.

    Returns
    -------
    parser : `argparse.ArgumentParser`
        Parser for the ``pkbmod`` command.
    """
    parser = ArgumentParser(
        prog=APP_NAME,
        description="Shift-and-stack search for moving objects in a set of images.",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str,
        help="Configure the logging level.",
        choices=logging.getLevelNamesMapping().keys(),
    )
    parser.add_argument("--no-tty", default=False, action="store_true", help="Do not log to the terminal.")
    parser.add_argument(
        "--flagkeys",
        default=",".join(DEFAULT_BAD_FLAGS),
        type=str,
        help="File with list or comma-separated mask plane names.",
    )
    parser.add_argument(
        "--clust-dist-lim",
        default=4.0,
        type=float,
        help="maximum distance between candidate and linear motion",
    )
    parser.add_argument(
        "--clust-min-samp",
        default=2,
        type=int,
        help="minimum number of clustered detections required",
    )
    parser.add_argument(
        "--dontUseNegativeWell",
        action="store_true",
        default=False,
        help="Do not use the negative well as a detection criterion",
    )
    parser.add_argument("--kernel-width", type=int, default=14, help="Width of the psf kernel")
    parser.add_argument(
        "--min_snr",
        type=float,
        default=4.5,
        help="Minimum SNR to be considered a detection",
    )
    parser.add_argument(
        "--trim-snr",
        default=5.5,
        type=float,
        help="After clustering, trim candidates with SNR below this value",
    )
    parser.add_argument(
        "--n-keep",
        default=4,
        type=int,
        help="For each pixel examine the n-keep rates with highest SNR",
    )
    parser.add_argument(
        "--peak-offset-max",
        default=4.0,
        type=float,
        help="max distance between peak and centre of stamp",
    )
    parser.add_argument(
        "--dist-max",
        type=float,
        default=4.0,
        help=(
            "Max pixel distance (planted x0/y0 vs detection) "
            "for a plant-detection association and det_* match flags."
        ),
    )
    parser.add_argument(
        "--dist-rate-max",
        type=float,
        default=60.0,
        help=(
            "Max Euclidean separation in rate space (planted rate vs "
            "detection rate grid) for association, in pixels per day."
        ),
    )
    parser.add_argument(
        "--rate_fwhm_grid_step",
        default=0.75,
        type=float,
        help="width of rate grid steps in units of FWHM",
    )
    parser.add_argument(
        "--use-gaussian-kernel",
        action="store_true",
        default=False,
        help="Don't use a PSF model file, build kernel using guassian.",
    )
    parser.add_argument(
        "--low-mem",
        action="store_true",
        default=False,
        help="Use low-memory shift-and-stack implementation.",
    )
    parser.add_argument(
        "--low-mem-tile-w",
        type=int,
        default=512,
        help="X-axis tile width used by low-memory top-k merge.",
    )
    parser.add_argument(
        "--variance-trim",
        default=1.3,
        type=float,
        help="factor above median variance to mask pixels",
    )
    parser.add_argument(
        "--sat-dilate-pixels",
        type=int,
        default=2,
        help="Grow SAT mask by N pixels in all directions; 0 disables.",
    )
    parser.add_argument(
        "--float-precision",
        type=int,
        choices=[16, 32],
        default=32,
        help="Floating-point precision for arrays and tensors.",
    )

    subparsers = parser.add_subparsers(dest="mode", required=True)
    fsargs = subparsers.add_parser(
        "filesystem",
        help="Find inputs in a directory tree of FITS files",
        formatter_class=ArgumentDefaultsHelpFormatter,
        description=textwrap.dedent(
            f"""\
            Inputs are read from BASE_DIR/COLLECTIONS/DAY_OBS/CHIP and, unless
            --output-dir is given, results, parameters and the log are written
            to BASE_DIR/{APP_NAME}/DAY_OBS/results_CHIP."""
        ),
    )
    fsargs.add_argument("day_obs", type=str, help="day_obs sub-directory to process")
    fsargs.add_argument("chip", type=str, help="chip sub-directory of DAY_OBS to process")
    fsargs.add_argument(
        "--base-dir",
        required=True,
        metavar="BASE_DIR",
        help="Root directory of the data tree.",
    )
    fsargs.add_argument(
        "--collections",
        type=str,
        default="DIFFS",
        help="name of collection/sub-dir with warps to stack",
    )
    fsargs.add_argument(
        "--dataset-type",
        type=str,
        default="diff_directWarp",
        help="dataset type of difference images to stack",
    )
    fsargs.add_argument(
        "--bitmask-filename",
        type=str,
        help="The bitmask used with these data (omit to read keys from mask extension).",
    )
    fsargs.add_argument(
        "--output-dir",
        type=str,
        help="Directory for results, parameters and the log.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ``pkbmod`` command.

    Parameters
    ----------
    argv : `~collections.abc.Sequence` [`str`], optional
        Command line arguments; defaults to ``sys.argv[1:]``.
    """
    args = build_parser().parse_args(argv)

    run_dtype = np.float16 if args.float_precision == 16 else np.float32
    args.badflags = load_badflags(args.flagkeys)

    if args.output_dir:
        output_path = Path(args.output_dir)
    else:
        output_path = Path(args.base_dir) / APP_NAME / args.day_obs / f"results_{args.chip}"
    output_path.mkdir(parents=True, exist_ok=True)

    log_filename = output_path / "log.txt"
    configure_cli_logging(args.log_level, str(log_filename), no_tty=args.no_tty)
    logger.debug("Args: %r", args)
    params_filename = output_path / "params.json"
    results_filename = output_path / f"sns_{args.day_obs}_c{args.chip}_detections.txt"
    plants_match_filename = output_path / "plant_matches.txt"
    logger.info("Saving parameters to %s", params_filename)
    logger.info("Saving results to %s", results_filename)
    logger.info("Saving matched plants to %s", plants_match_filename)
    logger.info("Saving log to %s", log_filename)

    stack_params = StackParams(str(params_filename))
    _apply_stack_params_from_args(stack_params, args)
    stack_params.save()

    # Imported here so that ``--help`` does not have to load torch.
    from . import search
    from .fits_data_model import ExtractedDataModel

    data_model = ExtractedDataModel(
        base_dir=args.base_dir,
        collections=args.collections,
        day_obs=args.day_obs,
        chip=args.chip,
        dataset_type=args.dataset_type,
        bitmask_filename=args.bitmask_filename,
        data_dtype=run_dtype,
    )
    data_model.mask_variance(stack_params.variance_trim)
    stack_inputs = data_model.pack_inputs()
    data_model.close()

    search.run(
        stack_inputs=stack_inputs,
        stack_params=dict(stack_params),
        results_filename=str(results_filename),
        plant_matches_filename=str(plants_match_filename),
        low_mem=args.low_mem,
        low_mem_tile_w=args.low_mem_tile_w,
        dtype=run_dtype,
    )


if __name__ == "__main__":
    main()
