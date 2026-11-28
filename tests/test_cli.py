"""Tests of the command line interface."""

from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import pytest

from pkbmod import cli
from pkbmod.params import DEFAULT_BAD_FLAGS
from synthetic import BITMASK, make_stack_inputs, write_fits_tree

# Known warnings raised inside the search code itself; they are left for the
# planned review of the algorithm modules.
pytestmark = [
    pytest.mark.filterwarnings("ignore:__array_wrap__ must accept context:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:__array__ implementation doesn't accept a copy:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:Using padding='same' with even kernel lengths:UserWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning"),
]


def iter_actions(parser: argparse.ArgumentParser):
    """Yield every action of a parser and of its sub-commands."""
    for action in parser._actions:
        yield action
        if isinstance(action, argparse._SubParsersAction):
            for subparser in action.choices.values():
                yield from iter_actions(subparser)


@pytest.fixture
def root_logging():
    """Restore the root logger after the CLI has reconfigured it."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)


def test_no_default_is_an_absolute_path():
    defaults = [
        action.default
        for action in iter_actions(cli.build_parser())
        if isinstance(action.default, (str, os.PathLike))
    ]
    assert "DIFFS" in defaults
    for default in defaults:
        assert not os.path.isabs(default)
        assert not str(default).startswith("~")


def test_base_dir_is_required(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["filesystem", "20240801", "7"])
    assert "--base-dir" in capsys.readouterr().err


def test_mode_is_required():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_only_the_filesystem_mode_remains():
    subparsers = [
        action
        for action in cli.build_parser()._actions
        if isinstance(action, argparse._SubParsersAction)
    ]
    assert len(subparsers) == 1
    assert list(subparsers[0].choices) == ["filesystem"]


def test_parser_defaults():
    args = cli.build_parser().parse_args(["filesystem", "20240801", "7", "--base-dir", "data"])
    assert args.flagkeys == ",".join(DEFAULT_BAD_FLAGS)
    assert (args.day_obs, args.chip) == ("20240801", "7")
    assert (args.collections, args.dataset_type) == ("DIFFS", "diff_directWarp")
    assert args.bitmask_filename is None
    assert args.output_dir is None
    assert args.float_precision == 32


def test_load_badflags_from_list():
    assert cli.load_badflags("BAD, SAT,,NO_DATA") == ["BAD", "SAT", "NO_DATA"]
    assert cli.load_badflags(",".join(DEFAULT_BAD_FLAGS)) == list(DEFAULT_BAD_FLAGS)


def test_load_badflags_from_file(tmp_path):
    flagkeys = tmp_path / "flagkeys.dat"
    flagkeys.write_text("# planes to mask\nEDGE\nNO_DATA extra words\n")
    assert cli.load_badflags(str(flagkeys)) == ["EDGE", "NO_DATA"]


def test_search_on_fits_files(tmp_path, root_logging):
    stack_inputs = make_stack_inputs()
    # The search only uses pixels with a non-zero mask value; see
    # test_search.py.
    stack_inputs["masks"] |= np.uint32(1 << BITMASK["DETECTED"])
    base_dir = tmp_path / "data"
    write_fits_tree(base_dir, stack_inputs)
    output_dir = tmp_path / "results"

    cli.main(
        [
            "--no-tty",
            "--dontUseNegativeWell",
            "--rate_fwhm_grid_step=0.4",
            "--low-mem-tile-w=64",
            "filesystem",
            "20240801",
            "7",
            f"--base-dir={base_dir}",
            f"--output-dir={output_dir}",
        ]
    )

    assert sorted(path.name for path in output_dir.iterdir()) == [
        "log.txt",
        "params.json",
        "plant_matches.detection_matches.txt",
        "plant_matches.txt",
        "sns_20240801_c7_detections.txt",
        "sns_20240801_c7_detections_detection_frame.json",
        "sns_20240801_c7_detections_stamps.npy",
        "sns_20240801_c7_detections_var_stamps.npy",
    ]
    # Nothing is written into the data tree.
    assert [path.name for path in base_dir.iterdir()] == ["DIFFS"]

    params = json.loads((output_dir / "params.json").read_text())
    assert params["badflags"] == list(DEFAULT_BAD_FLAGS)
    assert params["use_negative_well"] is False
    assert params["rate_fwhm_grid_step"] == 0.4

    detections = (output_dir / "sns_20240801_c7_detections.txt").read_text().splitlines()
    assert len(detections) >= 2
    assert all(line.startswith("snr: ") and " ra_deg: " in line for line in detections)
    stamps = np.load(output_dir / "sns_20240801_c7_detections_stamps.npy")
    assert stamps.shape == (len(detections), 15, 15)


def test_default_output_dir_is_under_base_dir(tmp_path, root_logging):
    base_dir = tmp_path / "data"
    # There are no images, so the run stops once the outputs are set up.
    with pytest.raises(FileNotFoundError, match="No files match"):
        cli.main(["--no-tty", "filesystem", "20240801", "7", f"--base-dir={base_dir}"])
    output_dir = base_dir / "pkbmod" / "20240801" / "results_7"
    assert (output_dir / "params.json").is_file()
    assert (output_dir / "log.txt").is_file()
