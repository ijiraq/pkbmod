"""Check that the search runs without the LSST Science Pipelines.

Everything outside `pkbmod.tasks` has to work on plain FITS files in an
environment that has no ``lsst`` package. Each check runs in a new
interpreter in which importing ``lsst`` fails.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

from synthetic import BITMASK, make_stack_inputs, write_fits_tree

CORE_MODULES = (
    "pkbmod",
    "pkbmod.cli",
    "pkbmod.detection_frame",
    "pkbmod.fits_data_model",
    "pkbmod.motion_stamps",
    "pkbmod.params",
    "pkbmod.plants",
    "pkbmod.search",
    "pkbmod.sns_data",
    "pkbmod.sns_utils",
    "pkbmod.stack_inputs",
)

BLOCK_LSST = textwrap.dedent(
    """
    import sys

    class BlockLsst:
        def find_spec(self, name, path=None, target=None):
            if name == "lsst" or name.startswith("lsst."):
                raise ModuleNotFoundError(f"import of {name} is blocked", name=name)
            return None

    sys.meta_path.insert(0, BlockLsst())
    """
)


def run_without_lsst(code: str, *args: str) -> subprocess.CompletedProcess:
    """Run Python code in an interpreter that cannot import ``lsst``."""
    return subprocess.run(
        [sys.executable, "-W", "ignore", "-c", BLOCK_LSST + textwrap.dedent(code), *args],
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_block_stops_lsst_imports():
    completed = run_without_lsst("import lsst.geom")
    assert completed.returncode != 0
    assert "import of lsst is blocked" in completed.stderr


def test_core_modules_import_without_lsst():
    completed = run_without_lsst(
        """
        import importlib

        for name in sys.argv[1:]:
            importlib.import_module(name)
        """,
        *CORE_MODULES,
    )
    assert completed.returncode == 0, completed.stderr


def test_core_modules_are_all_listed():
    package_dir = Path(__file__).parents[1] / "python" / "pkbmod"
    modules = {f"pkbmod.{path.stem}" for path in package_dir.glob("*.py") if not path.stem.startswith("__")}
    modules -= {"pkbmod.version"}
    assert modules == set(CORE_MODULES) - {"pkbmod"}


def test_tasks_need_lsst():
    completed = run_without_lsst("import pkbmod.tasks")
    assert completed.returncode != 0
    assert "is blocked" in completed.stderr


def test_search_on_fits_files_without_lsst(tmp_path):
    stack_inputs = make_stack_inputs()
    # The search only uses pixels with a non-zero mask value; see
    # test_search.py.
    stack_inputs["masks"] |= np.uint32(1 << BITMASK["DETECTED"])
    base_dir = tmp_path / "data"
    write_fits_tree(base_dir, stack_inputs)
    output_dir = tmp_path / "results"

    completed = run_without_lsst(
        """
        from pkbmod.cli import main

        main(sys.argv[1:])
        """,
        "--no-tty",
        "--dontUseNegativeWell",
        "--rate_fwhm_grid_step=0.4",
        "--low-mem-tile-w=64",
        "filesystem",
        "20240801",
        "7",
        f"--base-dir={base_dir}",
        f"--output-dir={output_dir}",
    )

    assert completed.returncode == 0, completed.stderr
    detections = (output_dir / "sns_20240801_c7_detections.txt").read_text().splitlines()
    assert len(detections) >= 2
    # Sky positions come from the FITS WCS.
    assert all(" ra_deg: " in line and "None" not in line for line in detections)
