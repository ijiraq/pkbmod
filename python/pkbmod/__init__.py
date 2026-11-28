"""Shift-and-stack search for moving objects in sets of single-visit images.

The search works on plain arrays and FITS files. Only `pkbmod.tasks`, which
runs it on Butler datasets, needs the LSST Science Pipelines.
"""

__all__ = ["__version__"]

try:
    # Written by SCons when the package is built in an LSST stack.
    from .version import __version__
except ImportError:
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("pkbmod")
    except PackageNotFoundError:
        __version__ = "unknown"
