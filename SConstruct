# -*- python -*-
from lsst.sconsUtils import scripts

# Python-only package. The version module is not under python/lsst because
# pkbmod is a top-level package, usable without the LSST Science Pipelines.
scripts.BasicSConstruct(
    "pkbmod",
    disableCc=True,
    noCfgFile=True,
    versionModuleName="python/%s/version.py",
)
