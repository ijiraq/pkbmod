"""Parameters of the shift-and-stack search."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import List

__all__ = ["DEFAULT_BAD_FLAGS", "StackParams", "read_flag_list_from_file"]

logger = logging.getLogger(__name__)

DEFAULT_BAD_FLAGS = (
    "BAD",
    "BRIGHT_OBJECT",
    "INTRP",
    "NO_DATA",
    "STREAK",
    "UNMASKEDNAN",
    "SAT",
)
"""Mask planes whose pixels are left out of the search by default."""


def read_flag_list_from_file(flags_fn) -> List[str]:
    """Read the list of flags to mask
    """
    flag_keys = []
    with open(flags_fn) as han:
        for line in han.readlines():
            if line.startswith('#'):
                continue
            key = line.split()[0]
            flag_keys.append(key)

    logger.debug(f"FLAG_KEYS: {flag_keys}")
    return flag_keys


@dataclass
class StackParams(object):
    params_filename: str = ""  # filename to save parameters to (optional)
    badflags: List[str] = field(default_factory=list)  # bad flags
    dist_lim: float = 5.0  # candidate-line distance in clustering routine
    dist_lim_x: int = 4  # maximum cluster distance in x
    dist_lim_y: int = 6  # maximum cluster distance in y
    dist_max: float = 4.0  # maximum spatial sep planted/detected link
    dist_rate_max: float = 60.0  # maximum rate sep  for plan/detected link
    kernel_width: int = 14  # width of kernel in pixels
    min_samp: int = 3  # minimum number of clustered detections required
    min_snr: float = 4.5  # Minimum SNR for a detection
    n_keep: int = 10000  # number of sources to keep after initial serach
    peak_offset_max: float = 4  # max distance between peak and centre of stamp
    rate_fwhm_grid_step: float = 0.75  # width of steps in units of FWHM
    trim_snr: float = 5.5  # min SNR of sources to keep after clustering
    use_gaussian_kernel: bool = False  # use a guassian kernel instead of a PSF
    use_negative_well: bool = True  # use the negative well for detection.
    variance_trim: float = 1.3  # factor above median variance to mask pixels
    sat_dilate_pixels: int = 2  # grow SAT mask by N pixels; 0 disables

    def save(self) -> None:
        logger.info(f"Saving params to {self.params_filename}")
        with open(self.params_filename, 'w+') as han:
            json.dump(asdict(self), han)

    def __iter__(self) -> dict:
        yield from asdict(self).items()
