"""TFADS-Analysis Desktop Application.

A pure-Python recreation of the LabVIEW TFADS signal-processing pipeline.
"""

from tfads._version import __version__

# Public API
from tfads.api import (
    apply_gates,
    detect_peaks,
    export_results,
    load_data,
)
from tfads.peaks import detect_peaks_channel_v2, detect_peaks_v2
from tfads.io.fcs_writer import write_fcs

__all__ = [
    "__version__",
    "load_data",
    "detect_peaks",
    "detect_peaks_v2",
    "detect_peaks_channel_v2",
    "write_fcs",
    "apply_gates",
    "export_results",
]
