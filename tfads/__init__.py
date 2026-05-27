"""TFADS-Analysis Desktop Application.

A pure-Python recreation of the LabVIEW TFADS signal-processing pipeline.
"""

__version__ = "2.0.0"

# Public API
from tfads.api import (
    apply_gates,
    detect_peaks,
    export_results,
    load_data,
)
from tfads.peaks import detect_peaks_channel_v2, detect_peaks_v2

__all__ = [
    "load_data",
    "detect_peaks",
    "detect_peaks_v2",
    "detect_peaks_channel_v2",
    "apply_gates",
    "export_results",
]
