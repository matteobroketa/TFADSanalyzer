"""TFADS-Analysis Desktop Application.

A pure-Python recreation of the LabVIEW TFADS signal-processing pipeline.
"""

__version__ = "1.0.0"

# Public API
from tfads.api import (
    load_data,
    detect_peaks,
    apply_gates,
    export_results,
)

__all__ = [
    "load_data",
    "detect_peaks",
    "apply_gates",
    "export_results",
]
