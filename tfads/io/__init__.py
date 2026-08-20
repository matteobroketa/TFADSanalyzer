"""TFADS File I/O module.

Supports CSV, FCS, binary, HDF5, and TDMS file formats.
"""

from tfads.io.diagnostics import summarize_trace
from tfads.io.fcs_writer import FCSWriteError, write_fcs
from tfads.io.loader import (
    list_registered_loaders,
    load_trace,
    register_loader,
    unregister_loader,
)

__all__ = [
    "FCSWriteError",
    "list_registered_loaders",
    "load_trace",
    "register_loader",
    "summarize_trace",
    "unregister_loader",
    "write_fcs",
]
