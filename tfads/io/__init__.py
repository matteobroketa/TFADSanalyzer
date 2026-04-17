"""TFADS File I/O module.

Supports CSV, FCS, binary, HDF5, and TDMS file formats.
"""

from tfads.io.loader import (
    load_trace,
    register_loader,
    unregister_loader,
    list_registered_loaders,
)

__all__ = [
    "load_trace",
    "register_loader",
    "unregister_loader",
    "list_registered_loaders",
]
