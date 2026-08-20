"""Data loaders for TFADS raw trace files.

Supports CSV, FCS, binary (.bin), HDF5 (.h5/.hdf5), and TDMS (.tdms) formats.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from tfads.io.csv_loader import load_csv
from tfads.io.fcs_loader import load_fcs
from tfads.io.binary_loader import load_binary
from tfads.io.hdf5_loader import load_hdf5
from tfads.io.tdms_loader import load_tdms

# Default number of channels
N_CHANNELS = 3
DEFAULT_FS = 10_000_000  # 10 MHz

LoaderFn = Callable[[Path, float], tuple[np.ndarray, float | None]]
_CUSTOM_LOADERS: dict[str, LoaderFn] = {}


def register_loader(suffix: str, loader: LoaderFn) -> None:
    """Register a custom loader function for a file suffix.

    Parameters
    ----------
    suffix : str
        File extension (e.g., ".raw", "raw").
    loader : callable
        Callable with signature ``loader(filepath: Path, fs: float) -> (data, detected_fs)``.
    """
    ext = suffix.lower().strip()
    if not ext.startswith("."):
        ext = f".{ext}"
    _CUSTOM_LOADERS[ext] = loader


def unregister_loader(suffix: str) -> None:
    """Remove a previously registered custom loader."""
    ext = suffix.lower().strip()
    if not ext.startswith("."):
        ext = f".{ext}"
    _CUSTOM_LOADERS.pop(ext, None)


def list_registered_loaders() -> list[str]:
    """Return registered custom loader suffixes."""
    return sorted(_CUSTOM_LOADERS.keys())


def load_trace(
    filepath: Path,
    fs: float = DEFAULT_FS,
    return_fs: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Load raw voltage traces from file.

    Parameters
    ----------
    filepath : Path
        Path to the data file.
    fs : float
        Sampling frequency in Hz (used for formats without header metadata).

    return_fs : bool
        When True, also return the resolved sampling frequency.

    Returns
    -------
    np.ndarray | tuple[np.ndarray, float]
        Signal data of shape (n_channels, n_samples), dtype float32.
        If return_fs=True, returns (data, resolved_fs_hz).

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file format is not supported.
    """
    filepath = Path(filepath)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a positive finite float")
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    suffix = filepath.suffix.lower()

    if suffix in _CUSTOM_LOADERS:
        data, detected_fs = _CUSTOM_LOADERS[suffix](filepath, fs)
        data = _normalize_loaded_data(data)
        resolved_fs = _resolve_sampling_rate(detected_fs, fs)
        if return_fs:
            return data, resolved_fs
        return data

    if suffix in (".csv", ".tsv", ".xls", ".xlsx"):
        data, detected_fs = load_csv(filepath)
    elif suffix == ".fcs":
        data, detected_fs = load_fcs(filepath)
    elif suffix in (".bin", ".dat"):
        data, detected_fs = load_binary(filepath, fs)
    elif suffix in (".h5", ".hdf5"):
        data, detected_fs = load_hdf5(filepath)
    elif suffix == ".tdms":
        data, detected_fs = load_tdms(filepath)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    resolved_fs = _resolve_sampling_rate(detected_fs, fs)

    data = _normalize_loaded_data(data)

    if return_fs:
        return data, resolved_fs
    return data


def _normalize_loaded_data(data: np.ndarray) -> np.ndarray:
    """Validate the loader contract and normalize data to float32."""
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("Loaded data must be a 2D array shaped (channels, samples)")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("Loaded data must contain at least one channel and sample")
    if not np.issubdtype(data.dtype, np.number):
        raise TypeError("Loaded data must be numeric")
    return data.astype(np.float32, copy=False)


def _resolve_sampling_rate(detected_fs: float | None, fallback_fs: float) -> float:
    """Resolve and validate sampling-rate metadata from a loader."""
    resolved_fs = float(fallback_fs if detected_fs is None else detected_fs)
    if not np.isfinite(resolved_fs) or resolved_fs <= 0.0:
        raise ValueError("sampling rate must be a positive finite float")
    return resolved_fs
