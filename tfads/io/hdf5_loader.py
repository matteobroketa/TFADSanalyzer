"""HDF5 file loader for TFADS data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from tfads.io.constants import N_CHANNELS

try:
    import h5py
except ImportError:
    h5py = None


def load_hdf5(filepath: Path) -> tuple[np.ndarray, Optional[float]]:
    """Load raw voltage traces from an HDF5 file.

    Expected structure:
        - /data: dataset of shape (n_channels, n_samples) or (n_samples, n_channels)
        - /metadata/fs: sampling frequency attribute or dataset

    Parameters
    ----------
    filepath : Path
        Path to the HDF5 file.

    Returns
    -------
    tuple[np.ndarray, Optional[float]]
        - data: np.ndarray of shape (n_channels, n_samples), dtype float32
        - fs: detected sampling frequency (or None if not found)
    """
    if h5py is None:
        raise ImportError("h5py is required for HDF5 support")

    detected_fs = None

    with h5py.File(str(filepath), "r") as f:
        # Find data
        if "data" in f:
            raw = np.array(f["data"])
        elif "signal" in f:
            raw = np.array(f["signal"])
        elif "voltage" in f:
            raw = np.array(f["voltage"])
        elif "trace" in f:
            raw = np.array(f["trace"])
        else:
            # Use first dataset found
            first_key = None
            for key in f.keys():
                if hasattr(f[key], "shape"):
                    first_key = key
                    break
            if first_key is None:
                raise ValueError(f"No valid dataset found in HDF5 file: {filepath}")
            raw = np.array(f[first_key])

        # Try to get fs from attributes
        if hasattr(f, "attrs"):
            for attr_key in ["fs", "sampling_rate", "sample_rate", "Fs"]:
                if attr_key in f.attrs:
                    detected_fs = float(f.attrs[attr_key])
                    break

        # Check for metadata group
        if "metadata" in f and detected_fs is None:
            meta = f["metadata"]
            for attr_key in ["fs", "sampling_rate", "sample_rate", "Fs"]:
                if attr_key in meta:
                    detected_fs = float(np.array(meta[attr_key]))
                    break

    # Ensure shape is (n_channels, n_samples)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)

    if raw.shape[0] > raw.shape[1]:
        # Transpose if first dim looks like samples
        raw = raw.T

    data = raw.astype(np.float32)

    # If we have more channels than expected, truncate
    if data.shape[0] > N_CHANNELS:
        data = data[:N_CHANNELS]
    elif data.shape[0] < N_CHANNELS:
        # Pad with zeros
        padded = np.zeros((N_CHANNELS, data.shape[1]), dtype=np.float32)
        padded[: data.shape[0]] = data
        data = padded

    return data, detected_fs
