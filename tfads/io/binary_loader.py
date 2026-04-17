"""Binary file loader for TFADS data.

Handles raw int16 binary files with optional header.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from tfads.io.constants import N_CHANNELS, DEFAULT_FS, BINARY_DTYPE


def load_binary(
    filepath: Path,
    fs: float = DEFAULT_FS,
    has_header: bool = True,
) -> tuple[np.ndarray, Optional[float]]:
    """Load raw voltage traces from a binary file.

    Expected format:
        - Optional 64-byte header with metadata (fs, n_channels, etc.)
        - Raw int16 data interleaved by channel

    Parameters
    ----------
    filepath : Path
        Path to the binary file.
    fs : float
        Sampling frequency in Hz (used if no header or header lacks fs).
    has_header : bool
        Whether the file has a 64-byte metadata header.

    Returns
    -------
    tuple[np.ndarray, Optional[float]]
        - data: np.ndarray of shape (n_channels, n_samples), dtype float32
        - fs: detected sampling frequency (or None if not found)
    """
    raw_bytes = filepath.read_bytes()
    offset = 0

    detected_fs = None

    if has_header and len(raw_bytes) > 64:
        # Parse header (simple format: 8 bytes fs as float64, 4 bytes n_channels as int32, rest reserved)
        header = raw_bytes[:64]
        try:
            candidate_fs = np.frombuffer(header[:8], dtype=np.float64)[0]
            n_ch_header = int(np.frombuffer(header[8:12], dtype=np.int32)[0])
            # Validate: fs should be in a reasonable range (100 kHz to 100 MHz)
            if 1e5 <= candidate_fs <= 1e8 and 0 < n_ch_header <= 16:
                detected_fs = candidate_fs
                offset = 64
            else:
                # Not a valid header – treat entire file as data
                offset = 0
                detected_fs = None
        except Exception:
            # Header parse failed, treat entire file as data
            offset = 0
            detected_fs = None

    data_bytes = raw_bytes[offset:]
    raw_data = np.frombuffer(data_bytes, dtype=np.dtype(BINARY_DTYPE))

    n_samples_total = len(raw_data)
    n_samples_per_ch = n_samples_total // N_CHANNELS

    if n_samples_per_ch == 0:
        raise ValueError("Binary file is too small to contain valid channel data")

    # De-interleave: data is stored as [ch0_s0, ch1_s0, ch2_s0, ch0_s1, ch1_s1, ch2_s1, ...]
    reshaped = raw_data[: n_samples_per_ch * N_CHANNELS].reshape(-1, N_CHANNELS)
    data = reshaped.T.astype(np.float32)

    return data, detected_fs if detected_fs else None
