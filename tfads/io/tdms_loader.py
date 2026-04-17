"""TDMS file loader for TFADS data (LabVIEW native format)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from tfads.io.constants import N_CHANNELS

try:
    from nptdms import TdmsFile
except ImportError:
    TdmsFile = None


def load_tdms(filepath: Path) -> tuple[np.ndarray, Optional[float]]:
    """Load raw voltage traces from a TDMS file.

    Parameters
    ----------
    filepath : Path
        Path to the TDMS file.

    Returns
    -------
    tuple[np.ndarray, Optional[float]]
        - data: np.ndarray of shape (n_channels, n_samples), dtype float32
        - fs: detected sampling frequency (or None if not found)
    """
    if TdmsFile is None:
        raise ImportError("nptdms is required for TDMS support")

    tdms_file = TdmsFile.read(str(filepath))

    detected_fs = None
    channels_data = []

    # Try to get fs from file properties
    if hasattr(tdms_file, "properties"):
        for key in ["fs", "Sampling Rate", "Sample Rate", "NI_SampleRate"]:
            if key in tdms_file.properties:
                detected_fs = float(tdms_file.properties[key])
                break

    # Extract channel data
    pmt_names = [
        "PMT-1",
        "PMT-2",
        "PMT-3",
        "PMT1",
        "PMT2",
        "PMT3",
        "Channel 1",
        "Channel 2",
        "Channel 3",
    ]

    for group in tdms_file.groups():
        for channel_name in pmt_names:
            try:
                ch = group[channel_name]
                channels_data.append(ch[:])
                # Try to get fs from channel properties
                if hasattr(ch, "properties") and detected_fs is None:
                    for key in ["fs", "Sampling Rate", "Sample Rate", "NI_SampleRate"]:
                        if key in ch.properties:
                            detected_fs = float(ch.properties[key])
                            break
            except KeyError:
                continue

    # If no named channels found, use all channels in order
    if not channels_data:
        for group in tdms_file.groups():
            for ch_obj in group.channels():
                channels_data.append(ch_obj[:])

    if not channels_data:
        raise ValueError(f"No channel data found in TDMS file: {filepath}")

    # Ensure we have exactly N_CHANNELS
    if len(channels_data) > N_CHANNELS:
        channels_data = channels_data[:N_CHANNELS]
    elif len(channels_data) < N_CHANNELS:
        while len(channels_data) < N_CHANNELS:
            channels_data.append(np.zeros_like(channels_data[0]))

    data = np.array(channels_data, dtype=np.float32)
    return data, detected_fs
