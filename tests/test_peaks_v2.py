"""Tests for the v2 single-channel peak engine."""

import numpy as np

from tfads.analysis import DetectorPreset, resolve_detector_config
from tfads.peaks.engine_v2 import detect_peaks_channel_v2


def test_detect_peaks_channel_v2_returns_feature_columns() -> None:
    """Return stable feature columns for a simple two-peak synthetic trace."""
    fs = 10_000_000.0
    n_samples = 20_000
    signal = np.zeros(n_samples, dtype=np.float32)

    centers = (5_000, 13_000)
    sigma = 20.0
    x = np.arange(n_samples, dtype=np.float32)
    for center in centers:
        signal += np.float32(0.6) * np.exp(
            -((x - np.float32(center)) ** 2) / np.float32(2 * sigma * sigma)
        )

    config = resolve_detector_config(DetectorPreset.BALANCED)
    result = detect_peaks_channel_v2(signal=signal, fs=fs, config=config)

    assert result["peak_idx"].size >= 2
    assert result["peak_idx"].size == result["height_V"].size
    assert result["peak_idx"].size == result["area_Vms"].size
    assert result["peak_idx"].size == result["prominence_V"].size
    assert result["width_ms"].dtype == np.float32
