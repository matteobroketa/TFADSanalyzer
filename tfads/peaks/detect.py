"""Legacy peak-detection compatibility wrapper.

Deprecated module: routes to the v2 SciPy detector.
"""

from __future__ import annotations

import warnings

import numpy as np

from tfads.analysis import DetectorPreset, resolve_detector_config
from tfads.analysis.model import DetectorConfigOverride
from tfads.peaks.engine_v2 import detect_peaks_channel_v2


def _empty_peak_result() -> dict[str, np.ndarray]:
    """Return an empty legacy-compatible payload."""
    return {
        "peak_idx": np.empty(0, dtype=np.int32),
        "amplitude": np.empty(0, dtype=np.float32),
        "width_ms": np.empty(0, dtype=np.float32),
        "area": np.empty(0, dtype=np.float32),
        "start_idx": np.empty(0, dtype=np.int32),
        "end_idx": np.empty(0, dtype=np.int32),
        "height_V": np.empty(0, dtype=np.float32),
        "area_Vms": np.empty(0, dtype=np.float32),
        "prominence_V": np.empty(0, dtype=np.float32),
        "left_base_idx": np.empty(0, dtype=np.int32),
        "right_base_idx": np.empty(0, dtype=np.int32),
    }


def detect_peaks_channel(
    signal: np.ndarray,
    fs: float,
    thresh_up: np.float32,
    thresh_low: np.float32,
    min_spacing_ms: np.float32,
) -> dict[str, np.ndarray]:
    """Detect peaks in a single channel using v2 detection.

    Notes
    -----
    `thresh_low` is retained only for API compatibility and is ignored by v2.
    """
    warnings.warn(
        "tfads.peaks.detect.detect_peaks_channel is deprecated; "
        "use tfads.peaks.engine_v2.detect_peaks_channel_v2 instead.",
        DeprecationWarning,
        stacklevel=2,
    )

    _ = thresh_low
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a positive finite float")
    if not np.isfinite(thresh_up) or thresh_up <= 0.0:
        raise ValueError("thresh_up must be a positive finite float")
    if not np.isfinite(min_spacing_ms) or min_spacing_ms <= 0.0:
        raise ValueError("min_spacing_ms must be a positive finite float")
    signal_f32 = np.asarray(signal, dtype=np.float32)
    if signal_f32.size == 0:
        return _empty_peak_result()

    min_peak_distance_samples = max(1, int(round(float(min_spacing_ms) * fs / 1000.0)))
    config = resolve_detector_config(
        DetectorPreset.BALANCED,
        overrides=DetectorConfigOverride(
            name="legacy-wrapper",
            prominence_min=float(thresh_up),
            min_peak_distance_samples=min_peak_distance_samples,
        ),
    )
    v2 = detect_peaks_channel_v2(signal=signal_f32, fs=fs, config=config)

    return {
        "peak_idx": v2["peak_idx"],
        "amplitude": v2["height_V"],
        "width_ms": v2["width_ms"],
        "area": v2["area_Vms"],
        "start_idx": v2["start_idx"],
        "end_idx": v2["end_idx"],
        "height_V": v2["height_V"],
        "area_Vms": v2["area_Vms"],
        "prominence_V": v2["prominence_V"],
        "left_base_idx": v2["left_base_idx"],
        "right_base_idx": v2["right_base_idx"],
    }
