"""Public Python API for TFADS analysis.

This module exposes high-level functions for downstream custom analyses:
    - load_data()
    - detect_peaks()
    - apply_gates()
    - export_results()
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from tfads.analysis import (
    DetectorPreset,
    resolve_detector_config,
)
from tfads.analysis.model import DetectorConfigOverride
from tfads.peaks.engine_v2 import detect_peaks_v2
from tfads.io.loader import load_trace
from tfads.gating.engine import apply_gating, validate_gates


def load_data(
    filepath: str | Path,
    fs: float = 10_000_000,
    gains: Optional[dict[int, float]] = None,
) -> dict:
    """Load raw voltage traces from file.

    Parameters
    ----------
    filepath : str or Path
        Path to the data file (CSV/XLS/XLSX/FCS, binary, HDF5, TDMS).
    fs : float
        Sampling frequency in Hz. Default is 10 MHz.
    gains : dict, optional
        Per-channel gain scaling factors. Keys are channel indices (0, 1, 2).

    Returns
    -------
    dict
        {
            "data": np.ndarray of shape (n_channels, n_samples), dtype float32,
            "fs": float,
            "n_channels": int,
            "n_samples": int,
            "filepath": str,
        }
    """
    filepath = Path(filepath)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a positive finite float")
    data, resolved_fs = load_trace(filepath, fs, return_fs=True)

    if gains:
        for ch, gain in gains.items():
            if 0 <= ch < data.shape[0]:
                data[ch] = data[ch] * gain

    return {
        "data": data,
        "fs": float(resolved_fs),
        "n_channels": data.shape[0],
        "n_samples": data.shape[1],
        "filepath": str(filepath),
    }


def detect_peaks(
    data: np.ndarray,
    fs: float,
    thresh_up: float = 0.1,
    thresh_low: Optional[float] = None,
    min_spacing_ms: float = 0.1,
) -> list[dict]:
    """Detect peaks in multi-channel data.

    Parameters
    ----------
    data : np.ndarray
        Signal data of shape (n_channels, n_samples), dtype float32.
    fs : float
        Sampling frequency in Hz.
    thresh_up : float
        Minimum peak prominence proxy used to configure v2 detection (V).
    thresh_low : float, optional
        Legacy hysteresis parameter retained for compatibility.
        Ignored by v2 detection and will raise a ``DeprecationWarning`` when set.
    min_spacing_ms : float
        Minimum spacing between peaks in milliseconds.

    Returns
    -------
    list[dict]
        One dict per channel with keys:
            - "peak_idx": np.ndarray of peak maximum indices
            - "height_V": np.ndarray of peak heights (V)
            - "width_ms": np.ndarray of peak widths (ms)
            - "area_Vms": np.ndarray of peak areas (V·ms)
            - "prominence_V": np.ndarray of peak prominences (V)
            - "left_base_idx": np.ndarray of left prominence-base indices
            - "right_base_idx": np.ndarray of right prominence-base indices
            - "start_idx": np.ndarray of start sample indices
            - "end_idx": np.ndarray of end sample indices
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data must be a 2D array shaped (channels, samples)")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError("data must contain at least one channel and one sample")
    if not np.all(np.isfinite(data)):
        raise ValueError("data must contain only finite numeric values")
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a positive finite float")
    if not np.isfinite(thresh_up) or thresh_up <= 0.0:
        raise ValueError("thresh_up must be a positive finite float")
    if not np.isfinite(min_spacing_ms) or min_spacing_ms <= 0.0:
        raise ValueError("min_spacing_ms must be a positive finite float")

    if thresh_low is not None:
        warnings.warn(
            "detect_peaks(..., thresh_low=...) is deprecated and ignored in v2; "
            "v2 detection uses prominence/distance semantics.",
            DeprecationWarning,
            stacklevel=2,
        )
    min_peak_distance_samples = max(1, int(round(min_spacing_ms * fs / 1000.0)))
    config = resolve_detector_config(
        DetectorPreset.BALANCED,
        overrides=DetectorConfigOverride(
            name="api-balanced",
            prominence_min=float(thresh_up),
            min_peak_distance_samples=min_peak_distance_samples,
        ),
    )
    result = detect_peaks_v2(data=data, fs=fs, config=config)
    return result["channels"]


def apply_gates(
    peak_results: list[dict],
    amp_min: float = 0.0,
    amp_max: float = 50.0,
    width_min: float = 0.0,
    width_max: float = 50.0,
    area_min: Optional[float] = None,
    area_max: Optional[float] = None,
    secondary_enabled: bool = False,
) -> list[np.ndarray]:
    """Apply gating filters to detected peaks.

    Parameters
    ----------
    peak_results : list[dict]
        Output from detect_peaks().
    amp_min, amp_max : float
        Amplitude gate limits (V).
    width_min, width_max : float
        Width gate limits (ms).
    area_min, area_max : float, optional
        Area gate limits (V·ms). Used only if secondary_enabled is True.
    secondary_enabled : bool
        Whether to apply secondary gating on peak area.

    Returns
    -------
    list[np.ndarray]
        One boolean mask per channel (True = peak passes gates).
    """
    masks = []
    resolved_area_min = 0.0 if area_min is None else float(area_min)
    resolved_area_max = float("inf") if area_max is None else float(area_max)
    amp_min, amp_max, width_min, width_max, resolved_area_min, resolved_area_max = (
        validate_gates(
            float(amp_min),
            float(amp_max),
            float(width_min),
            float(width_max),
            resolved_area_min,
            resolved_area_max,
        )
    )
    for ch_result in peak_results:
        amplitude = ch_result.get("height_V", ch_result.get("amplitude"))
        area = ch_result.get("area_Vms", ch_result.get("area"))
        if amplitude is None or area is None:
            raise KeyError(
                "Peak result must include amplitude/area or height_V/area_Vms"
            )
        mask = apply_gating(
            amplitude=amplitude,
            width_ms=ch_result["width_ms"],
            area=area,
            amp_min=amp_min,
            amp_max=amp_max,
            width_min=width_min,
            width_max=width_max,
            area_min=resolved_area_min if secondary_enabled else 0.0,
            area_max=resolved_area_max if secondary_enabled else float("inf"),
            secondary_enabled=secondary_enabled,
        )
        masks.append(mask)
    return masks


def export_results(
    peak_results: list[dict],
    masks: Optional[list[np.ndarray]] = None,
    fs: float = 10_000_000,
    time_scale: float = 1.0,
    detector_preset: str = "balanced",
    detector_config: Optional[dict] = None,
    processing_version: str = "2.0.0",
    output_path: Optional[str | Path] = None,
    format: str = "csv",
) -> Optional[pd.DataFrame]:
    """Export peak tables to DataFrame and optionally to file.

    Parameters
    ----------
    peak_results : list[dict]
        Output from detect_peaks().
    masks : list[np.ndarray], optional
        Output from apply_gates(). If provided, adds a "selected" column.
    fs : float
        Sampling frequency in Hz (for time conversion).
    time_scale : float
        Multiplier applied to exported time columns to match timeline scaling.
    detector_preset : str
        Detector preset label exported for reproducibility metadata.
    detector_config : dict, optional
        Resolved advanced detector settings serialized into the export metadata.
    processing_version : str
        Processing/schema version exported for reproducibility metadata.
    output_path : str or Path, optional
        If provided, saves the table to this path.
    format : str
        Export format: "csv" or "excel".

    Returns
    -------
    pd.DataFrame or None
        The peak table DataFrame. None if output_path is provided and format
        is used for file export.
    """
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a positive finite float")
    if not np.isfinite(time_scale) or time_scale <= 0.0:
        raise ValueError("time_scale must be a positive finite float")
    export_format = str(format).lower().lstrip(".")
    if export_format not in {"csv", "excel", "xlsx", "xls"}:
        raise ValueError(f"Unsupported format: {format}")
    if masks is not None and len(masks) != len(peak_results):
        raise ValueError("masks must contain one mask per channel")

    rows = []
    channel_names = ["PMT-1", "PMT-2", "PMT-3"]
    time_scale = float(time_scale)
    detector_config_json = (
        json.dumps(detector_config, sort_keys=True, separators=(",", ":"))
        if detector_config is not None
        else "{}"
    )

    for ch_idx, ch_result in enumerate(peak_results):
        n_peaks = len(ch_result["peak_idx"])
        if masks is not None and len(masks[ch_idx]) != n_peaks:
            raise ValueError(
                f"mask length for channel {ch_idx} does not match peak count"
            )
        height = ch_result.get("height_V", ch_result.get("amplitude"))
        area = ch_result.get("area_Vms", ch_result.get("area"))
        if height is None or area is None:
            raise KeyError(
                "Peak result must include amplitude/area or height_V/area_Vms"
            )
        start_idx = ch_result.get("start_idx", ch_result["peak_idx"])
        end_idx = ch_result.get("end_idx", ch_result["peak_idx"])
        prominence = ch_result.get("prominence_V")
        left_base_idx = ch_result.get("left_base_idx")
        right_base_idx = ch_result.get("right_base_idx")
        for i in range(n_peaks):
            row = {
                "channel": (
                    channel_names[ch_idx]
                    if ch_idx < len(channel_names)
                    else f"CH-{ch_idx}"
                ),
                "peak_index": int(ch_result["peak_idx"][i]),
                "start_index": int(start_idx[i]),
                "end_index": int(end_idx[i]),
                "time_ms": float(ch_result["peak_idx"][i] / fs * 1000 * time_scale),
                "height_V": float(height[i]),
                "width_ms": float(ch_result["width_ms"][i]),
                "area_Vms": float(area[i]),
                "prominence_V": (
                    float(prominence[i]) if prominence is not None else np.nan
                ),
                "left_base_index": (
                    int(left_base_idx[i]) if left_base_idx is not None else np.nan
                ),
                "right_base_index": (
                    int(right_base_idx[i]) if right_base_idx is not None else np.nan
                ),
                "detector_preset": str(detector_preset),
                "detector_config": detector_config_json,
                "processing_version": str(processing_version),
            }
            # Legacy alias retained for compatibility.
            row["amplitude_V"] = row["height_V"]
            if masks is not None:
                row["selected"] = bool(masks[ch_idx][i])
            else:
                row["selected"] = True
            rows.append(row)

    df = pd.DataFrame(rows)
    export_columns = [
        "channel",
        "peak_index",
        "start_index",
        "end_index",
        "time_ms",
        "height_V",
        "amplitude_V",
        "width_ms",
        "area_Vms",
        "prominence_V",
        "left_base_index",
        "right_base_index",
        "selected",
        "detector_preset",
        "detector_config",
        "processing_version",
    ]
    df = df.reindex(columns=export_columns)

    if output_path is not None:
        output_path = Path(output_path)
        if export_format == "csv":
            df.to_csv(output_path, index=False)
        elif export_format in ("excel", "xlsx", "xls"):
            df.to_excel(str(output_path), index=False)
        return None

    return df
