"""Peak engine v2 based on SciPy single-channel feature extraction."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np
from scipy.signal import find_peaks, peak_widths

from tfads.analysis import DetectorConfig

_TRAPEZOID = getattr(np, "trapezoid", np.trapz)


class DetectionCancelled(RuntimeError):
    """Raised when a multi-channel detection run is cancelled by its caller."""


def _empty_peak_result_v2() -> dict[str, np.ndarray]:
    """Return an empty peak result payload with stable dtypes."""
    return {
        "peak_idx": np.empty(0, dtype=np.int32),
        "height_V": np.empty(0, dtype=np.float32),
        "width_ms": np.empty(0, dtype=np.float32),
        "area_Vms": np.empty(0, dtype=np.float32),
        "prominence_V": np.empty(0, dtype=np.float32),
        "left_base_idx": np.empty(0, dtype=np.int32),
        "right_base_idx": np.empty(0, dtype=np.int32),
        "start_idx": np.empty(0, dtype=np.int32),
        "end_idx": np.empty(0, dtype=np.int32),
        "candidate_count": 0,
        "rejected_count": 0,
    }


def detect_peaks_channel_v2(
    signal: np.ndarray,
    fs: float,
    config: DetectorConfig,
) -> dict[str, np.ndarray]:
    """Detect peaks and extract v2 features for a single channel."""
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a positive finite float")
    config.validate()
    signal_f32 = np.asarray(signal, dtype=np.float32)
    if signal_f32.ndim != 1:
        raise ValueError("signal must be a one-dimensional array")
    if signal_f32.size == 0:
        return _empty_peak_result_v2()
    if not np.all(np.isfinite(signal_f32)):
        raise ValueError("signal must contain only finite numeric values")

    peak_idx, properties = find_peaks(
        signal_f32,
        prominence=float(config.prominence_min),
        distance=int(config.min_peak_distance_samples),
    )
    if peak_idx.size == 0:
        return _empty_peak_result_v2()

    widths, _, left_ips, right_ips = peak_widths(
        signal_f32, peak_idx, rel_height=float(config.rel_height)
    )
    sample_to_ms = np.float32(1000.0 / float(fs))
    width_ms = (widths.astype(np.float32) * sample_to_ms).astype(np.float32)

    start_idx = np.floor(left_ips).astype(np.int32)
    end_idx = np.ceil(right_ips).astype(np.int32)
    start_idx = np.clip(start_idx, 0, signal_f32.size - 1)
    end_idx = np.clip(end_idx, 0, signal_f32.size - 1)
    end_idx = np.maximum(end_idx, start_idx)

    area_vms = np.empty(peak_idx.size, dtype=np.float32)
    for i in range(peak_idx.size):
        start = int(start_idx[i])
        end = int(end_idx[i])
        seg = signal_f32[start : end + 1]
        area_vms[i] = np.float32(_TRAPEZOID(seg, dx=float(sample_to_ms)))

    return {
        "peak_idx": peak_idx.astype(np.int32),
        "height_V": signal_f32[peak_idx].astype(np.float32),
        "width_ms": width_ms,
        "area_Vms": area_vms,
        "prominence_V": properties["prominences"].astype(np.float32),
        "left_base_idx": properties["left_bases"].astype(np.int32),
        "right_base_idx": properties["right_bases"].astype(np.int32),
        "start_idx": start_idx,
        "end_idx": end_idx,
        "candidate_count": int(peak_idx.size),
        "rejected_count": 0,
    }


def detect_peaks_v2(
    data: np.ndarray,
    fs: float,
    config: DetectorConfig,
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_callback: Callable[[], bool] | None = None,
) -> dict[str, object]:
    """Run v2 peak detection per channel and return timing/QC summary payloads.

    ``progress_callback`` receives ``(completed_channels, total_channels)`` after
    each channel. ``cancel_callback`` is checked between channels so callers can
    stop long-running analyses without terminating a worker thread.
    """
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a positive finite float")
    data_f32 = np.asarray(data, dtype=np.float32)
    if data_f32.ndim != 2:
        raise ValueError("data must be a 2D array shaped (channels, samples)")

    channels: list[dict[str, np.ndarray]] = []
    channel_timings: list[dict[str, float | int]] = []
    rejected_total = 0

    t_start = perf_counter()
    for channel_index, channel_signal in enumerate(data_f32):
        if cancel_callback is not None and cancel_callback():
            raise DetectionCancelled("Peak detection cancelled")
        t_channel_start = perf_counter()
        channel_result = detect_peaks_channel_v2(
            signal=channel_signal,
            fs=fs,
            config=config,
        )
        channel_total = perf_counter() - t_channel_start
        channels.append(channel_result)
        rejected_total += int(channel_result.get("rejected_count", 0))
        channel_timings.append(
            {
                "channel_index": int(channel_index),
                "total_s": float(channel_total),
            }
        )
        if progress_callback is not None:
            progress_callback(channel_index + 1, data_f32.shape[0])
    total_s = perf_counter() - t_start

    return {
        "channels": channels,
        "timings": {
            "total_s": float(total_s),
            "channels": channel_timings,
        },
        "summary": {
            "rejections": {
                "total": int(rejected_total),
            }
        },
    }
