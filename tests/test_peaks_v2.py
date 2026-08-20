"""Tests for the v2 single-channel peak engine."""

import numpy as np
import pytest

from tfads.analysis import DetectorPreset, resolve_detector_config
from tfads.peaks.engine_v2 import (
    DetectionCancelled,
    detect_peaks_channel_v2,
    detect_peaks_v2,
)
from tfads.viz.timeline import _sample_visible_peaks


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

    expected_peaks = 2
    assert result["peak_idx"].size == expected_peaks
    assert result["peak_idx"].size == result["height_V"].size
    assert result["peak_idx"].size == result["area_Vms"].size
    assert result["peak_idx"].size == result["prominence_V"].size
    assert np.all(result["width_ms"] > 0.0)
    assert np.all(result["prominence_V"] > 0.0)
    assert np.all(result["area_Vms"] > 0.0)
    assert np.all(result["start_idx"] <= result["peak_idx"])
    assert np.all(result["peak_idx"] <= result["end_idx"])
    for key in ("left_base_idx", "right_base_idx", "start_idx", "end_idx"):
        assert key in result
        assert result[key].size == expected_peaks
    assert result["width_ms"].dtype == np.float32


def test_detect_peaks_channel_v2_rejects_non_positive_or_non_finite_fs() -> None:
    """Reject invalid sampling frequency values at API boundary."""
    config = resolve_detector_config(DetectorPreset.BALANCED)
    signal = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for fs in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fs"):
            detect_peaks_channel_v2(signal=signal, fs=fs, config=config)


def test_detect_peaks_v2_reports_timing_and_qc_summary() -> None:
    """Report multi-channel timings and QC summary payload fields."""
    fs = 10_000_000.0
    n_samples = 20_000
    x = np.arange(n_samples, dtype=np.float32)
    sigma = 20.0
    channels = []
    for center in (4_000, 10_000, 16_000):
        signal = np.float32(0.5) * np.exp(
            -((x - np.float32(center)) ** 2) / np.float32(2 * sigma * sigma)
        )
        channels.append(signal)
    data = np.stack(channels, axis=0).astype(np.float32)

    config = resolve_detector_config(DetectorPreset.BALANCED)
    result = detect_peaks_v2(data=data, fs=fs, config=config)

    assert "timings" in result
    assert result["timings"]["total_s"] >= 0.0
    assert "channels" in result["timings"]
    assert len(result["channels"]) == 3
    assert len(result["timings"]["channels"]) == len(result["channels"])
    for idx, entry in enumerate(result["timings"]["channels"]):
        assert "channel_index" in entry
        assert entry["channel_index"] == idx
        assert entry["total_s"] >= 0.0
    assert "rejections" in result["summary"]
    assert "total" in result["summary"]["rejections"]
    assert isinstance(result["summary"]["rejections"]["total"], int)


def test_detect_peaks_v2_supports_progress_and_cooperative_cancellation() -> None:
    """Stop between channels while reporting completed-channel progress."""
    config = resolve_detector_config(DetectorPreset.BALANCED)
    data = np.zeros((3, 100), dtype=np.float32)
    progress: list[tuple[int, int]] = []
    cancel_checks = 0

    def cancel_callback() -> bool:
        nonlocal cancel_checks
        cancel_checks += 1
        return cancel_checks > 1

    with pytest.raises(DetectionCancelled):
        detect_peaks_v2(
            data=data,
            fs=10_000_000.0,
            config=config,
            progress_callback=lambda completed, total: progress.append(
                (completed, total)
            ),
            cancel_callback=cancel_callback,
        )

    assert progress == [(1, 3)]


def test_sample_visible_peaks_limits_count_and_prefers_prominence() -> None:
    """Limit marker count while keeping strongest-prominence candidates."""
    idx = np.arange(10_000, dtype=np.int32)
    amp = np.ones(10_000, dtype=np.float32)
    prom = np.linspace(0.0, 1.0, 10_000, dtype=np.float32)

    out_idx, out_amp, out_pos = _sample_visible_peaks(idx, amp, prom, max_markers=500)

    assert out_idx.size <= 500
    assert out_amp.size == out_idx.size
    assert out_pos.size == out_idx.size
    assert np.array_equal(out_idx, idx[out_pos])
    assert np.array_equal(out_amp, amp[out_pos])
    assert out_idx.max() > 9_000


def test_sample_visible_peaks_returns_positions_for_boundary_indexing() -> None:
    """Return positional indices so aligned arrays can be indexed without scans."""
    idx = np.array([10, 20, 30, 40, 50], dtype=np.int32)
    amp = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    prom = np.array([0.2, 0.9, 0.1, 0.8, 0.7], dtype=np.float32)
    start_idx = np.array([9, 19, 29, 39, 49], dtype=np.int32)
    end_idx = np.array([11, 21, 31, 41, 51], dtype=np.int32)
    signal = np.arange(60, dtype=np.float32)

    out_idx, out_amp, out_pos = _sample_visible_peaks(idx, amp, prom, max_markers=3)

    assert np.array_equal(out_idx, np.array([20, 40, 50], dtype=np.int32))
    assert np.array_equal(out_pos, np.array([1, 3, 4], dtype=np.int32))
    assert np.array_equal(out_amp, amp[out_pos])
    sel_start = start_idx[out_pos]
    sel_end = end_idx[out_pos]
    assert np.array_equal(
        signal[sel_start], np.array([19.0, 39.0, 49.0], dtype=np.float32)
    )
    assert np.array_equal(
        signal[sel_end], np.array([21.0, 41.0, 51.0], dtype=np.float32)
    )


def test_sample_visible_peaks_fallback_stride_remains_consistent() -> None:
    """Fallback path keeps deterministic ordering when prominence is unavailable."""
    idx = np.arange(1000, dtype=np.int32)
    amp = np.arange(1000, dtype=np.float32)
    wrong_sized_prom = np.ones(3, dtype=np.float32)

    out_idx, out_amp, out_pos = _sample_visible_peaks(
        idx,
        amp,
        wrong_sized_prom,
        max_markers=128,
    )

    assert out_idx.size <= 128
    assert np.array_equal(out_idx, idx[out_pos])
    assert np.array_equal(out_amp, amp[out_pos])
