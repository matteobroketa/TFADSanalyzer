"""Peak detection using Numba JIT for LabVIEW-compatible processing."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _grow_int32(arr: np.ndarray, needed: int, max_cap: int) -> np.ndarray:
    """Grow int32 array capacity up to max_cap."""
    current = arr.shape[0]
    if needed <= current:
        return arr
    new_cap = current * 2
    if new_cap < needed:
        new_cap = needed
    if new_cap > max_cap:
        new_cap = max_cap
    if new_cap <= current:
        return arr
    out = np.empty(new_cap, dtype=np.int32)
    out[:current] = arr
    return out


@njit(cache=True)
def _grow_float32(arr: np.ndarray, needed: int, max_cap: int) -> np.ndarray:
    """Grow float32 array capacity up to max_cap."""
    current = arr.shape[0]
    if needed <= current:
        return arr
    new_cap = current * 2
    if new_cap < needed:
        new_cap = needed
    if new_cap > max_cap:
        new_cap = max_cap
    if new_cap <= current:
        return arr
    out = np.empty(new_cap, dtype=np.float32)
    out[:current] = arr
    return out


@njit(cache=True)
def detect_peaks_core(
    signal: np.ndarray,
    fs: float,
    thresh_up: np.float32,
    thresh_low: np.float32,
    min_spacing_ms: np.float32,
) -> tuple:
    """Core peak detection algorithm (Numba JIT)."""
    min_spacing = int(min_spacing_ms * fs / 1000.0)
    n = signal.shape[0]

    # Adaptive pre-allocation to avoid huge memory spikes on long traces.
    max_possible = max(n // 2 + 1, 1)
    spacing_for_estimate = min_spacing if min_spacing > 0 else 1
    estimated = n // spacing_for_estimate + 8
    init_cap = estimated
    if init_cap < 1024:
        init_cap = 1024
    if init_cap > 1_000_000:
        init_cap = 1_000_000
    if init_cap > max_possible:
        init_cap = max_possible
    if init_cap < 1:
        init_cap = 1

    peaks_idx = np.empty(init_cap, dtype=np.int32)
    amp = np.empty(init_cap, dtype=np.float32)
    width_ms = np.empty(init_cap, dtype=np.float32)
    area = np.empty(init_cap, dtype=np.float32)
    start_idx = np.empty(init_cap, dtype=np.int32)
    end_idx = np.empty(init_cap, dtype=np.int32)

    peak_count = 0
    last_peak_start = -min_spacing
    width_scale = np.float32(1000.0 / fs)
    area_scale = np.float32(500.0 / fs)  # 0.5 * 1000 / fs

    i = 0
    while i < n:
        # Find rising edge above thresh_up
        if signal[i] > thresh_up:
            start = i

            # Find falling edge below thresh_low
            while i < n and signal[i] > thresh_low:
                i += 1
            end = i - 1

            # Skip incomplete peaks (touching start/end of trace)
            if start == 0 or end == n - 1:
                continue

            # Enforce minimum spacing
            if start - last_peak_start < min_spacing:
                continue

            # Locate maximum within [start, end]
            max_idx = start
            max_val = signal[start]
            for j in range(start + 1, end + 1):
                if signal[j] > max_val:
                    max_val = signal[j]
                    max_idx = j

            # Width in ms
            width = np.float32(end - start) * width_scale

            # Area using trapezoidal rule (V·ms)
            area_val = np.float32(0.0)
            for j in range(start, end):
                area_val += (signal[j] + signal[j + 1]) * area_scale

            if peak_count >= peaks_idx.shape[0]:
                needed = peak_count + 1
                peaks_idx = _grow_int32(peaks_idx, needed, max_possible)
                amp = _grow_float32(amp, needed, max_possible)
                width_ms = _grow_float32(width_ms, needed, max_possible)
                area = _grow_float32(area, needed, max_possible)
                start_idx = _grow_int32(start_idx, needed, max_possible)
                end_idx = _grow_int32(end_idx, needed, max_possible)

            peaks_idx[peak_count] = np.int32(max_idx)
            amp[peak_count] = np.float32(max_val)
            width_ms[peak_count] = width
            area[peak_count] = area_val
            start_idx[peak_count] = np.int32(start)
            end_idx[peak_count] = np.int32(end)
            peak_count += 1

            last_peak_start = start
        else:
            i += 1

    # Trim to actual count
    if peak_count == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )

    return (
        peaks_idx[:peak_count],
        amp[:peak_count],
        width_ms[:peak_count],
        area[:peak_count],
        start_idx[:peak_count],
        end_idx[:peak_count],
    )


def detect_peaks_channel(
    signal: np.ndarray,
    fs: float,
    thresh_up: np.float32,
    thresh_low: np.float32,
    min_spacing_ms: np.float32,
) -> dict:
    """Detect peaks in a single channel."""
    signal_f32 = np.asarray(signal, dtype=np.float32)
    if signal_f32.size == 0:
        return _empty_peak_result()

    # Fast exits for channels that can never produce complete peaks.
    if float(np.max(signal_f32)) <= float(thresh_up):
        return _empty_peak_result()
    if float(np.min(signal_f32)) > float(thresh_low):
        return _empty_peak_result()

    result = detect_peaks_core(
        signal_f32, np.float64(fs), thresh_up, thresh_low, min_spacing_ms
    )

    return {
        "peak_idx": result[0],
        "amplitude": result[1],
        "width_ms": result[2],
        "area": result[3],
        "start_idx": result[4],
        "end_idx": result[5],
    }


def _empty_peak_result() -> dict:
    """Return empty peak result payload."""
    return {
        "peak_idx": np.empty(0, dtype=np.int32),
        "amplitude": np.empty(0, dtype=np.float32),
        "width_ms": np.empty(0, dtype=np.float32),
        "area": np.empty(0, dtype=np.float32),
        "start_idx": np.empty(0, dtype=np.int32),
        "end_idx": np.empty(0, dtype=np.int32),
    }
