"""Lightweight data-quality diagnostics for loaded TFADS traces."""

from __future__ import annotations

import numpy as np


def summarize_trace(data: np.ndarray, fs: float) -> dict[str, object]:
    """Return load-time shape, finite-value, and per-channel QC information.

    Diagnostics intentionally do not mutate or reject the input. This lets the
    UI explain a problematic file before analysis decides whether it can run.
    """
    trace = np.asarray(data)
    if trace.ndim != 2:
        raise ValueError("data must be a 2D array shaped (channels, samples)")
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("fs must be a positive finite float")

    n_channels, n_samples = (int(value) for value in trace.shape)
    finite_mask = np.isfinite(trace)
    finite_count = int(np.count_nonzero(finite_mask))
    total_values = int(trace.size)
    nonfinite_count = total_values - finite_count
    channel_reports: list[dict[str, object]] = []
    constant_channels: list[int] = []

    for channel_index, channel in enumerate(trace):
        channel_finite = channel[np.isfinite(channel)]
        if channel_finite.size:
            minimum = float(np.min(channel_finite))
            maximum = float(np.max(channel_finite))
            mean = float(np.mean(channel_finite))
            std = float(np.std(channel_finite))
            constant = bool(np.all(channel_finite == channel_finite[0]))
        else:
            minimum = maximum = mean = std = float("nan")
            constant = False
        if constant:
            constant_channels.append(channel_index)
        channel_reports.append(
            {
                "channel_index": channel_index,
                "finite_count": int(channel_finite.size),
                "nonfinite_count": int(channel.size - channel_finite.size),
                "min": minimum,
                "max": maximum,
                "mean": mean,
                "std": std,
                "constant": constant,
            }
        )

    warnings: list[str] = []
    if nonfinite_count:
        warnings.append(
            f"{nonfinite_count:,} non-finite sample value(s) must be repaired before analysis"
        )
    if constant_channels:
        channel_text = ", ".join(f"PMT-{index + 1}" for index in constant_channels)
        warnings.append(f"constant channel(s): {channel_text}")
    if n_samples < 3:
        warnings.append("fewer than 3 samples are available")

    return {
        "n_channels": n_channels,
        "n_samples": n_samples,
        "fs": float(fs),
        "duration_s": float(n_samples / float(fs)),
        "finite_count": finite_count,
        "nonfinite_count": nonfinite_count,
        "finite_fraction": float(finite_count / total_values) if total_values else 0.0,
        "constant_channels": constant_channels,
        "channels": channel_reports,
        "warnings": warnings,
    }
