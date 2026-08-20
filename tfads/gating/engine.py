"""Gating engine for TFADS peak selection.

Pure-Python implementation for primary (amplitude, width) and secondary (area) gating.
"""

from __future__ import annotations

import numpy as np


def apply_gating(
    amplitude: np.ndarray,
    width_ms: np.ndarray,
    area: np.ndarray,
    amp_min: float = 0.0,
    amp_max: float = 50.0,
    width_min: float = 0.0,
    width_max: float = 50.0,
    area_min: float = 0.0,
    area_max: float = float("inf"),
    secondary_enabled: bool = False,
) -> np.ndarray:
    """Apply gating filters to detected peaks.

    Parameters
    ----------
    amplitude : np.ndarray
        Peak amplitudes (V).
    width_ms : np.ndarray
        Peak widths (ms).
    area : np.ndarray
        Peak areas (V·ms).
    amp_min, amp_max : float
        Amplitude gate limits.
    width_min, width_max : float
        Width gate limits.
    area_min, area_max : float
        Area gate limits (used only if secondary_enabled).
    secondary_enabled : bool
        Whether to apply secondary gating on peak area.

    Returns
    -------
    np.ndarray
        Boolean mask (True = peak passes all gates).
    """
    amplitude = np.asarray(amplitude)
    width_ms = np.asarray(width_ms)
    area = np.asarray(area)
    if amplitude.ndim != 1 or width_ms.ndim != 1 or area.ndim != 1:
        raise ValueError("amplitude, width_ms, and area must be one-dimensional")
    if not (len(amplitude) == len(width_ms) == len(area)):
        raise ValueError("amplitude, width_ms, and area must have equal lengths")
    if not all(
        np.issubdtype(values.dtype, np.number) for values in (amplitude, width_ms, area)
    ):
        raise TypeError("amplitude, width_ms, and area must be numeric")
    if len(amplitude) == 0:
        return np.empty(0, dtype=bool)

    # Primary gates
    mask = (
        (amplitude >= amp_min)
        & (amplitude <= amp_max)
        & (width_ms >= width_min)
        & (width_ms <= width_max)
    )

    # Secondary gates (area)
    if secondary_enabled:
        mask &= (area >= area_min) & (area <= area_max)

    return mask


def validate_gates(
    amp_min: float,
    amp_max: float,
    width_min: float,
    width_max: float,
    area_min: float = 0.0,
    area_max: float = 50.0,
) -> tuple:
    """Validate and normalize gate limits.

    Ensures min <= max by swapping if needed.

    Returns
    -------
    tuple
        (amp_min, amp_max, width_min, width_max, area_min, area_max)
    """
    limits = (amp_min, amp_max, width_min, width_max, area_min)
    if not all(np.isfinite(value) for value in limits) or not (
        np.isfinite(area_max) or area_max == float("inf")
    ):
        raise ValueError("gate limits must be finite, except area_max may be infinity")
    if amp_min > amp_max:
        amp_min, amp_max = amp_max, amp_min
    if width_min > width_max:
        width_min, width_max = width_max, width_min
    if area_min > area_max:
        area_min, area_max = area_max, area_min

    return amp_min, amp_max, width_min, width_max, area_min, area_max
