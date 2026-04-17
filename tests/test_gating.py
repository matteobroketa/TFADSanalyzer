"""Tests for TFADS gating module."""

import numpy as np

from tfads.gating.engine import apply_gating, validate_gates


class TestGating:
    """Test gating engine."""

    def test_basic_gating_pass(self):
        """Test that peaks within gates pass."""
        amplitude = np.array([0.2, 0.3, 0.4], dtype=np.float32)
        width_ms = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        area = np.array([0.5, 1.0, 1.5], dtype=np.float32)

        mask = apply_gating(
            amplitude=amplitude,
            width_ms=width_ms,
            area=area,
            amp_min=0.1,
            amp_max=0.5,
            width_min=0.5,
            width_max=5.0,
        )

        assert np.all(mask)

    def test_gating_rejects_outliers(self):
        """Test that peaks outside gates are rejected."""
        amplitude = np.array([0.05, 0.3, 0.6], dtype=np.float32)
        width_ms = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        area = np.array([0.5, 1.0, 1.5], dtype=np.float32)

        mask = apply_gating(
            amplitude=amplitude,
            width_ms=width_ms,
            area=area,
            amp_min=0.1,
            amp_max=0.5,
            width_min=0.5,
            width_max=5.0,
        )

        expected = np.array([False, True, False])
        assert np.array_equal(mask, expected)

    def test_secondary_gating_area(self):
        """Test secondary gating on area."""
        amplitude = np.array([0.3, 0.3, 0.3], dtype=np.float32)
        width_ms = np.array([2.0, 2.0, 2.0], dtype=np.float32)
        area = np.array([0.5, 1.0, 2.0], dtype=np.float32)

        mask = apply_gating(
            amplitude=amplitude,
            width_ms=width_ms,
            area=area,
            amp_min=0.1,
            amp_max=0.5,
            width_min=0.5,
            width_max=5.0,
            area_min=0.8,
            area_max=1.5,
            secondary_enabled=True,
        )

        expected = np.array([False, True, False])
        assert np.array_equal(mask, expected)

    def test_secondary_gating_disabled(self):
        """Test that secondary gating is ignored when disabled."""
        amplitude = np.array([0.3], dtype=np.float32)
        width_ms = np.array([2.0], dtype=np.float32)
        area = np.array([100.0], dtype=np.float32)  # Would fail area gate

        mask = apply_gating(
            amplitude=amplitude,
            width_ms=width_ms,
            area=area,
            amp_min=0.1,
            amp_max=0.5,
            width_min=0.5,
            width_max=5.0,
            area_min=0.0,
            area_max=1.0,
            secondary_enabled=False,
        )

        assert mask[0]  # Should pass because area gate is disabled

    def test_empty_input(self):
        """Test gating with empty input."""
        mask = apply_gating(
            amplitude=np.array([], dtype=np.float32),
            width_ms=np.array([], dtype=np.float32),
            area=np.array([], dtype=np.float32),
        )

        assert len(mask) == 0

    def test_validate_gates_swap(self):
        """Test that validate_gates swaps min/max if needed."""
        amp_min, amp_max, width_min, width_max, area_min, area_max = validate_gates(
            amp_min=0.5,
            amp_max=0.1,
            width_min=5.0,
            width_max=1.0,
            area_min=10.0,
            area_max=1.0,
        )

        assert amp_min == 0.1
        assert amp_max == 0.5
        assert width_min == 1.0
        assert width_max == 5.0
        assert area_min == 1.0
        assert area_max == 10.0

    def test_validate_gates_no_swap(self):
        """Test that validate_gates keeps order if correct."""
        result = validate_gates(0.1, 0.5, 1.0, 5.0, 0.5, 2.0)
        assert result == (0.1, 0.5, 1.0, 5.0, 0.5, 2.0)
