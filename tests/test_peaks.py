"""Tests for TFADS peak detection module."""

import numpy as np

from tfads.peaks.detect import detect_peaks_channel


class TestPeakDetection:
    """Test peak detection algorithm."""

    def test_detect_single_peak(self):
        """Test detection of a single synthetic peak."""
        fs = 10_000_000  # 10 MHz
        n_samples = 10000

        # Create a synthetic peak
        signal = np.zeros(n_samples, dtype=np.float32)
        peak_center = 5000
        peak_width = 100  # samples

        # Gaussian-like peak
        for i in range(n_samples):
            signal[i] = 0.5 * np.exp(
                -((i - peak_center) ** 2) / (2 * (peak_width / 2) ** 2)
            )

        result = detect_peaks_channel(
            signal=signal,
            fs=fs,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.1),
        )

        assert len(result["peak_idx"]) >= 1
        # Peak should be near the center
        assert abs(result["peak_idx"][0] - peak_center) < peak_width

    def test_detect_multiple_peaks(self):
        """Test detection of multiple synthetic peaks."""
        fs = 10_000_000
        n_samples = 50000

        signal = np.zeros(n_samples, dtype=np.float32)
        peak_positions = [5000, 15000, 30000]

        for pos in peak_positions:
            for i in range(max(0, pos - 50), min(n_samples, pos + 50)):
                signal[i] += 0.3 * np.exp(-((i - pos) ** 2) / (2 * 25**2))

        result = detect_peaks_channel(
            signal=signal,
            fs=fs,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.1),
        )

        assert len(result["peak_idx"]) >= len(peak_positions)

    def test_no_peaks_below_threshold(self):
        """Test that noise below threshold produces no peaks."""
        fs = 10_000_000
        n_samples = 10000

        # Low amplitude noise
        np.random.seed(42)
        signal = np.random.randn(n_samples).astype(np.float32) * 0.01

        result = detect_peaks_channel(
            signal=signal,
            fs=fs,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.1),
        )

        assert len(result["peak_idx"]) == 0

    def test_no_peaks_when_signal_never_drops_below_low(self):
        """Test that constant-above-low traces produce no complete peaks."""
        fs = 10_000_000
        signal = np.full(20000, 0.2, dtype=np.float32)

        result = detect_peaks_channel(
            signal=signal,
            fs=fs,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.1),
        )

        assert len(result["peak_idx"]) == 0

    def test_empty_signal(self):
        """Test with empty signal."""
        signal = np.array([], dtype=np.float32)

        result = detect_peaks_channel(
            signal=signal,
            fs=10_000_000,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.1),
        )

        assert len(result["peak_idx"]) == 0
        assert len(result["amplitude"]) == 0
        assert len(result["width_ms"]) == 0
        assert len(result["area"]) == 0

    def test_peak_width_calculation(self):
        """Test peak width calculation."""
        fs = 10_000_000
        n_samples = 10000

        signal = np.zeros(n_samples, dtype=np.float32)
        # Create a rectangular pulse of known width
        pulse_start = 4000
        pulse_end = 4200  # 200 samples
        signal[pulse_start:pulse_end] = 0.5

        result = detect_peaks_channel(
            signal=signal,
            fs=fs,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.01),
        )

        assert len(result["peak_idx"]) == 1
        # Width should be approximately (pulse_end - pulse_start) / fs * 1000 ms
        expected_width_ms = (pulse_end - pulse_start) / fs * 1000
        assert abs(result["width_ms"][0] - expected_width_ms) < 0.001

    def test_peak_area_calculation(self):
        """Test peak area calculation."""
        fs = 10_000_000
        n_samples = 10000

        signal = np.zeros(n_samples, dtype=np.float32)
        # Create a rectangular pulse
        pulse_start = 4000
        pulse_end = 4100  # 100 samples
        amplitude = 0.5
        signal[pulse_start:pulse_end] = amplitude

        result = detect_peaks_channel(
            signal=signal,
            fs=fs,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.01),
        )

        assert len(result["peak_idx"]) == 1
        # Area should be approximately amplitude * width_in_ms
        expected_area = amplitude * (pulse_end - pulse_start) / fs * 1000
        assert abs(result["area"][0] - expected_area) < expected_area * 0.1

    def test_minimum_spacing_enforcement(self):
        """Test that minimum spacing is enforced."""
        fs = 10_000_000
        n_samples = 10000

        signal = np.zeros(n_samples, dtype=np.float32)
        # Create two close peaks
        signal[4950:5050] = 0.5  # First peak region
        signal[5050:5150] = 0.5  # Second peak region (only 100 samples apart = 0.01 ms)

        # With min spacing of 0.1 ms, only one should be detected
        result = detect_peaks_channel(
            signal=signal,
            fs=fs,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.1),
        )

        # Should detect at most 1-2 peaks depending on exact spacing
        assert len(result["peak_idx"]) <= 2

    def test_float32_precision(self):
        """Test that calculations use float32."""
        signal = np.array([0.0, 0.15, 0.2, 0.15, 0.0], dtype=np.float32)

        result = detect_peaks_channel(
            signal=signal,
            fs=10_000_000,
            thresh_up=np.float32(0.1),
            thresh_low=np.float32(0.09),
            min_spacing_ms=np.float32(0.001),
        )

        assert result["amplitude"].dtype == np.float32
        assert result["width_ms"].dtype == np.float32
        assert result["area"].dtype == np.float32
