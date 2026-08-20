"""Tests for TFADS public API."""

import numpy as np
import pytest

from tfads.api import load_data, detect_peaks, apply_gates, export_results


class TestAPI:
    """Test the public API functions."""

    def test_load_data_csv(self, tmp_path):
        """Test loading data via API."""
        csv_path = tmp_path / "test.csv"
        n_samples = 1000

        with open(csv_path, "w") as f:
            f.write("time,PMT-1,PMT-2,PMT-3\n")
            for i in range(n_samples):
                f.write(f"{i/10e6},{0.1},{0.2},{0.3}\n")

        result = load_data(csv_path, fs=10_000_000)

        assert result["data"].shape == (3, n_samples)
        assert result["fs"] == 10_000_000
        assert result["n_channels"] == 3
        assert result["n_samples"] == n_samples

    def test_load_data_with_gains(self, tmp_path):
        """Test loading data with gain scaling."""
        csv_path = tmp_path / "test.csv"

        with open(csv_path, "w") as f:
            f.write("PMT-1,PMT-2,PMT-3\n")
            for i in range(100):
                f.write("1.0,1.0,1.0\n")

        result = load_data(csv_path, gains={0: 0.5, 1: 2.0})

        # Channel 0 should be scaled by 0.5
        assert np.allclose(result["data"][0], 0.5, atol=1e-6)
        # Channel 1 should be scaled by 2.0
        assert np.allclose(result["data"][1], 2.0, atol=1e-6)

    def test_load_data_prefers_detected_fs(self, tmp_path):
        """Test API returns sampling rate detected from time axis."""
        csv_path = tmp_path / "timed.csv"
        fs_expected = 10_000_000

        with open(csv_path, "w") as f:
            f.write("Time [ms],PMT-1,PMT-2,PMT-3\n")
            for i in range(2000):
                t_ms = i / fs_expected * 1000.0
                f.write(f"{t_ms:.7f},0.1,0.2,0.3\n")

        result = load_data(csv_path, fs=1_000_000)

        assert result["fs"] > 1e6
        assert result["fs"] < 1e8

    def test_detect_peaks_api(self):
        """Test peak detection via API."""
        fs = 10_000_000
        n_samples = 10000

        data = np.zeros((3, n_samples), dtype=np.float32)
        # Add a peak to channel 0
        data[0, 4950:5050] = 0.5

        results = detect_peaks(data, fs, thresh_up=0.1, min_spacing_ms=0.1)

        assert len(results) == 3
        assert len(results[0]["peak_idx"]) >= 1
        assert "height_V" in results[0]
        assert "prominence_V" in results[0]

    def test_detect_peaks_thresh_low_deprecation_warning(self):
        """Test thresh_low emits deprecation warning and is ignored by v2."""
        fs = 10_000_000
        data = np.zeros((3, 5000), dtype=np.float32)
        data[0, 2500] = 0.5

        with pytest.warns(
            DeprecationWarning,
            match="thresh_low.*ignored in v2",
        ):
            results = detect_peaks(
                data, fs, thresh_up=0.1, thresh_low=0.09, min_spacing_ms=0.1
            )

        assert len(results) == 3

    @pytest.mark.parametrize("bad_fs", [np.nan, np.inf])
    def test_detect_peaks_rejects_non_finite_fs(self, bad_fs):
        """Test API rejects non-finite sampling rates with clear error."""
        data = np.zeros((3, 5000), dtype=np.float32)
        data[0, 2500] = 0.5

        with pytest.raises(ValueError, match="fs must be a positive finite float"):
            detect_peaks(data, bad_fs, thresh_up=0.1, min_spacing_ms=0.1)

    @pytest.mark.parametrize("bad_spacing", [np.nan, np.inf, -0.1])
    def test_detect_peaks_rejects_invalid_min_spacing_ms(self, bad_spacing):
        """Test API rejects invalid minimum spacing values with clear error."""
        data = np.zeros((3, 5000), dtype=np.float32)
        data[0, 2500] = 0.5

        with pytest.raises(
            ValueError, match="min_spacing_ms must be a positive finite float"
        ):
            detect_peaks(data, 10_000_000, thresh_up=0.1, min_spacing_ms=bad_spacing)

    @pytest.mark.parametrize("bad_thresh_up", [np.nan, np.inf])
    def test_detect_peaks_rejects_non_finite_thresh_up(self, bad_thresh_up):
        """Test API rejects non-finite thresh_up values with clear error."""
        data = np.zeros((3, 5000), dtype=np.float32)
        data[0, 2500] = 0.5

        with pytest.raises(
            ValueError, match="thresh_up must be a positive finite float"
        ):
            detect_peaks(data, 10_000_000, thresh_up=bad_thresh_up, min_spacing_ms=0.1)

    def test_apply_gates_api(self):
        """Test gating via API."""
        peak_results = [
            {
                "amplitude": np.array([0.2, 0.3, 0.6], dtype=np.float32),
                "width_ms": np.array([1.0, 2.0, 3.0], dtype=np.float32),
                "area": np.array([0.5, 1.0, 1.5], dtype=np.float32),
            }
        ]

        masks = apply_gates(
            peak_results,
            amp_min=0.1,
            amp_max=0.5,
            width_min=0.5,
            width_max=5.0,
        )

        assert len(masks) == 1
        assert len(masks[0]) == 3
        assert masks[0][0]  # 0.2 is within gates
        assert masks[0][1]  # 0.3 is within gates
        assert not masks[0][2]  # 0.6 is outside amp_max

    def test_apply_gates_secondary_defaults_are_safe(self):
        """Secondary gating works when optional area bounds are omitted."""
        peak_results = [
            {
                "height_V": np.array([0.2], dtype=np.float32),
                "width_ms": np.array([1.0], dtype=np.float32),
                "area_Vms": np.array([0.5], dtype=np.float32),
            }
        ]

        masks = apply_gates(peak_results, secondary_enabled=True)

        assert np.array_equal(masks[0], np.array([True]))

    def test_export_results_rejects_mask_length_mismatch(self):
        """Export must not silently mark missing mask entries as selected."""
        peak_results = [
            {
                "peak_idx": np.array([100, 200], dtype=np.int32),
                "height_V": np.array([0.2, 0.3], dtype=np.float32),
                "width_ms": np.array([1.0, 2.0], dtype=np.float32),
                "area_Vms": np.array([0.5, 1.0], dtype=np.float32),
            }
        ]

        with pytest.raises(ValueError, match="mask length"):
            export_results(peak_results, masks=[np.array([True])])

    def test_export_results_csv(self, tmp_path):
        """Test exporting results via API."""
        peak_results = [
            {
                "peak_idx": np.array([100, 200], dtype=np.int32),
                "amplitude": np.array([0.2, 0.3], dtype=np.float32),
                "width_ms": np.array([1.0, 2.0], dtype=np.float32),
                "area": np.array([0.5, 1.0], dtype=np.float32),
                "start_idx": np.array([90, 190], dtype=np.int32),
                "end_idx": np.array([110, 210], dtype=np.int32),
            }
        ]

        csv_path = tmp_path / "peaks.csv"
        export_results(peak_results, fs=10_000_000, output_path=csv_path)

        assert csv_path.exists()

        # Verify content
        import pandas as pd

        df = pd.read_csv(csv_path)
        assert len(df) == 2
        assert "amplitude_V" in df.columns
        assert "width_ms" in df.columns

    def test_export_results_dataframe(self):
        """Test exporting returns DataFrame with v2 columns when no path."""
        peak_results = [
            {
                "peak_idx": np.array([100], dtype=np.int32),
                "height_V": np.array([0.2], dtype=np.float32),
                "width_ms": np.array([1.0], dtype=np.float32),
                "area_Vms": np.array([0.5], dtype=np.float32),
                "start_idx": np.array([90], dtype=np.int32),
                "end_idx": np.array([110], dtype=np.int32),
            }
        ]

        df = export_results(peak_results, fs=10_000_000)

        assert df is not None
        assert len(df) == 1
        assert "height_V" in df.columns
        assert "area_Vms" in df.columns
        assert np.isclose(df.iloc[0]["height_V"], 0.2, atol=1e-6)

    def test_export_results_applies_time_scale(self):
        """Test exported times honor requested time_scale."""
        peak_results = [
            {
                "peak_idx": np.array([100], dtype=np.int32),
                "amplitude": np.array([0.2], dtype=np.float32),
                "width_ms": np.array([1.0], dtype=np.float32),
                "area": np.array([0.5], dtype=np.float32),
                "start_idx": np.array([90], dtype=np.int32),
                "end_idx": np.array([110], dtype=np.int32),
            }
        ]

        df = export_results(peak_results, fs=1000.0, time_scale=3.0)

        assert df is not None
        assert len(df) == 1
        assert np.isclose(df.iloc[0]["time_ms"], 300.0, atol=1e-9)

    def test_export_results_v2_schema_includes_reproducibility_columns(self):
        """Test v2 export includes reproducibility metadata and v2 metrics."""
        peak_results = [
            {
                "peak_idx": np.array([100], dtype=np.int32),
                "height_V": np.array([0.2], dtype=np.float32),
                "width_ms": np.array([1.0], dtype=np.float32),
                "area_Vms": np.array([0.5], dtype=np.float32),
                "prominence_V": np.array([0.15], dtype=np.float32),
                "left_base_idx": np.array([80], dtype=np.int32),
                "right_base_idx": np.array([120], dtype=np.int32),
                "start_idx": np.array([90], dtype=np.int32),
                "end_idx": np.array([110], dtype=np.int32),
            }
        ]
        masks = [np.array([True], dtype=bool)]

        df = export_results(
            peak_results,
            masks=masks,
            fs=10_000_000,
            detector_preset="conservative",
            detector_config={"rel_height": 0.65},
            processing_version="2.0.0",
        )

        assert "detector_preset" in df.columns
        assert "processing_version" in df.columns
        assert "prominence_V" in df.columns
        assert "left_base_index" in df.columns
        assert "right_base_index" in df.columns
        assert df.iloc[0]["detector_preset"] == "conservative"
        assert df.iloc[0]["detector_config"] == '{"rel_height":0.65}'
        assert df.iloc[0]["processing_version"] == "2.0.0"
        assert bool(df.iloc[0]["selected"]) is True
        assert int(df.iloc[0]["left_base_index"]) == 80
        assert int(df.iloc[0]["right_base_index"]) == 120

    def test_export_results_v2_schema_is_stable_for_legacy_inputs(self):
        """Test export keeps v2 schema columns even with legacy peak payloads."""
        peak_results = [
            {
                "peak_idx": np.array([100], dtype=np.int32),
                "amplitude": np.array([0.2], dtype=np.float32),
                "width_ms": np.array([1.0], dtype=np.float32),
                "area": np.array([0.5], dtype=np.float32),
                "start_idx": np.array([90], dtype=np.int32),
                "end_idx": np.array([110], dtype=np.int32),
            }
        ]

        df = export_results(peak_results, fs=10_000_000)

        assert "prominence_V" in df.columns
        assert "left_base_index" in df.columns
        assert "right_base_index" in df.columns
        assert "detector_preset" in df.columns
        assert "processing_version" in df.columns
        assert np.isnan(df.iloc[0]["prominence_V"])
