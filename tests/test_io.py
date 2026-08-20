"""Tests for TFADS I/O module."""

import numpy as np
import pytest
from pathlib import Path

from tfads.io.loader import (
    load_trace,
    register_loader,
    unregister_loader,
    list_registered_loaders,
)
from tfads.io.csv_loader import (
    load_csv,
    _extract_fs_from_header,
    _derive_fs_from_time,
)
from tfads.io.constants import DEFAULT_FS
from tfads.io.fcs_writer import FCSWriteError, write_fcs
from tfads.io.diagnostics import summarize_trace


class TestCSVLoader:
    """Test CSV loading functionality."""

    def test_load_csv_three_channels(self, tmp_path):
        """Test loading a CSV with three PMT channels."""
        csv_path = tmp_path / "test.csv"
        n_samples = 1000
        data = np.random.randn(3, n_samples).astype(np.float32)

        with open(csv_path, "w") as f:
            f.write("time,PMT-1,PMT-2,PMT-3\n")
            for i in range(n_samples):
                f.write(f"{i/DEFAULT_FS},{data[0,i]},{data[1,i]},{data[2,i]}\n")

        loaded_data, fs = load_csv(csv_path)

        assert loaded_data.shape == (3, n_samples)
        assert loaded_data.dtype == np.float32

    def test_load_csv_no_header(self, tmp_path):
        """Test loading a CSV without header."""
        csv_path = tmp_path / "test.csv"
        n_samples = 500
        data = np.random.randn(3, n_samples).astype(np.float32)

        with open(csv_path, "w") as f:
            for i in range(n_samples):
                f.write(f"{data[0,i]},{data[1,i]},{data[2,i]}\n")

        loaded_data, fs = load_csv(csv_path)

        assert loaded_data.shape[0] == 3
        assert fs is None

    def test_load_tsv(self, tmp_path):
        """Test loading tab-separated file."""
        tsv_path = tmp_path / "test.tsv"
        n_samples = 200

        with open(tsv_path, "w") as f:
            f.write("Time [ms]\tPMT1 [Blue]\tPMT2 [Green]\tPMT3 [Red]\n")
            for i in range(n_samples):
                f.write(f"{i*0.01}\t{0.1}\t{0.2}\t{0.3}\n")

        loaded_data, fs = load_csv(tsv_path)

        assert loaded_data.shape[0] == 3
        assert loaded_data.shape[1] == n_samples

    def test_load_xls_text_fallback(self, tmp_path):
        """Test loading LabVIEW-style text exports with .xls extension."""
        xls_path = tmp_path / "test.xls"
        n_samples = 150

        with open(xls_path, "w") as f:
            f.write("Time [ms]\tPMT1 [Blue]\tPMT2 [Green]\tPMT3 [Red]\n")
            for i in range(n_samples):
                f.write(f"{i*0.01}\t0.1\t0.2\t0.3\n")

        loaded_data, fs = load_csv(xls_path)
        assert loaded_data.shape == (3, n_samples)
        assert fs is not None

    def test_load_labview_xlsx(self):
        """Test loading real LabVIEW xlsx export."""
        xlsx_path = Path("Example_data/Live Data_time(ms)_PMT1_PMT2_PMT3.xlsx")
        if not xlsx_path.exists():
            pytest.skip("Example data not available")

        loaded_data, fs = load_csv(xlsx_path)

        assert loaded_data.shape == (3, 99999)
        assert loaded_data.dtype == np.float32
        # PMT2 has real signal
        assert np.max(loaded_data[1]) > 5.0
        # fs derived from time column should be in reasonable range
        assert fs is not None
        assert 1e6 < fs < 1e8  # between 1 MHz and 100 MHz

    def test_extract_fs_from_header(self):
        """Test extracting fs from column names."""
        columns = ["time", "fs=10000000", "PMT-1"]
        fs = _extract_fs_from_header(columns)
        assert fs == 10000000.0

    def test_extract_fs_not_found(self):
        """Test fs extraction when not present."""
        columns = ["time", "PMT-1", "PMT-2"]
        fs = _extract_fs_from_header(columns)
        assert fs is None

    def test_derive_fs_from_time(self):
        """Test deriving fs from time column."""
        import pandas as pd

        # Simulate 10 MHz sampling, time in ms
        # 10 MHz = 0.0001 ms per sample
        n = 1000
        time_ms = np.arange(n) * 0.0001  # 10 MHz
        df = pd.DataFrame({"Time [ms]": time_ms, "PMT1": np.zeros(n)})
        fs = _derive_fs_from_time(df)
        assert fs is not None
        assert abs(fs - 10_000_000) < 1_000_000  # within 10%


class TestBinaryLoader:
    """Test binary loading functionality."""

    def test_load_binary(self, tmp_path):
        """Test loading binary data."""
        bin_path = tmp_path / "test.bin"
        n_samples = 999  # Must be divisible by 3 for clean interleaving
        data = np.random.randint(-1000, 1000, size=(3, n_samples)).astype(np.int16)

        # Write interleaved binary
        interleaved = data.T.flatten()
        interleaved.tofile(bin_path)

        loaded_data = load_trace(bin_path, fs=DEFAULT_FS)

        assert loaded_data.shape == (3, n_samples)
        assert loaded_data.dtype == np.float32

    def test_load_binary_raw_int16(self, tmp_path):
        """Test that raw int16 data (no header) loads correctly."""
        bin_path = tmp_path / "raw.bin"
        n_samples = 3000
        raw = np.arange(3 * n_samples, dtype=np.int16)
        raw.tofile(bin_path)

        loaded = load_trace(bin_path, fs=DEFAULT_FS)
        assert loaded.shape == (3, n_samples)


class TestHDF5Loader:
    """Test HDF5 loading functionality."""

    def test_load_hdf5(self, tmp_path):
        """Test loading HDF5 data."""
        pytest.importorskip("h5py")
        import h5py

        h5_path = tmp_path / "test.h5"
        n_samples = 500
        data = np.random.randn(3, n_samples).astype(np.float32)

        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("data", data=data)
            f.attrs["fs"] = DEFAULT_FS

        loaded_data = load_trace(h5_path)

        assert loaded_data.shape == (3, n_samples)
        assert loaded_data.dtype == np.float32


class TestLoader:
    """Test the main loader function."""

    def test_load_trace_file_not_found(self):
        """Test loading non-existent file."""
        with pytest.raises(FileNotFoundError):
            load_trace(Path("/nonexistent/file.csv"))

    def test_load_trace_unsupported_format(self, tmp_path):
        """Test loading unsupported format."""
        txt_path = tmp_path / "test.txt"
        txt_path.write_text("test")

        with pytest.raises(ValueError):
            load_trace(txt_path)

    def test_load_trace_returns_detected_fs(self, tmp_path):
        """Test that loader can return resolved sampling rate metadata."""
        csv_path = tmp_path / "timed.csv"
        n_samples = 1000
        fs_expected = 10_000_000

        with open(csv_path, "w") as f:
            f.write("Time [ms],PMT-1,PMT-2,PMT-3\n")
            for i in range(n_samples):
                t_ms = i / fs_expected * 1000.0
                f.write(f"{t_ms:.7f},0.1,0.2,0.3\n")

        data, resolved_fs = load_trace(csv_path, fs=1_000_000, return_fs=True)

        assert data.shape == (3, n_samples)
        assert resolved_fs > 1e6
        assert resolved_fs < 1e8

    def test_load_real_labview_data(self):
        """Integration test: load real LabVIEW data and run peak detection."""
        xlsx_path = Path("Example_data/Live Data_time(ms)_PMT1_PMT2_PMT3.xlsx")
        if not xlsx_path.exists():
            pytest.skip("Example data not available")

        from tfads.api import load_data, detect_peaks

        result = load_data(xlsx_path)

        assert result["data"].shape[0] == 3
        assert result["data"].shape[1] == 99999
        assert result["data"].dtype == np.float32
        assert result["n_channels"] == 3
        assert result["n_samples"] == 99999

        # Run peak detection
        peaks = detect_peaks(
            result["data"],
            result["fs"],
            thresh_up=10.0,
            thresh_low=9.0,
            min_spacing_ms=0.1,
        )

        # Should find peaks in PMT2 channel
        assert len(peaks) == 3
        # PMT2 (index 1) should have peaks
        total_pmt2_peaks = len(peaks[1]["peak_idx"])
        assert total_pmt2_peaks > 0

    def test_custom_loader_registration(self, tmp_path):
        """Test plugin-style custom loader registration and use."""
        custom_path = tmp_path / "sample.custom"
        custom_path.write_bytes(b"unused")

        def _custom_loader(_filepath, fs):
            data = np.ones((3, 5), dtype=np.float32)
            return data, fs + 123.0

        register_loader(".custom", _custom_loader)
        try:
            assert ".custom" in list_registered_loaders()
            data, resolved_fs = load_trace(custom_path, fs=1000.0, return_fs=True)
            assert data.shape == (3, 5)
            assert np.allclose(data, 1.0)
            assert resolved_fs == 1123.0
        finally:
            unregister_loader(".custom")

    def test_load_trace_uses_fcs_loader(self, tmp_path, monkeypatch):
        """Test that .fcs extension is routed through load_fcs."""
        fcs_path = tmp_path / "sample.fcs"
        fcs_path.write_bytes(b"stub")

        called = {"value": False}

        def _fake_load_fcs(_filepath):
            called["value"] = True
            return np.full((3, 7), 2.0, dtype=np.float32), 123456.0

        monkeypatch.setattr("tfads.io.loader.load_fcs", _fake_load_fcs)

        data, resolved_fs = load_trace(fcs_path, fs=1_000_000, return_fs=True)
        assert called["value"]
        assert data.shape == (3, 7)
        assert np.allclose(data, 2.0)
        assert resolved_fs == 123456.0


def test_summarize_trace_reports_finite_values_and_channel_warnings():
    """Expose actionable QC details without changing the loaded trace."""
    data = np.array(
        [[1.0, 1.0, 1.0], [0.0, np.nan, np.inf]],
        dtype=np.float32,
    )

    report = summarize_trace(data, fs=1000.0)

    assert report["n_channels"] == 2
    assert report["n_samples"] == 3
    assert report["nonfinite_count"] == 2
    assert report["finite_fraction"] == pytest.approx(4.0 / 6.0)
    assert report["constant_channels"] == [0, 1]
    assert any("non-finite" in warning for warning in report["warnings"])
    assert any("PMT-1" in warning for warning in report["warnings"])


class TestFCSWriter:
    """Test FCS 3.0 export for loaded traces."""

    def test_write_fcs_roundtrip(self, tmp_path):
        """Written FCS data can be read back with the project FCS parser."""
        pytest.importorskip("fcsparser")
        from fcsparser import parse

        source = np.array([[0.1, 0.2, 0.3], [1.0, 1.5, 2.0]], dtype=np.float32)
        output_path = write_fcs(
            source,
            tmp_path / "trace.fcs",
            channel_names=["PMT-1", "PMT-2"],
            fs=10_000_000,
            source_name="trace.xlsx",
            time_ms=np.array([0.0, 0.0001, 0.0002], dtype=np.float32),
        )

        metadata, frame = parse(str(output_path), reformat_meta=True)

        assert output_path.exists()
        assert frame.shape == (3, 3)
        assert list(frame.columns) == ["Time [ms]", "PMT-1", "PMT-2"]
        assert np.allclose(frame.iloc[:, 1:].to_numpy(), source.T)
        assert int(metadata["$TOT"]) == 3
        assert int(metadata["$PAR"]) == 3

    @pytest.mark.parametrize(
        "bad_data", [np.array([]), np.array([[np.nan]], dtype=np.float32)]
    )
    def test_write_fcs_rejects_invalid_data(self, tmp_path, bad_data):
        """Invalid trace arrays fail before creating an output file."""
        with pytest.raises(FCSWriteError):
            write_fcs(bad_data, tmp_path / "invalid.fcs")
