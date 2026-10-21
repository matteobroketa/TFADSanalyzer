"""CSV / TSV / XLSX file loader for TFADS data.

Handles:
- CSV with comma or tab separators
- XLS/XLSX files exported from LabVIEW (often TSV in disguise)
- Auto-detects sampling rate from time column when present
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from tfads.io.constants import N_CHANNELS, DEFAULT_FS


def load_csv(filepath: Path) -> tuple[np.ndarray, Optional[float]]:
    """Load raw voltage traces from a CSV/TSV/XLSX file.

    Expected format (Live Data export from LabVIEW):
        - Columns: Time [ms], PMT1 [Blue], PMT2 [Green], PMT3 [Red]
        - Tab-separated or Excel format
        - Time column used to derive sampling rate

    Parameters
    ----------
    filepath : Path
        Path to the data file.

    Returns
    -------
    tuple[np.ndarray, Optional[float]]
        - data: np.ndarray of shape (n_channels, n_samples), dtype float32
        - fs: detected sampling frequency (or None if not found)
    """
    suffix = filepath.suffix.lower()

    # Excel family (.xls, .xlsx)
    if suffix in (".xls", ".xlsx"):
        try:
            df = pd.read_excel(filepath)
        except Exception:
            try:
                # Try with openpyxl engine explicitly
                df = pd.read_excel(filepath, engine="openpyxl")
            except Exception:
                # Some LabVIEW ".xls" exports are tab/comma text files.
                df = _read_delimited(filepath)
                fs = _extract_fs_from_header(df.columns)
            else:
                fs = None
        else:
            fs = None
    else:
        df = _read_delimited(filepath)
        fs = _extract_fs_from_header(df.columns)

    # Try to derive fs from time column
    if fs is None:
        fs = _derive_fs_from_time(df)

    data = _extract_channels_from_df(df)
    return data, fs


def load_csv_header(filepath: Path) -> dict:
    """Read metadata header from CSV file.

    Returns
    -------
    dict
        Metadata dictionary with keys like 'fs', 'n_channels', etc.
    """
    suffix = filepath.suffix.lower()
    if suffix in (".xls", ".xlsx"):
        try:
            df = pd.read_excel(filepath, nrows=0)
        except Exception:
            try:
                df = pd.read_excel(filepath, nrows=0, engine="openpyxl")
            except Exception:
                df = _read_delimited(filepath, nrows=0)
    else:
        df = _read_delimited(filepath, nrows=0)

    header = {}
    fs = _extract_fs_from_header(df.columns)
    if fs is not None:
        header["fs"] = fs

    header["n_columns"] = len(df.columns)
    return header


def _read_delimited(filepath: Path, *, nrows: int | None = None) -> pd.DataFrame:
    """Keep numeric first rows as samples in headerless text exports."""
    with filepath.open("r", encoding="utf-8-sig", errors="replace") as handle:
        first_line = next((line for line in handle if line.strip()), "")
    separator = "\t" if "\t" in first_line else ","
    fields = next(csv.reader([first_line], delimiter=separator), [])
    nonempty_fields = [field.strip() for field in fields if field.strip()]
    numeric_first_row = bool(nonempty_fields)
    try:
        for field in nonempty_fields:
            float(field)
    except ValueError:
        numeric_first_row = False
    return pd.read_csv(
        filepath,
        sep=separator,
        header=None if numeric_first_row else 0,
        nrows=nrows,
        encoding="utf-8-sig",
    )


def _derive_fs_from_time(df: pd.DataFrame) -> Optional[float]:
    """Derive sampling frequency from a time column.

    Looks for columns named 'Time [ms]', 'time', 't', etc.
    Uses median delta-t to compute fs.
    """
    time_col = None
    col_lower_for_ms = ""
    for col in df.columns:
        col_lower = str(col).lower()
        if "time" in col_lower or col_lower in ("t", "ms", "seconds"):
            time_col = col
            col_lower_for_ms = col_lower
            break

    if time_col is None:
        return None

    try:
        time_values = pd.to_numeric(df[time_col], errors="coerce").values
        time_values = time_values[np.isfinite(time_values)]
        if len(time_values) < 2:
            return None

        # Use ordered deltas first (preserves cadence when timestamps wrap/reset).
        sample = time_values[: min(10000, len(time_values))]
        diffs = np.diff(sample)
        positive_diffs = diffs[diffs > 0]
        # Fallback for unsorted files where ordered deltas are not informative.
        if len(positive_diffs) == 0:
            sorted_sample = np.sort(sample)
            sorted_diffs = np.diff(sorted_sample)
            positive_diffs = sorted_diffs[sorted_diffs > 0]
        if len(positive_diffs) == 0:
            return None
        dt = float(np.median(positive_diffs))

        # If timestamps are quantized (many repeats), median positive diff can
        # overestimate true cadence. Use average cadence over the full span when
        # it suggests a finer resolution. Only do this for monotonic samples.
        span = float(sample[-1] - sample[0])
        has_negative_steps = bool(np.any(diffs < 0))
        positive_ratio = float(len(positive_diffs)) / float(max(1, len(diffs)))
        if (
            span > 0
            and len(sample) > 1
            and not has_negative_steps
            and positive_ratio >= 0.25
        ):
            dt_avg = span / float(len(sample) - 1)
            if 0 < dt_avg < dt:
                dt = dt_avg

        if dt <= 0:
            return None

        fs_assume_seconds = 1.0 / dt
        fs_assume_milliseconds = 1000.0 / dt
        plausible_s = 1e5 <= fs_assume_seconds <= 1e8
        plausible_ms = 1e5 <= fs_assume_milliseconds <= 1e8

        # Unit resolution:
        # 1) explicit unit in header
        # 2) fallback to alternate unit if explicit unit gives implausible fs
        # 3) if no explicit unit, pick most plausible value near default fs
        col_name = col_lower_for_ms
        is_labeled_ms = (
            "[ms]" in col_name
            or "(ms)" in col_name
            or col_name.strip() == "ms"
            or "millisecond" in col_name
        )
        is_labeled_s = "[s]" in col_name or "(s)" in col_name or "second" in col_name

        if is_labeled_ms:
            fs = (
                fs_assume_milliseconds
                if plausible_ms or not plausible_s
                else fs_assume_seconds
            )
        elif is_labeled_s:
            fs = (
                fs_assume_seconds
                if plausible_s or not plausible_ms
                else fs_assume_milliseconds
            )
        else:
            if plausible_s and plausible_ms:
                if abs(fs_assume_milliseconds - DEFAULT_FS) < abs(
                    fs_assume_seconds - DEFAULT_FS
                ):
                    fs = fs_assume_milliseconds
                else:
                    fs = fs_assume_seconds
            elif plausible_ms:
                fs = fs_assume_milliseconds
            else:
                fs = fs_assume_seconds

        # Stabilize values that are effectively integer Hz but with floating noise.
        if abs(fs - round(fs)) < 1e-6 * max(1.0, fs):
            fs = float(round(fs))
        return fs
    except Exception:
        return None


def _extract_fs_from_header(columns) -> Optional[float]:
    """Try to extract sampling frequency from CSV column names.

    Looks for patterns like 'fs=10000000' or 'sample_rate=10MHz'.
    """
    for col in columns:
        col_lower = str(col).lower()
        if "fs" in col_lower or "sample_rate" in col_lower or "sampling" in col_lower:
            match = re.search(r"([\d.]+(?:e[+-]?\d+)?)\s*([kmg]?hz)?", col_lower)
            if match:
                try:
                    value = float(match.group(1))
                    unit = (match.group(2) or "").lower()
                    if unit == "khz":
                        value *= 1_000.0
                    elif unit == "mhz":
                        value *= 1_000_000.0
                    elif unit == "ghz":
                        value *= 1_000_000_000.0
                    return value
                except ValueError:
                    pass
    return None


def _extract_channels_from_df(df: pd.DataFrame) -> np.ndarray:
    """Extract PMT channel columns from a DataFrame.

    Handles LabVIEW-style column names: PMT1 [Blue], PMT2 [Green], PMT3 [Red]
    Also handles generic numeric columns.

    Returns
    -------
    np.ndarray
        Shape (n_channels, n_samples), dtype float32.
    """
    n_cols = len(df.columns)

    # Map known LabVIEW column name patterns
    pmt_patterns = [
        r"pmt\s*1|pmt-1|pmt1.*blue",
        r"pmt\s*2|pmt-2|pmt2.*green",
        r"pmt\s*3|pmt-3|pmt3.*red",
    ]

    channels = []
    for pattern in pmt_patterns:
        for col in df.columns:
            if re.search(pattern, str(col), re.IGNORECASE):
                col_data = pd.to_numeric(df[col], errors="coerce").values.astype(
                    np.float32
                )
                channels.append(col_data)
                break

    if len(channels) == N_CHANNELS:
        return np.array(channels, dtype=np.float32)

    # Fallback: skip time-like columns, use rest
    non_time_cols = []
    for col in df.columns:
        col_lower = str(col).lower()
        if "time" in col_lower or col_lower in ("t", "ms", "seconds"):
            continue
        non_time_cols.append(col)

    if len(non_time_cols) >= N_CHANNELS:
        channels = []
        for col in non_time_cols[:N_CHANNELS]:
            col_data = pd.to_numeric(df[col], errors="coerce").values.astype(np.float32)
            channels.append(col_data)
        return np.array(channels, dtype=np.float32)
    elif len(non_time_cols) > 0:
        channels = []
        for col in non_time_cols:
            col_data = pd.to_numeric(df[col], errors="coerce").values.astype(np.float32)
            channels.append(col_data)
        data = np.array(channels, dtype=np.float32)
        # Pad to N_CHANNELS
        if data.shape[0] < N_CHANNELS:
            padded = np.zeros((N_CHANNELS, data.shape[1]), dtype=np.float32)
            padded[: data.shape[0]] = data
            data = padded
        return data
    elif n_cols >= N_CHANNELS:
        # Use first N_CHANNELS numeric columns
        channels = []
        for i in range(N_CHANNELS):
            col_data = pd.to_numeric(df.iloc[:, i], errors="coerce").values.astype(
                np.float32
            )
            channels.append(col_data)
        return np.array(channels, dtype=np.float32)
    else:
        # Single column
        data = np.array(
            [pd.to_numeric(df.iloc[:, 0], errors="coerce").values], dtype=np.float32
        )
        padded = np.zeros((N_CHANNELS, data.shape[1]), dtype=np.float32)
        padded[0] = data[0]
        return padded
