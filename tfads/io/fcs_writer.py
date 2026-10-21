"""Write TFADS traces as FCS 3.0 files.

The binary layout follows the project's companion converter,
``matteobroketa/TFADS_to_FCS``.  This writer accepts traces already loaded by
the analyzer, so true binary Excel workbooks can be converted without first
round-tripping through a text export.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from stat import S_IMODE
from typing import Sequence
from uuid import uuid4

import numpy as np

_TEXT_START = 58
_OFFSET_WIDTH = 12


class FCSWriteError(RuntimeError):
    """Raised when a trace cannot be serialized as a valid FCS file."""


def write_fcs(
    data: np.ndarray,
    output_path: str | Path,
    *,
    channel_names: Sequence[str] | None = None,
    fs: float | None = None,
    source_name: str | None = None,
    time_ms: np.ndarray | None = None,
) -> Path:
    """Write channel-first traces to an FCS 3.0 file.

    Parameters
    ----------
    data : np.ndarray
        Numeric array shaped ``(channels, samples)``. Samples become FCS
        events and channels become FCS parameters.
    output_path : str or Path
        Destination FCS path. Parent directories are created if necessary.
    channel_names : sequence of str, optional
        FCS parameter names. Defaults to ``PMT-1``, ``PMT-2``, etc.
    fs : float, optional
        Sampling frequency stored as the optional ``$SRC`` metadata value.
    source_name : str, optional
        Original input filename stored as ``$SRCFILE`` metadata.
    time_ms : np.ndarray, optional
        Optional time parameter with one value per sample. When supplied, it
        is written as the first FCS parameter named ``Time [ms]``.
    """
    values = np.asarray(data, dtype=np.float32)
    if values.ndim != 2:
        raise FCSWriteError("FCS data must be a 2D array shaped (channels, samples)")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise FCSWriteError("FCS data must contain at least one channel and sample")
    if not np.all(np.isfinite(values)):
        raise FCSWriteError("FCS data must contain only finite numeric values")
    if fs is not None and (not np.isfinite(fs) or fs <= 0.0):
        raise FCSWriteError("fs must be a positive finite float")

    n_channels, n_events = values.shape
    if channel_names is None:
        names = [f"PMT-{idx + 1}" for idx in range(n_channels)]
    else:
        names = [
            str(name).strip() or f"P{idx + 1}" for idx, name in enumerate(channel_names)
        ]
        if len(names) != n_channels:
            raise FCSWriteError("channel_names must contain one name per channel")
    if time_ms is not None:
        time_values = np.asarray(time_ms, dtype=np.float32)
        if time_values.ndim != 1 or time_values.size != n_events:
            raise FCSWriteError("time_ms must contain one value per sample")
        if not np.all(np.isfinite(time_values)):
            raise FCSWriteError("time_ms must contain only finite numeric values")
        values = np.vstack((time_values, values))
        names.insert(0, "Time [ms]")
        n_channels += 1

    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    ranges = [_parameter_range(values[idx]) for idx in range(n_channels)]
    keywords: list[tuple[str, str]] = [
        ("$BEGINANALYSIS", "0"),
        ("$ENDANALYSIS", "0"),
        ("$BEGINSTEXT", "0"),
        ("$ENDSTEXT", "0"),
        ("$BEGINDATA", "0" * _OFFSET_WIDTH),
        ("$ENDDATA", "0" * _OFFSET_WIDTH),
        ("$BYTEORD", "1,2,3,4"),
        ("$DATATYPE", "F"),
        ("$MODE", "L"),
        ("$NEXTDATA", "0"),
        ("$PAR", str(n_channels)),
        ("$TOT", str(n_events)),
        ("$DATE", datetime.now().strftime("%d-%b-%Y").upper()),
        ("$CYT", "TFADS"),
        ("$FIL", output_file.name),
    ]
    if fs is not None:
        keywords.append(("$SRC", f"{float(fs):.12g} Hz"))
    if source_name:
        keywords.append(("$SRCFILE", Path(source_name).name))
    for index, name in enumerate(names, start=1):
        keywords.extend(
            [
                (f"$P{index}B", "32"),
                (f"$P{index}E", "0,0"),
                (f"$P{index}N", name),
                (f"$P{index}S", name),
                (f"$P{index}R", str(ranges[index - 1])),
            ]
        )

    text_segment = _build_text_segment(keywords)
    text_end = _TEXT_START + len(text_segment) - 1
    data_start = text_end + 1
    data_end = data_start + (n_events * n_channels * 4) - 1

    begin_data = f"{data_start:0{_OFFSET_WIDTH}d}"
    end_data = f"{data_end:0{_OFFSET_WIDTH}d}"
    patched = [
        (
            key,
            (
                begin_data
                if key == "$BEGINDATA"
                else end_data if key == "$ENDDATA" else value
            ),
        )
        for key, value in keywords
    ]
    text_segment = _build_text_segment(patched)
    if len(text_segment) != text_end - _TEXT_START + 1:
        raise FCSWriteError("FCS text segment changed size while patching offsets")

    header = _fcs_header(_TEXT_START, text_end, data_start, data_end)
    event_data = np.ascontiguousarray(values.T, dtype="<f4")
    previous_mode = None
    if os.name == "posix":
        try:
            previous_mode = S_IMODE(output_file.stat().st_mode)
        except FileNotFoundError:
            pass
    temporary_file = output_file.with_name(f".{output_file.name}.{uuid4().hex}.tmp")
    created = False
    try:
        # Exclusive creation avoids clobbering a collision and respects umask.
        # Publish only a complete file, preserving any previous destination.
        with temporary_file.open("xb") as handle:
            created = True
            handle.write(header)
            handle.write(text_segment)
            handle.write(event_data.tobytes(order="C"))
        if previous_mode is not None:
            temporary_file.chmod(previous_mode)
        temporary_file.replace(output_file)
    finally:
        if created:
            temporary_file.unlink(missing_ok=True)
    return output_file


def _parameter_range(values: np.ndarray) -> int:
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if minimum == maximum:
        return max(1, int(np.ceil(abs(maximum))))
    if minimum < 0.0:
        return max(1, int(np.ceil(maximum - minimum)))
    return max(1, int(np.ceil(maximum)))


def _build_text_segment(keywords: list[tuple[str, str]], delimiter: str = "|") -> bytes:
    parts = [delimiter]
    for key, value in keywords:
        parts.extend((_sanitize(str(key), delimiter), delimiter))
        parts.extend((_sanitize(str(value), delimiter), delimiter))
    return "".join(parts).encode("ascii", errors="replace")


def _sanitize(value: str, delimiter: str) -> str:
    return value.replace(delimiter, delimiter + delimiter)


def _fcs_header(
    text_start: int, text_end: int, data_start: int, data_end: int
) -> bytes:
    fields = (text_start, text_end, data_start, data_end, 0, 0)
    header = "FCS3.0    " + "".join(f"{value:>8d}" for value in fields)
    if len(header) != _TEXT_START:
        raise FCSWriteError("FCS header must be exactly 58 bytes")
    return header.encode("ascii")
