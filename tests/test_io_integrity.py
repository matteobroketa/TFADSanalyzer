"""Regression tests for preserving samples and existing exports."""

import os
import struct
from stat import S_IMODE

import numpy as np
import pytest

from tfads.io.binary_loader import load_binary
from tfads.io.csv_loader import load_csv
from tfads.io.fcs_writer import write_fcs


@pytest.mark.parametrize(
    "suffix,delimiter", [(".csv", ","), (".tsv", "\t"), (".xls", "\t")]
)
@pytest.mark.parametrize("n_samples", [1, 5])
def test_headerless_text_preserves_every_sample(tmp_path, suffix, delimiter, n_samples):
    values = np.arange(n_samples * 3, dtype=np.float32).reshape(n_samples, 3) + 0.25
    source = tmp_path / ("trace" + suffix)
    np.savetxt(source, values, delimiter=delimiter)

    loaded, detected_fs = load_csv(source)

    np.testing.assert_array_equal(loaded, values.T)
    assert detected_fs is None


def test_headerless_text_handles_bom_and_leading_blank_lines(tmp_path):
    source = tmp_path / "trace.csv"
    source.write_text("\n\n1,2,3\n4,5,6\n", encoding="utf-8-sig")

    loaded, _ = load_csv(source)

    np.testing.assert_array_equal(loaded, [[1, 4], [2, 5], [3, 6]])


@pytest.mark.parametrize("n_channels", [1, 2, 3, 4, 16])
def test_binary_header_channel_count_preserves_interleaving(tmp_path, n_channels):
    values = np.arange(n_channels * 6, dtype=np.int16).reshape(6, n_channels)
    source = tmp_path / "trace.bin"
    header = struct.pack("=di", 2_000_000.0, n_channels).ljust(64, b"\0")
    source.write_bytes(header + values.tobytes())

    loaded, detected_fs = load_binary(source)

    np.testing.assert_array_equal(loaded, values.T.astype(np.float32))
    assert detected_fs == 2_000_000.0


@pytest.mark.parametrize("header", [False, True])
def test_binary_rejects_incomplete_sample_frames(tmp_path, header):
    source = tmp_path / "truncated.bin"
    prefix = struct.pack("=di", 2_000_000.0, 3).ljust(64, b"\0") if header else b""
    source.write_bytes(prefix + np.arange(7, dtype=np.int16).tobytes())

    with pytest.raises(ValueError, match="complete.*3.*channel"):
        load_binary(source)


def test_binary_header_without_samples_is_not_treated_as_trace_data(tmp_path):
    source = tmp_path / "empty.bin"
    source.write_bytes(struct.pack("=di", 2_000_000.0, 3).ljust(64, b"\0"))

    with pytest.raises(ValueError, match="too small"):
        load_binary(source)


@pytest.mark.parametrize("existing", [False, True])
def test_failed_fcs_payload_keeps_destination_intact(tmp_path, monkeypatch, existing):
    destination = tmp_path / "trace.fcs"
    original = b"previous successful export"
    if existing:
        destination.write_bytes(original)

    class FailedPayload:
        def tobytes(self, **kwargs):
            raise MemoryError("simulated payload serialization failure")

    monkeypatch.setattr(
        "tfads.io.fcs_writer.np.ascontiguousarray",
        lambda *args, **kwargs: FailedPayload(),
    )
    with pytest.raises(MemoryError, match="serialization failure"):
        write_fcs(np.ones((3, 5), dtype=np.float32), destination)

    if existing:
        assert destination.read_bytes() == original
    else:
        assert not destination.exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == (
        ["trace.fcs"] if existing else []
    )


def test_fcs_temporary_name_collision_never_removes_existing_file(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    destination = tmp_path / "trace.fcs"
    collision = tmp_path / ".trace.fcs.fixed.tmp"
    collision.write_bytes(b"another export owns this file")
    monkeypatch.setattr(
        "tfads.io.fcs_writer.uuid4", lambda: SimpleNamespace(hex="fixed")
    )

    with pytest.raises(FileExistsError):
        write_fcs(np.ones((3, 5), dtype=np.float32), destination)

    assert collision.read_bytes() == b"another export owns this file"
    assert not destination.exists()


def test_failed_fcs_replace_preserves_previous_export(tmp_path, monkeypatch):
    from pathlib import Path

    destination = tmp_path / "trace.fcs"
    destination.write_bytes(b"previous successful export")

    def deny_replace(self, target):
        raise PermissionError("destination is in use")

    monkeypatch.setattr(Path, "replace", deny_replace)
    with pytest.raises(PermissionError, match="destination is in use"):
        write_fcs(np.ones((3, 5), dtype=np.float32), destination)

    assert destination.read_bytes() == b"previous successful export"
    assert [path.name for path in tmp_path.iterdir()] == ["trace.fcs"]


def test_fcs_successfully_replaces_existing_export_with_final_metadata(tmp_path):
    from fcsparser import parse

    destination = tmp_path / "trace.fcs"
    destination.write_bytes(b"old export")
    values = np.arange(15, dtype=np.float32).reshape(3, 5)
    write_fcs(values, destination)
    metadata, frame = parse(str(destination), reformat_meta=True)

    assert metadata["$FIL"] == "trace.fcs"
    np.testing.assert_array_equal(frame.to_numpy(), values.T)
    assert [path.name for path in tmp_path.iterdir()] == ["trace.fcs"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permission semantics")
def test_fcs_replacement_preserves_existing_permissions(tmp_path):
    destination = tmp_path / "trace.fcs"
    destination.write_bytes(b"old export")
    destination.chmod(0o640)

    write_fcs(np.ones((3, 5), dtype=np.float32), destination)

    assert S_IMODE(destination.stat().st_mode) == 0o640


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permission semantics")
def test_new_fcs_export_respects_normal_creation_permissions(tmp_path):
    reference = tmp_path / "reference"
    reference.write_bytes(b"reference")
    destination = tmp_path / "trace.fcs"

    write_fcs(np.ones((3, 5), dtype=np.float32), destination)

    assert S_IMODE(destination.stat().st_mode) == S_IMODE(reference.stat().st_mode)
