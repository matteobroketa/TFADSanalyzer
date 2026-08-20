import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from tfads.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _make_v2_channel(height_values: list[float]) -> dict[str, np.ndarray]:
    n = len(height_values)
    peak_idx = np.arange(n, dtype=np.int32)
    heights = np.array(height_values, dtype=np.float32)
    widths = np.full(n, 0.2, dtype=np.float32)
    areas = np.array(height_values, dtype=np.float32) * np.float32(0.04)
    return {
        "peak_idx": peak_idx,
        "height_V": heights,
        "width_ms": widths,
        "area_Vms": areas,
        "prominence_V": np.array(height_values, dtype=np.float32),
        "left_base_idx": peak_idx,
        "right_base_idx": peak_idx + 1,
        "start_idx": peak_idx,
        "end_idx": peak_idx + 1,
    }


def _make_legacy_channel(amplitude_values: list[float]) -> dict[str, np.ndarray]:
    n = len(amplitude_values)
    peak_idx = np.arange(n, dtype=np.int32)
    amplitude = np.array(amplitude_values, dtype=np.float32)
    widths = np.full(n, 0.2, dtype=np.float32)
    area = amplitude * np.float32(0.04)
    return {
        "peak_idx": peak_idx,
        "amplitude": amplitude,
        "width_ms": widths,
        "area": area,
    }


def test_analysis_inspector_tabs_and_overview_updates_for_v2_results(qapp):
    window = MainWindow()

    tab_names = [
        window.analysis_inspector_tabs.tabText(i)
        for i in range(window.analysis_inspector_tabs.count())
    ]
    assert tab_names == [
        "Overview",
        "Gating",
        "Secondary/Derived",
        "Peak Table",
        "Performance",
    ]
    assert len(window.scatter_panels) == 3
    assert window.spacing_panel is not None
    assert window.secondary_group is not None

    result_payload = {
        "channels": [
            _make_v2_channel([0.30, 0.55]),
            _make_v2_channel([0.45]),
            _make_v2_channel([0.25, 0.35, 0.40]),
        ],
        "summary": {"rejections": {"total": 2}},
        "timings": {
            "total_s": 0.014,
            "channels": [
                {"channel_index": 0, "total_s": 0.003},
                {"channel_index": 1, "total_s": 0.004},
                {"channel_index": 2, "total_s": 0.007},
            ],
        },
    }

    window._on_analysis_finished(result_payload)

    assert "Detected 2" in window.overview_labels[0].text()
    assert "Detected 1" in window.overview_labels[1].text()
    assert "Detected 3" in window.overview_labels[2].text()
    assert "Selected 2" in window.overview_labels[0].text()
    assert "Rejected 2" in window.overview_summary_label.text()
    assert "0.014s" in window.performance_summary_label.text()
    assert window.peak_table.rowCount() == 6
    assert "6 detected peaks" in window.peak_table_summary_label.text()

    window.peak_table.selectRow(0)
    qapp.processEvents()
    assert "Focused" in window.peak_detail_label.text()

    window.close()


def test_analysis_inspector_overview_handles_legacy_payload(qapp):
    window = MainWindow()

    legacy_payload = [
        _make_legacy_channel([0.20, 0.50]),
        _make_legacy_channel([0.40]),
        _make_legacy_channel([0.30, 0.45, 0.55]),
    ]
    window._on_analysis_finished(legacy_payload)

    assert "Detected 2" in window.overview_labels[0].text()
    assert "Detected 1" in window.overview_labels[1].text()
    assert "Detected 3" in window.overview_labels[2].text()
    assert "Rejected 0" in window.overview_summary_label.text()
    assert "0.000s" in window.performance_summary_label.text()

    window.close()


def test_analysis_inspector_selected_counts_refresh_after_gating_update(qapp):
    window = MainWindow()
    result_payload = {
        "channels": [
            _make_v2_channel([0.30, 0.55]),
            _make_v2_channel([0.45]),
            _make_v2_channel([0.25, 0.35, 0.40]),
        ],
        "summary": {"rejections": {"total": 0}},
        "timings": {"total_s": 0.010, "channels": []},
    }
    window._on_analysis_finished(result_payload)

    assert "Selected 2" in window.overview_labels[0].text()

    window._primary_gates["width_min"] = 0.21
    window._primary_gates["width_max"] = 50.0
    window._update_gating()

    assert "Selected 0" in window.overview_labels[0].text()

    window.close()


def test_apply_session_updates_detector_preset_runtime_state(qapp):
    window = MainWindow()
    window._session.session["detector"]["preset"] = "conservative"
    window._apply_session()
    assert window._detector_preset == "conservative"
    window.close()


def test_channel_controls_resize_for_non_three_channel_data(qapp):
    """Channel controls and inspector panels follow arbitrary input widths."""
    window = MainWindow()

    window._configure_channel_count(4)

    assert window._n_channels == 4
    assert len(window.gain_spinboxes) == 4
    assert len(window.channel_visible_checks) == 4
    assert len(window.scatter_panels) == 4
    assert len(window.overview_labels) == 4
    assert window.pmt_selector.maximum() == 4

    window.close()
