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


def test_analysis_inspector_overview_updates_for_v2_results(qapp):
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
    assert "Rejected 2" in window.overview_summary_label.text()

    window.close()
