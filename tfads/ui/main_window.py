"""Main window for TFADS-Analysis Desktop Application.

Qt-based UI with docking layout, timeline view, scatter plots, and controls panel.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QStandardPaths, QThread, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from tfads import __version__
from tfads.analysis.model import (
    DetectorConfigOverride,
    DetectorPreset,
    resolve_detector_config,
)
from tfads.gating.engine import apply_gating, validate_gates
from tfads.io.diagnostics import summarize_trace
from tfads.io.fcs_writer import FCSWriteError, write_fcs
from tfads.io.loader import load_trace
from tfads.peaks.engine_v2 import (
    DetectionCancelled,
    detect_peaks_channel_v2,
    detect_peaks_v2,
)
from tfads.settings.session import SessionManager
from tfads.viz.scatter import ScatterPlotPanel, SpacingHistogramPanel
from tfads.viz.timeline import CHANNEL_COLORS, CHANNEL_NAMES, COLORS, TimelineView


class _SortableTableItem(QTableWidgetItem):
    """Table item that sorts by its numeric value when one is supplied."""

    def __init__(self, text: str, sort_value=None):
        super().__init__(text)
        if sort_value is not None:
            self.setData(Qt.UserRole + 1, sort_value)

    def __lt__(self, other):
        left = self.data(Qt.UserRole + 1)
        right = other.data(Qt.UserRole + 1)
        if left is not None and right is not None:
            try:
                return left < right
            except TypeError:
                pass
        return super().__lt__(other)


class AnalysisWorker(QThread):
    """Background thread for peak detection to keep UI responsive."""

    progress = Signal(int)
    stage = Signal(str)
    finished = Signal(object)  # peak_results
    error = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        data: np.ndarray,
        fs: float,
        thresh_up: float,
        thresh_low: float,
        min_spacing_ms: float,
        detector_preset: str = "balanced",
        rel_height: float = 0.5,
    ):
        super().__init__()
        self.data = data
        self.fs = fs
        self.thresh_up = thresh_up
        self.thresh_low = thresh_low
        self.min_spacing_ms = min_spacing_ms
        self.detector_preset = detector_preset
        self.rel_height = rel_height
        self._cancel_requested = False

    def request_cancel(self):
        """Request cancellation at the next safe channel boundary."""
        self._cancel_requested = True

    def _is_cancelled(self) -> bool:
        return bool(self._cancel_requested)

    def _report_channel_progress(self, completed: int, total: int):
        """Translate engine progress into a UI-friendly 2-100% range."""
        if self._is_cancelled():
            return
        total = max(1, int(total))
        pct = 2 + int(round(96.0 * float(completed) / float(total)))
        self.progress.emit(min(98, max(2, pct)))
        self.stage.emit(f"Analyzed PMT-{completed} of {total}...")

    def run(self):
        try:
            thresh_up = np.float32(self.thresh_up)
            min_spacing = np.float32(self.min_spacing_ms)
            min_peak_distance_samples = max(
                1, int(round(float(min_spacing) * float(self.fs) / 1000.0))
            )
            try:
                preset = DetectorPreset(str(self.detector_preset))
            except ValueError:
                preset = DetectorPreset.BALANCED
            config = resolve_detector_config(
                preset,
                overrides=DetectorConfigOverride(
                    name="ui-balanced",
                    prominence_min=float(thresh_up),
                    min_peak_distance_samples=min_peak_distance_samples,
                    rel_height=float(self.rel_height),
                ),
            )

            # Warm-up compile so the first channel does not sit at 0% for long.
            self.stage.emit("Compiling analysis engine...")
            _ = detect_peaks_channel_v2(
                signal=np.zeros(16, dtype=np.float32),
                fs=self.fs,
                config=config,
            )

            self.progress.emit(2)
            self.stage.emit("Analyzing channels...")
            t0 = time.perf_counter()
            result_payload = detect_peaks_v2(
                data=self.data,
                fs=self.fs,
                config=config,
                progress_callback=self._report_channel_progress,
                cancel_callback=self._is_cancelled,
            )
            if self._is_cancelled():
                raise DetectionCancelled("Peak detection cancelled")
            elapsed_s = time.perf_counter() - t0
            channel_timings = result_payload.get("timings", {}).get("channels", [])
            for timing in channel_timings:
                ch_idx = int(timing.get("channel_index", 0))
                ch_total = float(timing.get("total_s", 0.0))
                self.stage.emit(f"PMT-{ch_idx + 1} done ({ch_total:.1f}s)")
            self.progress.emit(100)
            self.stage.emit(f"Analysis complete ({elapsed_s:.1f}s)")
            self.finished.emit(result_payload)
        except DetectionCancelled:
            self.cancelled.emit()
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self._data: Optional[np.ndarray] = None
        self._raw_data: Optional[np.ndarray] = None
        self._data_filepath: Optional[str] = None
        self._fs: float = 10_000_000
        self._n_channels = 3
        self._peak_results = []
        self._masks = []
        self._analysis_summary: dict = {}
        self._analysis_timings: dict = {}
        self._data_qc: dict[str, object] = {}
        self._session = SessionManager()
        self._analysis_thread: Optional[AnalysisWorker] = None
        self._primary_gates = {
            "amp_min": 0.0,
            "amp_max": 50.0,
            "width_min": 0.0,
            "width_max": 50.0,
        }
        self._secondary_gates = {
            "area_min": 0.0,
            "area_max": 50.0,
        }
        self._time_gating_enabled = False
        self._time_gates: list[tuple[float, float]] = []
        self._time_scale = 1.0
        self._detector_preset = "balanced"
        self._detector_rel_height = 0.5
        self._channel_display = {
            idx: {
                "visible": True,
                "order": idx + 1,
                "color": CHANNEL_COLORS[idx],
                "opacity": 1.0,
            }
            for idx in range(3)
        }
        self._recovery_path = self._default_recovery_path()
        self._recovery_timer = QTimer(self)
        self._recovery_timer.setSingleShot(True)
        self._recovery_timer.setInterval(750)
        self._recovery_timer.timeout.connect(self._write_recovery_session)

        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_status_bar()
        self._setup_docks()
        self._session.set_time_scale(self._time_scale)
        self._session.set_channel_display(self._channel_display)

    def _setup_ui(self):
        """Initialize main window properties."""
        self.setWindowTitle(f"TFADS-Analysis Desktop v{__version__}")
        self.resize(1400, 900)

        # Central widget
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(4, 4, 4, 4)

    @staticmethod
    def _default_recovery_path() -> Path:
        """Return the per-user autosave path without touching the repository."""
        app_dir = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.AppLocalDataLocation
        )
        if not app_dir:
            app_dir = str(Path.home() / ".tfads-analysis")
        return Path(app_dir) / "session-recovery.json"

    def _setup_menu(self):
        """Create menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        self.action_open = QAction("&Open...", self)
        self.action_open.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.action_open.triggered.connect(self._on_open_file)
        file_menu.addAction(self.action_open)

        self.action_save_session = QAction("&Save Session", self)
        self.action_save_session.setShortcut(QKeySequence.StandardKey.Save)
        self.action_save_session.triggered.connect(self._on_save_session)
        file_menu.addAction(self.action_save_session)

        self.action_load_session = QAction("&Load Session...", self)
        self.action_load_session.setShortcut(QKeySequence("Ctrl+O"))
        self.action_load_session.triggered.connect(self._on_load_session)
        file_menu.addAction(self.action_load_session)

        self.action_restore_recovery = QAction("Restore Last Autosave", self)
        self.action_restore_recovery.triggered.connect(self._on_restore_recovery)
        self.action_restore_recovery.setEnabled(self._recovery_path.exists())
        file_menu.addAction(self.action_restore_recovery)

        file_menu.addSeparator()

        self.action_export_csv = QAction("Export &Peaks (CSV)...", self)
        self.action_export_csv.setShortcut(QKeySequence("Ctrl+E"))
        self.action_export_csv.triggered.connect(self._on_export_csv)
        file_menu.addAction(self.action_export_csv)

        self.action_export_excel = QAction("Export Peaks (&Excel)...", self)
        self.action_export_excel.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.action_export_excel.triggered.connect(self._on_export_excel)
        file_menu.addAction(self.action_export_excel)

        self.action_export_fcs = QAction("Export Raw Data (FCS)...", self)
        self.action_export_fcs.setShortcut(QKeySequence("Ctrl+Alt+E"))
        self.action_export_fcs.triggered.connect(self._on_export_fcs)
        file_menu.addAction(self.action_export_fcs)

        self.action_export_figures = QAction("Export &Figures...", self)
        self.action_export_figures.triggered.connect(self._on_export_figures)
        file_menu.addAction(self.action_export_figures)

        file_menu.addSeparator()

        self.action_exit = QAction("E&xit", self)
        self.action_exit.setShortcut(QKeySequence.Quit)
        self.action_exit.triggered.connect(self.close)
        file_menu.addAction(self.action_exit)

        # Edit menu
        edit_menu = menubar.addMenu("&Edit")

        self.action_run_analysis = QAction("&Run Analysis", self)
        self.action_run_analysis.setShortcut(QKeySequence("Ctrl+R"))
        self.action_run_analysis.triggered.connect(self._on_run_analysis)
        edit_menu.addAction(self.action_run_analysis)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        self.action_about = QAction("&About", self)
        self.action_about.triggered.connect(self._on_about)
        help_menu.addAction(self.action_about)

    def _setup_toolbar(self):
        """Create toolbar with common actions."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addAction(self.action_open)
        toolbar.addAction(self.action_run_analysis)
        toolbar.addSeparator()
        toolbar.addAction(self.action_export_csv)
        toolbar.addAction(self.action_export_fcs)

    def _setup_status_bar(self):
        """Create status bar."""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def _schedule_recovery_save(self):
        """Debounce autosave so frequent control edits do not write repeatedly."""
        if hasattr(self, "_recovery_timer"):
            self._recovery_timer.start()

    def _write_recovery_session(self):
        """Persist a crash-recovery snapshot outside the repository."""
        try:
            self._session.save_json(self._recovery_path, make_backup=False)
            if hasattr(self, "action_restore_recovery"):
                self.action_restore_recovery.setEnabled(True)
        except (OSError, TypeError, ValueError) as exc:
            self.status_bar.showMessage(f"Autosave unavailable: {exc}")

    def _on_restore_recovery(self):
        """Restore the last autosaved settings and source file when available."""
        if not self._recovery_path.exists():
            self.action_restore_recovery.setEnabled(False)
            return
        try:
            self._session.load_json(self._recovery_path)
            self._apply_session()
            filepath = self._session.get_session().get("data", {}).get("filepath")
            if filepath and Path(filepath).exists():
                self._load_data(Path(filepath), offer_fcs_conversion=False)
            self.status_bar.showMessage("Last autosaved session restored.")
        except (OSError, TypeError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "Recovery Failed",
                f"The recovery snapshot could not be restored:\n{exc}",
            )

    def _setup_docks(self):
        """Create dockable panels."""
        # Controls Panel (left)
        self._create_controls_dock()

        # Timeline View (center - in main layout)
        self.timeline = TimelineView()
        self.timeline.threshold_changed.connect(self._on_threshold_changed)
        self.timeline.time_gates_changed.connect(self._on_time_gates_changed)
        self.main_layout.addWidget(self.timeline, 1)

        # Right side: scatter plots
        self._create_scatter_docks()

        # Bottom: Export panel
        self._create_export_dock()

        # Better default visibility of controls and gating panels.
        self.resizeDocks(
            [self.controls_dock, self.gating_dock], [260, 520], Qt.Horizontal
        )

    def _create_controls_dock(self):
        """Create controls panel dock."""
        dock = QDockWidget("Controls", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.controls_dock = dock

        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Channel scale group (analysis-only, no hardware control)
        gains_group = QGroupBox("Channel Scale (Analysis Only)")
        gains_layout = QFormLayout()
        self.gains_layout = gains_layout
        self.gains_group = gains_group
        self.gain_spinboxes = {}
        gains_group.setLayout(gains_layout)
        layout.addWidget(gains_group)
        self._rebuild_gain_controls(self._n_channels)

        # Thresholds group
        thresh_group = QGroupBox("Thresholds")
        thresh_layout = QFormLayout()

        self.thresh_up_spin = QDoubleSpinBox()
        self.thresh_up_spin.setRange(-10000.0, 10000.0)
        self.thresh_up_spin.setValue(0.1)
        self.thresh_up_spin.setSingleStep(0.01)
        self.thresh_up_spin.setDecimals(4)
        self.thresh_up_spin.valueChanged.connect(self._on_threshold_spin_changed)
        thresh_layout.addRow("Threshold Up (V):", self.thresh_up_spin)

        self.thresh_low_spin = QDoubleSpinBox()
        self.thresh_low_spin.setRange(-10000.0, 10000.0)
        self.thresh_low_spin.setValue(0.09)
        self.thresh_low_spin.setSingleStep(0.01)
        self.thresh_low_spin.setDecimals(4)
        self.thresh_low_spin.valueChanged.connect(self._on_threshold_spin_changed)
        thresh_layout.addRow("Threshold Low (V):", self.thresh_low_spin)

        self.auto_threshold_btn = QPushButton("Auto From Primary PMT")
        self.auto_threshold_btn.clicked.connect(self._on_auto_thresholds)
        thresh_layout.addRow(self.auto_threshold_btn)

        thresh_group.setLayout(thresh_layout)
        layout.addWidget(thresh_group)

        # Detector configuration
        detector_group = QGroupBox("Detector Configuration")
        detector_layout = QFormLayout()
        self.detector_preset_combo = QComboBox()
        for preset in DetectorPreset:
            self.detector_preset_combo.addItem(preset.value.title(), preset.value)
        self.detector_preset_combo.setCurrentIndex(
            self.detector_preset_combo.findData(self._detector_preset)
        )
        self.detector_preset_combo.currentIndexChanged.connect(
            self._on_detector_settings_changed
        )
        detector_layout.addRow("Preset:", self.detector_preset_combo)

        self.rel_height_spin = QDoubleSpinBox()
        self.rel_height_spin.setRange(0.01, 0.99)
        self.rel_height_spin.setDecimals(3)
        self.rel_height_spin.setSingleStep(0.05)
        self.rel_height_spin.setValue(0.5)
        self.rel_height_spin.valueChanged.connect(self._on_detector_settings_changed)
        detector_layout.addRow("Width Rel. Height:", self.rel_height_spin)
        detector_group.setLayout(detector_layout)
        layout.addWidget(detector_group)

        # Min spacing
        spacing_group = QGroupBox("Peak Spacing")
        spacing_layout = QFormLayout()

        self.min_spacing_spin = QDoubleSpinBox()
        self.min_spacing_spin.setRange(0.001, 100.0)
        self.min_spacing_spin.setValue(0.1)
        self.min_spacing_spin.setSingleStep(0.01)
        self.min_spacing_spin.setDecimals(3)
        self.min_spacing_spin.valueChanged.connect(self._on_min_spacing_changed)
        spacing_layout.addRow("Min Spacing (ms):", self.min_spacing_spin)

        spacing_group.setLayout(spacing_layout)
        layout.addWidget(spacing_group)

        # Primary PMT selector
        selector_group = QGroupBox("Primary PMT")
        selector_layout = QHBoxLayout()
        self.pmt_selector = QSpinBox()
        self.pmt_selector.setRange(1, self._n_channels)
        self.pmt_selector.setValue(min(2, self._n_channels))
        self.pmt_selector.valueChanged.connect(self._on_primary_pmt_changed)
        selector_layout.addWidget(self.pmt_selector)
        selector_group.setLayout(selector_layout)
        layout.addWidget(selector_group)

        # Y-axis controls
        y_group = QGroupBox("Timeline Y-Axis")
        y_layout = QFormLayout()
        self.y_min_spin = QDoubleSpinBox()
        self.y_min_spin.setRange(-1_000_000, 1_000_000)
        self.y_min_spin.setDecimals(3)
        self.y_min_spin.setValue(-1.0)
        y_layout.addRow("Y Min:", self.y_min_spin)

        self.y_max_spin = QDoubleSpinBox()
        self.y_max_spin.setRange(-1_000_000, 1_000_000)
        self.y_max_spin.setDecimals(3)
        self.y_max_spin.setValue(1.0)
        y_layout.addRow("Y Max:", self.y_max_spin)

        self.btn_apply_y = QPushButton("Apply Y Range")
        self.btn_apply_y.clicked.connect(self._on_apply_y_range)
        y_layout.addRow(self.btn_apply_y)

        self.btn_auto_y = QPushButton("Auto Y Range")
        self.btn_auto_y.clicked.connect(self._on_auto_y_range)
        y_layout.addRow(self.btn_auto_y)
        y_group.setLayout(y_layout)
        layout.addWidget(y_group)

        # Time scaling
        time_scale_group = QGroupBox("Timeline Time-Scale")
        time_scale_layout = QFormLayout()
        self.time_scale_spin = QDoubleSpinBox()
        self.time_scale_spin.setRange(0.000001, 1_000_000.0)
        self.time_scale_spin.setDecimals(6)
        self.time_scale_spin.setSingleStep(0.1)
        self.time_scale_spin.setValue(1.0)
        self.time_scale_spin.valueChanged.connect(self._on_time_scale_changed)
        time_scale_layout.addRow("Time-Scale:", self.time_scale_spin)
        self.time_scale_hint = QLabel("Display time = raw time x scale")
        time_scale_layout.addRow(self.time_scale_hint)
        time_scale_group.setLayout(time_scale_layout)
        layout.addWidget(time_scale_group)

        # Channel display controls
        display_group = QGroupBox("Timeline Channel Display")
        display_layout = QFormLayout()
        self.display_layout = display_layout
        self.display_group = display_group
        self.channel_visible_checks = {}
        self.channel_order_spins = {}
        self.channel_opacity_spins = {}
        self.channel_color_buttons = {}
        display_group.setLayout(display_layout)
        layout.addWidget(display_group)
        self._rebuild_channel_display_controls(self._n_channels)

        # Time-gating controls
        time_gate_group = QGroupBox("Time Gating (Inclusive)")
        time_gate_layout = QVBoxLayout()
        self.time_gate_toggle = QPushButton("Time Gating: OFF")
        self.time_gate_toggle.setCheckable(True)
        self.time_gate_toggle.clicked.connect(self._on_time_gating_toggle)
        time_gate_layout.addWidget(self.time_gate_toggle)

        self.add_time_gate_btn = QPushButton("Add Time Gate")
        self.add_time_gate_btn.clicked.connect(self._on_add_time_gate)
        time_gate_layout.addWidget(self.add_time_gate_btn)

        self.clear_time_gate_btn = QPushButton("Clear Time Gates")
        self.clear_time_gate_btn.clicked.connect(self._on_clear_time_gates)
        time_gate_layout.addWidget(self.clear_time_gate_btn)

        self.time_gate_count_label = QLabel("Gates: 0")
        time_gate_layout.addWidget(self.time_gate_count_label)

        time_gate_group.setLayout(time_gate_layout)
        layout.addWidget(time_gate_group)

        # Secondary gating toggle
        self.secondary_toggle = QPushButton("Secondary Gating: OFF")
        self.secondary_toggle.setCheckable(True)
        self.secondary_toggle.clicked.connect(self._on_secondary_toggle)
        layout.addWidget(self.secondary_toggle)
        self._secondary_enabled = False

        # Run button
        self.run_button = QPushButton("Run Analysis (Ctrl+R)")
        self.run_button.clicked.connect(self._on_run_analysis)
        layout.addWidget(self.run_button)

        self.cancel_analysis_button = QPushButton("Cancel Analysis")
        self.cancel_analysis_button.clicked.connect(self._on_cancel_analysis)
        self.cancel_analysis_button.setEnabled(False)
        layout.addWidget(self.cancel_analysis_button)

        layout.addStretch()
        dock.setWidget(widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    @staticmethod
    def _clear_layout(layout):
        """Remove and schedule deletion of all widgets in a layout."""
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _ensure_channel_defaults(self, n_channels: int):
        """Add display/gain defaults for newly encountered channel indices."""
        for ch_idx in range(n_channels):
            if ch_idx not in self._channel_display:
                color = CHANNEL_COLORS[ch_idx % len(CHANNEL_COLORS)]
                self._channel_display[ch_idx] = {
                    "visible": True,
                    "order": ch_idx + 1,
                    "color": color,
                    "opacity": 1.0,
                }

    def _rebuild_gain_controls(self, n_channels: int):
        """Create one gain control per loaded channel."""
        self._clear_layout(self.gains_layout)
        self.gain_spinboxes = {}
        for ch_idx in range(n_channels):
            spin = QDoubleSpinBox()
            spin.setRange(0.10, 5.00)
            spin.setValue(1.00)
            spin.setSingleStep(0.05)
            spin.setDecimals(3)
            spin.valueChanged.connect(self._on_gain_changed)
            self.gain_spinboxes[ch_idx] = spin
            self.gains_layout.addRow(f"PMT-{ch_idx + 1}:", spin)

    def _rebuild_channel_display_controls(self, n_channels: int):
        """Create visibility/order/color controls for each loaded channel."""
        self._ensure_channel_defaults(n_channels)
        self._clear_layout(self.display_layout)
        self.channel_visible_checks = {}
        self.channel_order_spins = {}
        self.channel_opacity_spins = {}
        self.channel_color_buttons = {}
        for ch_idx in range(n_channels):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)

            config = self._channel_display[ch_idx]
            visible = QCheckBox("On")
            visible.setChecked(bool(config["visible"]))
            visible.stateChanged.connect(
                lambda _state, idx=ch_idx: self._on_channel_display_changed(idx)
            )
            row_layout.addWidget(visible)

            order = QSpinBox()
            order.setRange(1, max(1, n_channels))
            order.setValue(int(config["order"]))
            order.setFixedWidth(50)
            order.valueChanged.connect(
                lambda _value, idx=ch_idx: self._on_channel_display_changed(idx)
            )
            row_layout.addWidget(order)

            opacity = QDoubleSpinBox()
            opacity.setRange(0.05, 1.0)
            opacity.setDecimals(2)
            opacity.setSingleStep(0.05)
            opacity.setValue(float(config["opacity"]))
            opacity.setFixedWidth(70)
            opacity.valueChanged.connect(
                lambda _value, idx=ch_idx: self._on_channel_display_changed(idx)
            )
            row_layout.addWidget(opacity)

            color_btn = QPushButton("Color")
            color_btn.setFixedWidth(56)
            color_btn.clicked.connect(
                lambda _checked=False, idx=ch_idx: self._on_pick_channel_color(idx)
            )
            row_layout.addWidget(color_btn)
            row_layout.addStretch()

            self.display_layout.addRow(f"PMT-{ch_idx + 1}:", row_widget)
            self.channel_visible_checks[ch_idx] = visible
            self.channel_order_spins[ch_idx] = order
            self.channel_opacity_spins[ch_idx] = opacity
            self.channel_color_buttons[ch_idx] = color_btn
            self._refresh_channel_color_button(ch_idx)

    def _configure_channel_count(self, n_channels: int):
        """Resize channel-aware controls and inspector views for loaded data."""
        n_channels = max(1, int(n_channels))
        self._n_channels = n_channels
        self._ensure_channel_defaults(n_channels)
        self._rebuild_gain_controls(n_channels)
        self._rebuild_channel_display_controls(n_channels)
        self.pmt_selector.setRange(1, n_channels)
        self.pmt_selector.setValue(min(self.pmt_selector.value(), n_channels))
        self._rebuild_overview_labels(n_channels)
        self._rebuild_scatter_panels(n_channels)

    def _create_scatter_docks(self):
        """Create scatter plot docks on the right side."""
        # Right dock widget
        right_dock = QDockWidget("Analysis Inspector", self)
        right_dock.setAllowedAreas(Qt.RightDockWidgetArea)
        right_dock.setMinimumWidth(440)
        self.gating_dock = right_dock

        inspector_tabs = QTabWidget()
        self.analysis_inspector_tabs = inspector_tabs

        overview_tab = QWidget()
        overview_layout = QVBoxLayout(overview_tab)
        overview_intro = QLabel("Channel detection overview and quick quality summary.")
        overview_intro.setWordWrap(True)
        overview_layout.addWidget(overview_intro)

        self.overview_summary_label = QLabel("No analysis yet.")
        self.overview_summary_label.setWordWrap(True)
        overview_layout.addWidget(self.overview_summary_label)
        self.qc_summary_label = QLabel("Data QC: no file loaded.")
        self.qc_summary_label.setWordWrap(True)
        overview_layout.addWidget(self.qc_summary_label)
        self.overview_layout = overview_layout
        self.overview_labels = []
        self._rebuild_overview_labels(self._n_channels)
        overview_layout.addStretch()

        gating_tab = QWidget()
        gating_layout = QVBoxLayout(gating_tab)
        help_label = QLabel(
            "Draw gates: click-drag rectangle in each scatter plot. "
            "Time windows: use 'Add Time Gate' in Controls, then drag the timeline region handles. "
            "Zoom: wheel=x, Shift+wheel=y, Ctrl+Shift+wheel=both."
        )
        help_label.setStyleSheet("color: #ffffff;")
        help_label.setWordWrap(True)
        gating_layout.addWidget(help_label)

        # Primary gating scatter plots
        primary_group = QGroupBox("Primary Gating (Amplitude vs Width)")
        primary_layout = QVBoxLayout()
        self.primary_layout = primary_layout
        self.primary_group = primary_group

        self.scatter_panels = []
        self._rebuild_scatter_panels(self._n_channels)

        primary_group.setLayout(primary_layout)
        gating_layout.addWidget(primary_group)

        # Spacing histogram
        self.spacing_panel = SpacingHistogramPanel()
        self.spacing_panel.setMinimumHeight(240)
        self.spacing_panel.min_spacing_changed.connect(self._on_spacing_cursor_changed)
        gating_layout.addWidget(self.spacing_panel)

        # Secondary gating
        self.secondary_group = QGroupBox("Secondary Gating (Area vs Amplitude)")
        secondary_layout = QVBoxLayout()
        self.area_scatter = ScatterPlotPanel(
            title="Peak Area vs Amplitude",
            x_label="Area (V·ms)",
            y_label="Amplitude (V)",
            color="#9467bd",
        )
        self.area_scatter.setMinimumHeight(220)
        self.area_scatter.gate_changed.connect(self._on_secondary_gate_changed)
        secondary_layout.addWidget(self.area_scatter)
        self.secondary_group.setLayout(secondary_layout)
        self.secondary_group.setVisible(False)
        gating_layout.addWidget(self.secondary_group)
        gating_layout.addStretch()

        gating_scroll = QScrollArea()
        gating_scroll.setWidgetResizable(True)
        gating_scroll.setWidget(gating_tab)

        secondary_tab = QWidget()
        secondary_layout = QVBoxLayout(secondary_tab)
        secondary_layout.addWidget(
            QLabel("Derived metrics and secondary gating summaries will appear here.")
        )
        secondary_layout.addStretch()

        peak_table_tab = QWidget()
        peak_table_layout = QVBoxLayout(peak_table_tab)
        self.peak_table_summary_label = QLabel("No peaks available.")
        self.peak_table_summary_label.setWordWrap(True)
        peak_table_layout.addWidget(self.peak_table_summary_label)
        self.peak_table = QTableWidget(0, 10)
        self.peak_table.setHorizontalHeaderLabels(
            [
                "Channel",
                "Peak #",
                "Time (ms)",
                "Height (V)",
                "Width (ms)",
                "Area (V·ms)",
                "Prominence (V)",
                "Start",
                "End",
                "Selected",
            ]
        )
        self.peak_table.setSortingEnabled(True)
        self.peak_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.peak_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.peak_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.peak_table.horizontalHeader().setStretchLastSection(True)
        self.peak_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        self.peak_table.itemSelectionChanged.connect(
            self._on_peak_table_selection_changed
        )
        peak_table_layout.addWidget(self.peak_table, 1)
        self.peak_detail_label = QLabel("Select a peak to inspect it on the timeline.")
        self.peak_detail_label.setWordWrap(True)
        peak_table_layout.addWidget(self.peak_detail_label)
        peak_table_layout.addStretch()

        performance_tab = QWidget()
        performance_layout = QVBoxLayout(performance_tab)
        self.performance_summary_label = QLabel("No timing data yet.")
        performance_layout.addWidget(self.performance_summary_label)
        performance_layout.addStretch()

        inspector_tabs.addTab(overview_tab, "Overview")
        inspector_tabs.addTab(gating_scroll, "Gating")
        inspector_tabs.addTab(secondary_tab, "Secondary/Derived")
        inspector_tabs.addTab(peak_table_tab, "Peak Table")
        inspector_tabs.addTab(performance_tab, "Performance")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inspector_tabs)
        right_dock.setWidget(scroll)
        self.addDockWidget(Qt.RightDockWidgetArea, right_dock)

    def _channel_label(self, ch_idx: int) -> str:
        """Return a stable display name for any channel count."""
        return (
            CHANNEL_NAMES[ch_idx] if ch_idx < len(CHANNEL_NAMES) else f"CH-{ch_idx + 1}"
        )

    def _rebuild_overview_labels(self, n_channels: int):
        """Resize channel summary labels to match the loaded trace."""
        if not hasattr(self, "overview_layout"):
            return
        for label in getattr(self, "overview_labels", []):
            self.overview_layout.removeWidget(label)
            label.deleteLater()
        self.overview_labels = []
        for ch_idx in range(n_channels):
            label = QLabel(f"{self._channel_label(ch_idx)}: Detected 0, Selected 0")
            self.overview_labels.append(label)
            self.overview_layout.insertWidget(self.overview_layout.count() - 1, label)

    def _new_scatter_panel(self, ch_idx: int) -> ScatterPlotPanel:
        """Create one primary scatter panel for a channel."""
        panel = ScatterPlotPanel(
            title=self._channel_label(ch_idx),
            x_label="Width (ms)",
            y_label="Amplitude (V)",
            color=CHANNEL_COLORS[ch_idx % len(CHANNEL_COLORS)],
        )
        panel.setMinimumHeight(220)
        panel.gate_changed.connect(self._on_primary_gate_changed)
        panel.update_plot(np.array([]), np.array([]))
        return panel

    def _rebuild_scatter_panels(self, n_channels: int):
        """Resize primary scatter panels to match the loaded channel count."""
        if not hasattr(self, "primary_layout"):
            return
        while len(self.scatter_panels) > n_channels:
            panel = self.scatter_panels.pop()
            self.primary_layout.removeWidget(panel)
            panel.deleteLater()
        while len(self.scatter_panels) < n_channels:
            ch_idx = len(self.scatter_panels)
            panel = self._new_scatter_panel(ch_idx)
            self.scatter_panels.append(panel)
            self.primary_layout.addWidget(panel)

    def _create_export_dock(self):
        """Create export panel dock at bottom."""
        dock = QDockWidget("Export", self)
        dock.setAllowedAreas(Qt.BottomDockWidgetArea)

        widget = QWidget()
        layout = QHBoxLayout(widget)

        self.btn_save_session = QPushButton("Save Session (Ctrl+S)")
        self.btn_save_session.clicked.connect(self._on_save_session)
        layout.addWidget(self.btn_save_session)

        self.btn_load_session = QPushButton("Load Session (Ctrl+O)")
        self.btn_load_session.clicked.connect(self._on_load_session)
        layout.addWidget(self.btn_load_session)

        self.btn_export_csv = QPushButton("Export Peaks (CSV)")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        layout.addWidget(self.btn_export_csv)

        self.btn_export_excel = QPushButton("Export Peaks (Excel)")
        self.btn_export_excel.clicked.connect(self._on_export_excel)
        layout.addWidget(self.btn_export_excel)

        self.btn_export_fcs = QPushButton("Export Raw Data (FCS)")
        self.btn_export_fcs.clicked.connect(self._on_export_fcs)
        layout.addWidget(self.btn_export_fcs)

        self.btn_export_figures = QPushButton("Export Figures")
        self.btn_export_figures.clicked.connect(self._on_export_figures)
        layout.addWidget(self.btn_export_figures)

        self.btn_copy_stats = QPushButton("Copy Stats")
        self.btn_copy_stats.clicked.connect(self._on_copy_stats)
        layout.addWidget(self.btn_copy_stats)

        dock.setWidget(widget)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)

    # ─── Event Handlers ────────────────────────────────────────────────

    def _on_open_file(self):
        """Handle File > Open."""
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        file_dialog.setNameFilter(
            "Data Files (*.csv *.tsv *.xls *.xlsx *.fcs *.bin *.dat *.h5 *.hdf5 *.tdms);;All Files (*)"
        )

        if file_dialog.exec():
            filepath = Path(file_dialog.selectedFiles()[0])
            self._load_data(filepath)

    def _load_data(self, filepath: Path, offer_fcs_conversion: bool = True):
        """Load data file and update UI."""
        self.status_bar.showMessage(f"Loading {filepath.name}...")
        try:
            self._raw_data, self._fs = load_trace(filepath, self._fs, return_fs=True)
            self._data_filepath = str(filepath)
            self._configure_channel_count(self._raw_data.shape[0])
            self._apply_channel_scales()
            self._data_qc = summarize_trace(self._data, self._fs)
            self._update_qc_label()
            self._peak_results = []
            self._masks = []
            self._set_time_gating_enabled(False)
            self.timeline.clear_time_gates()
            self._clear_analysis_panels()
            self._refresh_timeline()
            self._on_auto_thresholds()
            self._on_auto_y_range()

            self.status_bar.showMessage(
                f"Loaded: {filepath.name} ({self._data.shape[1]} samples, "
                f"{self._data.shape[0]} channels, fs={self._fs:.0f} Hz). "
                "Press Run Analysis."
            )
            if offer_fcs_conversion:
                self._maybe_offer_fcs_conversion(filepath)
            self._schedule_recovery_save()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load file:\n{str(e)}")
            self.status_bar.showMessage(f"Error loading file: {str(e)}")

    def _apply_channel_scales(self):
        """Apply per-channel analysis scale factors from UI."""
        if self._raw_data is None:
            return
        scaled = self._raw_data.copy()
        gains = {}
        for ch_idx in range(min(scaled.shape[0], len(self.gain_spinboxes))):
            gain = float(self.gain_spinboxes[ch_idx].value())
            scaled[ch_idx] = scaled[ch_idx] * np.float32(gain)
            gains[ch_idx] = gain
        self._data = scaled
        self._session.set_data_info(self._data_filepath or "", self._fs, gains=gains)

    def _refresh_timeline(self):
        """Redraw timeline from current in-memory data."""
        if self._data is None:
            return
        self.timeline.set_time_scale(self._time_scale)
        self.timeline.set_channel_display(self._channel_display)
        self.timeline.plot_trace(self._data, self._fs)
        t_up = float(self.thresh_up_spin.value())
        t_low = float(self.thresh_low_spin.value())
        self.timeline.set_thresholds(t_up, t_low)

    def _clear_analysis_panels(self):
        """Clear gating/summary plots when analysis is invalidated."""
        self._analysis_summary = {}
        self._analysis_timings = {}
        for panel in self.scatter_panels:
            panel.update_plot(np.array([]), np.array([]))
        self.area_scatter.update_plot(np.array([]), np.array([]))
        self.spacing_panel.update_histogram(
            np.array([]), float(self.min_spacing_spin.value())
        )
        self._update_overview_labels(summary=None, timings=None)
        self._refresh_peak_table()

    def _update_qc_label(self):
        """Render load-time quality diagnostics in the Overview tab."""
        if not self._data_qc:
            self.qc_summary_label.setText("Data QC: no file loaded.")
            return
        qc = self._data_qc
        finite_pct = float(qc.get("finite_fraction", 0.0)) * 100.0
        duration_ms = float(qc.get("duration_s", 0.0)) * 1000.0
        warnings = list(qc.get("warnings", []))
        text = (
            f"Data QC: {int(qc['n_channels'])} channels × "
            f"{int(qc['n_samples']):,} samples; duration {duration_ms:.3f} ms; "
            f"finite values {finite_pct:.2f}%"
        )
        if warnings:
            text += "\nWarnings: " + "; ".join(str(warning) for warning in warnings)
            self.qc_summary_label.setStyleSheet("color: #ffcc66;")
        else:
            text += "\nWarnings: none"
            self.qc_summary_label.setStyleSheet("")
        self.qc_summary_label.setText(text)

    def _on_run_analysis(self):
        """Run peak detection analysis."""
        if self._data is None:
            QMessageBox.warning(self, "No Data", "Please open a data file first.")
            return
        if self._analysis_thread and self._analysis_thread.isRunning():
            return
        if self._data_qc.get("nonfinite_count", 0):
            QMessageBox.warning(
                self,
                "Data Quality Warning",
                "Analysis needs finite numeric samples. Repair the non-finite "
                "values in the source file and load it again.",
            )
            return

        self.status_bar.showMessage("Running analysis...")
        self._set_analysis_controls(running=True)

        thresh_up = float(self.thresh_up_spin.value())
        thresh_low = float(self.thresh_low_spin.value())
        min_spacing = float(self.min_spacing_spin.value())
        self._session.set_min_spacing(min_spacing)
        self._detector_rel_height = float(self.rel_height_spin.value())
        self._session.set_detector(
            self._detector_preset,
            {"rel_height": self._detector_rel_height},
        )
        self._schedule_recovery_save()

        # Run in background thread
        self._analysis_thread = AnalysisWorker(
            self._data,
            self._fs,
            thresh_up,
            thresh_low,
            min_spacing,
            detector_preset=self._detector_preset,
            rel_height=self._detector_rel_height,
        )
        self._analysis_thread.progress.connect(self._on_analysis_progress)
        self._analysis_thread.stage.connect(self._on_analysis_stage)
        self._analysis_thread.finished.connect(self._on_analysis_finished)
        self._analysis_thread.error.connect(self._on_analysis_error)
        self._analysis_thread.cancelled.connect(self._on_analysis_cancelled)
        self._analysis_thread.start()

    def _set_analysis_controls(self, running: bool):
        """Keep run/cancel actions synchronized with worker state."""
        self.run_button.setEnabled(not running)
        self.action_run_analysis.setEnabled(not running)
        self.cancel_analysis_button.setEnabled(running)

    def _on_cancel_analysis(self):
        """Request cooperative cancellation of the active analysis."""
        if self._analysis_thread and self._analysis_thread.isRunning():
            self._analysis_thread.request_cancel()
            self.cancel_analysis_button.setEnabled(False)
            self.status_bar.showMessage(
                "Cancelling analysis after the active channel..."
            )

    def _on_analysis_progress(self, pct: int):
        """Update progress during analysis."""
        self.status_bar.showMessage(f"Analyzing... {pct}%")

    def _on_analysis_stage(self, text: str):
        """Update status with the current analysis stage."""
        self.status_bar.showMessage(text)

    def _on_analysis_finished(self, peak_results):
        """Handle analysis completion."""
        summary = {}
        timings = {}
        channel_results = peak_results
        if isinstance(peak_results, dict):
            channel_results = peak_results.get("channels", [])
            summary = peak_results.get("summary", {})
            timings = peak_results.get("timings", {})
        self._analysis_summary = summary if isinstance(summary, dict) else {}
        self._analysis_timings = timings if isinstance(timings, dict) else {}
        self._peak_results = [
            self._normalize_channel_result(ch_result) for ch_result in channel_results
        ]
        self._set_analysis_controls(running=False)

        # Mark peaks on timeline
        self.timeline.mark_peaks(self._peak_results)

        # Apply gates
        self._update_gating()

        total_peaks = sum(len(r["peak_idx"]) for r in self._peak_results)
        self.status_bar.showMessage(
            f"Analysis complete: {total_peaks} peaks detected. "
            "Adjust gates by dragging rectangles in the right-side scatter plots."
        )

    def _normalize_channel_result(self, ch_result: dict) -> dict[str, np.ndarray]:
        """Normalize channel result payloads across legacy and v2 schemas."""
        peak_idx = np.asarray(ch_result.get("peak_idx", np.array([], dtype=np.int32)))
        width_ms = np.asarray(ch_result.get("width_ms", np.array([], dtype=np.float32)))
        height_v = np.asarray(
            ch_result.get("height_V", ch_result.get("amplitude", np.array([])))
        )
        area_vms = np.asarray(
            ch_result.get("area_Vms", ch_result.get("area", np.array([])))
        )
        prominence_v = np.asarray(
            ch_result.get("prominence_V", np.array([], dtype=np.float32))
        )
        start_idx = np.asarray(
            ch_result.get("start_idx", np.array([], dtype=np.int32)), dtype=np.int32
        )
        end_idx = np.asarray(
            ch_result.get("end_idx", np.array([], dtype=np.int32)), dtype=np.int32
        )
        left_base_idx = np.asarray(
            ch_result.get("left_base_idx", np.array([], dtype=np.int32)), dtype=np.int32
        )
        right_base_idx = np.asarray(
            ch_result.get("right_base_idx", np.array([], dtype=np.int32)),
            dtype=np.int32,
        )
        return {
            "peak_idx": peak_idx.astype(np.int32, copy=False),
            "width_ms": width_ms.astype(np.float32, copy=False),
            "height_V": height_v.astype(np.float32, copy=False),
            "area_Vms": area_vms.astype(np.float32, copy=False),
            "prominence_V": prominence_v.astype(np.float32, copy=False),
            "start_idx": start_idx,
            "end_idx": end_idx,
            "left_base_idx": left_base_idx,
            "right_base_idx": right_base_idx,
            "amplitude": height_v.astype(np.float32, copy=False),
            "area": area_vms.astype(np.float32, copy=False),
        }

    @staticmethod
    def _table_value(array: np.ndarray, index: int, default: float = 0.0) -> float:
        """Read an aligned peak feature without making the table fragile."""
        if index < 0 or index >= len(array):
            return float(default)
        return float(array[index])

    def _refresh_peak_table(self):
        """Populate the sortable peak table and preserve linked row metadata."""
        if not hasattr(self, "peak_table"):
            return
        table = self.peak_table
        table.setSortingEnabled(False)
        table.blockSignals(True)
        table.clearContents()

        total_peaks = sum(
            len(result.get("peak_idx", [])) for result in self._peak_results
        )
        total_selected = sum(
            int(np.sum(mask)) for mask in self._masks if mask is not None
        )
        table.setRowCount(total_peaks)
        if not self._peak_results:
            self.peak_table_summary_label.setText("No peaks available.")
            self.peak_detail_label.setText(
                "Select a peak to inspect it on the timeline."
            )
            table.blockSignals(False)
            table.setSortingEnabled(True)
            self.timeline.clear_peak_focus()
            for panel in self.scatter_panels:
                panel.highlight_point(None)
            self.area_scatter.highlight_point(None)
            return

        row = 0
        for channel_index, result in enumerate(self._peak_results):
            peak_indices = np.asarray(result.get("peak_idx", []), dtype=np.int64)
            heights = np.asarray(result.get("height_V", []), dtype=np.float64)
            widths = np.asarray(result.get("width_ms", []), dtype=np.float64)
            areas = np.asarray(result.get("area_Vms", []), dtype=np.float64)
            prominences = np.asarray(result.get("prominence_V", []), dtype=np.float64)
            starts = np.asarray(result.get("start_idx", []), dtype=np.int64)
            ends = np.asarray(result.get("end_idx", []), dtype=np.int64)
            mask = (
                self._masks[channel_index]
                if channel_index < len(self._masks)
                else np.zeros(peak_indices.size, dtype=bool)
            )
            for peak_position, sample_index in enumerate(peak_indices):
                selected = bool(peak_position < len(mask) and mask[peak_position])
                time_ms = float(sample_index) / float(self._fs) * 1000.0
                values = [
                    (
                        (
                            CHANNEL_NAMES[channel_index]
                            if channel_index < len(CHANNEL_NAMES)
                            else f"CH-{channel_index + 1}"
                        ),
                        channel_index,
                    ),
                    (str(peak_position + 1), peak_position + 1),
                    (f"{time_ms:.6g}", time_ms),
                    (
                        f"{self._table_value(heights, peak_position):.6g}",
                        self._table_value(heights, peak_position),
                    ),
                    (
                        f"{self._table_value(widths, peak_position):.6g}",
                        self._table_value(widths, peak_position),
                    ),
                    (
                        f"{self._table_value(areas, peak_position):.6g}",
                        self._table_value(areas, peak_position),
                    ),
                    (
                        f"{self._table_value(prominences, peak_position):.6g}",
                        self._table_value(prominences, peak_position),
                    ),
                    (
                        str(self._table_value(starts, peak_position)),
                        self._table_value(starts, peak_position),
                    ),
                    (
                        str(self._table_value(ends, peak_position)),
                        self._table_value(ends, peak_position),
                    ),
                    ("Yes" if selected else "No", int(selected)),
                ]
                for column, (text, sort_value) in enumerate(values):
                    item = _SortableTableItem(text, sort_value)
                    if column == 0:
                        item.setData(Qt.UserRole, (channel_index, peak_position))
                    table.setItem(row, column, item)
                row += 1

        table.blockSignals(False)
        table.setSortingEnabled(True)
        self.peak_table_summary_label.setText(
            f"{total_peaks:,} detected peaks | {total_selected:,} currently selected. "
            "Click a row to focus the timeline and scatter plot."
        )

    def _on_peak_table_selection_changed(self):
        """Link a selected table row to the timeline and scatter views."""
        selected_items = self.peak_table.selectedItems()
        if not selected_items:
            self.timeline.clear_peak_focus()
            for panel in self.scatter_panels:
                panel.highlight_point(None)
            self.area_scatter.highlight_point(None)
            self.peak_detail_label.setText(
                "Select a peak to inspect it on the timeline."
            )
            return

        metadata = selected_items[0].data(Qt.UserRole)
        if not isinstance(metadata, (tuple, list)) or len(metadata) != 2:
            return
        channel_index, peak_position = (int(metadata[0]), int(metadata[1]))
        if channel_index >= len(self._peak_results):
            return
        result = self._peak_results[channel_index]
        peak_indices = np.asarray(result.get("peak_idx", []), dtype=np.int64)
        if peak_position < 0 or peak_position >= peak_indices.size:
            return

        self.timeline.focus_peak(channel_index, peak_position)
        for panel in self.scatter_panels:
            panel.highlight_point(None)
        if channel_index < len(self.scatter_panels):
            self.scatter_panels[channel_index].highlight_point(peak_position)
        area_offset = sum(
            len(self._peak_results[index].get("peak_idx", []))
            for index in range(channel_index)
        )
        self.area_scatter.highlight_point(area_offset + peak_position)

        time_ms = float(peak_indices[peak_position]) / float(self._fs) * 1000.0
        height = self._table_value(
            np.asarray(result.get("height_V", [])), peak_position
        )
        width = self._table_value(np.asarray(result.get("width_ms", [])), peak_position)
        area = self._table_value(np.asarray(result.get("area_Vms", [])), peak_position)
        self.peak_detail_label.setText(
            f"Focused {CHANNEL_NAMES[channel_index] if channel_index < len(CHANNEL_NAMES) else f'CH-{channel_index + 1}'} "
            f"peak {peak_position + 1}: {time_ms:.6g} ms, "
            f"height {height:.6g} V, width {width:.6g} ms, area {area:.6g} V·ms."
        )

    def _update_overview_labels(self, summary: Optional[dict], timings: Optional[dict]):
        """Update overview/performance summaries after analysis."""
        total_detected = 0
        for ch_idx, label in enumerate(self.overview_labels):
            detected = 0
            selected = 0
            median_height_text = "n/a"
            if ch_idx < len(self._peak_results):
                ch_result = self._peak_results[ch_idx]
                detected = int(len(ch_result["peak_idx"]))
                total_detected += detected
                if ch_idx < len(self._masks):
                    selected = int(np.sum(self._masks[ch_idx]))
                heights = np.asarray(
                    ch_result.get("height_V", ch_result.get("amplitude", np.array([])))
                )
                if heights.size > 0:
                    median_height_text = f"{float(np.median(heights)):.3f} V"
            label.setText(
                f"{self._channel_label(ch_idx)}: Detected {detected}, Selected {selected}, "
                f"Median Height {median_height_text}"
            )

        rejected_total = 0
        if isinstance(summary, dict):
            rejected_total = int(summary.get("rejections", {}).get("total", 0))
        self.overview_summary_label.setText(
            f"Total Detected {total_detected} | Rejected {rejected_total}"
        )

        total_s = 0.0
        if isinstance(timings, dict):
            total_s = float(timings.get("total_s", 0.0))
        self.performance_summary_label.setText(f"Total analysis time: {total_s:.3f}s")

    def _on_analysis_error(self, msg: str):
        """Handle analysis error."""
        self._set_analysis_controls(running=False)
        QMessageBox.critical(self, "Analysis Error", f"Failed to analyze data:\n{msg}")
        self.status_bar.showMessage(f"Analysis error: {msg}")

    def _on_analysis_cancelled(self):
        """Restore controls after a cooperative cancellation."""
        self._set_analysis_controls(running=False)
        self.status_bar.showMessage(
            "Analysis cancelled. Existing results were kept unchanged."
        )

    def _on_threshold_changed(self, thresh_up: float, thresh_low: float):
        """Handle threshold cursor drag on timeline."""
        self.thresh_up_spin.setValue(thresh_up)
        self.thresh_low_spin.setValue(thresh_low)
        self._session.set_thresholds(thresh_up, thresh_low)
        self._schedule_recovery_save()

    def _on_threshold_spin_changed(self):
        """Handle threshold spinbox change."""
        t_up = float(self.thresh_up_spin.value())
        t_low = float(self.thresh_low_spin.value())
        self.timeline.set_thresholds(t_up, t_low)
        self._session.set_thresholds(t_up, t_low)
        self._schedule_recovery_save()

    def _on_auto_thresholds(self):
        """Auto-derive thresholds from selected primary PMT statistics."""
        if self._data is None:
            return
        ch_idx = int(self.pmt_selector.value()) - 1
        ch_idx = max(0, min(ch_idx, self._data.shape[0] - 1))
        signal = self._data[ch_idx].astype(np.float64)
        signal = signal[np.isfinite(signal)]
        if signal.size == 0:
            self.status_bar.showMessage(
                f"PMT-{ch_idx+1} has no finite values for auto-thresholds."
            )
            return
        t_up = float(np.percentile(signal, 95.0))
        t_low = float(np.percentile(signal, 85.0))
        if t_low >= t_up:
            t_low = t_up - max(0.001, abs(t_up) * 0.01)
        self.thresh_up_spin.setValue(t_up)
        self.thresh_low_spin.setValue(t_low)
        self.status_bar.showMessage(
            f"Auto thresholds from PMT-{ch_idx+1}: up={t_up:.4f}, low={t_low:.4f}"
        )

    def _on_detector_settings_changed(self, _value=None):
        """Persist detector choices immediately so runs are reproducible."""
        if not hasattr(self, "detector_preset_combo"):
            return
        preset = self.detector_preset_combo.currentData()
        self._detector_preset = str(preset or DetectorPreset.BALANCED.value)
        self._detector_rel_height = float(self.rel_height_spin.value())
        self._session.set_detector(
            self._detector_preset,
            {"rel_height": self._detector_rel_height},
        )
        self._schedule_recovery_save()
        if self._data is not None:
            self.status_bar.showMessage(
                "Detector settings changed. Run analysis again."
            )

    def _on_gain_changed(self, _value: float):
        """Reapply analysis scaling when per-channel scale changes."""
        if self._raw_data is None:
            return
        self._apply_channel_scales()
        self._refresh_timeline()
        self._peak_results = []
        self._masks = []
        self._clear_analysis_panels()
        self.status_bar.showMessage("Channel scales updated. Run analysis again.")
        self._schedule_recovery_save()

    def _on_apply_y_range(self):
        """Apply manual Y-axis range."""
        y_min = float(self.y_min_spin.value())
        y_max = float(self.y_max_spin.value())
        if y_min >= y_max:
            QMessageBox.warning(
                self, "Invalid Y Range", "Y min must be lower than Y max."
            )
            return
        self.timeline.set_y_range(y_min, y_max)

    def _on_auto_y_range(self):
        """Auto-range Y-axis and sync controls."""
        self.timeline.auto_y_range()
        y_min, y_max = self.timeline.get_y_range()
        self.y_min_spin.setValue(float(y_min))
        self.y_max_spin.setValue(float(y_max))

    def _refresh_channel_color_button(self, ch_idx: int):
        """Update color preview for channel color button."""
        color = self._channel_display[ch_idx]["color"]
        self.channel_color_buttons[ch_idx].setStyleSheet(
            f"background-color: {color}; color: #ffffff;"
        )

    def _sync_channel_display_from_controls(self):
        """Read channel display settings from UI controls."""
        for ch_idx in self.channel_visible_checks:
            self._channel_display[ch_idx] = {
                "visible": bool(self.channel_visible_checks[ch_idx].isChecked()),
                "order": int(self.channel_order_spins[ch_idx].value()),
                "color": str(self._channel_display[ch_idx]["color"]),
                "opacity": float(self.channel_opacity_spins[ch_idx].value()),
            }

    def _on_channel_display_changed(self, _ch_idx: int):
        """Handle timeline channel visibility/order/opacity edits."""
        self._sync_channel_display_from_controls()
        self._session.set_channel_display(self._channel_display)
        if self._data is not None:
            self._refresh_timeline()
            if self._peak_results:
                self.timeline.mark_peaks(self._peak_results)
        self._schedule_recovery_save()

    def _on_pick_channel_color(self, ch_idx: int):
        """Pick a custom color for a timeline channel."""
        current = self._channel_display[ch_idx]["color"]
        picked = QColorDialog.getColor(
            initial=QColor(current),
            parent=self,
            title=f"Pick color for PMT-{ch_idx+1}",
        )
        if not picked.isValid():
            return
        self._channel_display[ch_idx]["color"] = str(picked.name())
        self._refresh_channel_color_button(ch_idx)
        self._on_channel_display_changed(ch_idx)

    def _on_time_scale_changed(self, value: float):
        """Handle timeline time-scale changes."""
        self._time_scale = max(float(value), 1e-12)
        self._session.set_time_scale(self._time_scale)
        self.timeline.set_time_scale(self._time_scale)
        if self._peak_results:
            self._update_gating()
        self._schedule_recovery_save()

    def _set_time_gating_enabled(self, enabled: bool):
        """Set time-gating mode and sync UI/session state."""
        self._time_gating_enabled = bool(enabled)
        self.time_gate_toggle.blockSignals(True)
        self.time_gate_toggle.setChecked(self._time_gating_enabled)
        self.time_gate_toggle.blockSignals(False)
        self.time_gate_toggle.setText(
            f"Time Gating: {'ON' if self._time_gating_enabled else 'OFF'}"
        )
        self._session.set_time_gates(self._time_gating_enabled, self._time_gates)
        self._schedule_recovery_save()

    def _on_time_gating_toggle(self, checked: bool):
        """Enable or disable time-gate filtering."""
        self._set_time_gating_enabled(bool(checked))
        if self._peak_results:
            self._update_gating()

    def _on_add_time_gate(self):
        """Add a draggable inclusive time-gate region on the timeline."""
        if self._data is None:
            QMessageBox.warning(self, "No Data", "Load data before adding time gates.")
            return
        self.timeline.add_time_gate()
        if not self._time_gating_enabled:
            self._set_time_gating_enabled(True)

    def _on_clear_time_gates(self):
        """Remove all time-gate regions."""
        self.timeline.clear_time_gates()

    def _on_time_gates_changed(self, ranges_obj):
        """Handle time-gate region updates from timeline."""
        ranges = [
            (float(min(start, end)), float(max(start, end)))
            for start, end in (ranges_obj or [])
        ]
        self._time_gates = ranges
        self.time_gate_count_label.setText(f"Gates: {len(self._time_gates)}")
        self._session.set_time_gates(self._time_gating_enabled, self._time_gates)
        self._schedule_recovery_save()
        if self._peak_results:
            self._update_gating()

    def _on_secondary_toggle(self, checked: bool):
        """Toggle secondary gating visibility."""
        self._secondary_enabled = checked
        self.secondary_toggle.setText(f"Secondary Gating: {'ON' if checked else 'OFF'}")
        self.secondary_group.setVisible(checked)
        self._update_gating()
        self._schedule_recovery_save()

    def _on_min_spacing_changed(self, value: float):
        """Handle spacing spinbox changes."""
        self._session.set_min_spacing(float(value))
        self._schedule_recovery_save()
        if self._peak_results:
            self._update_spacing_histogram()

    def _on_spacing_cursor_changed(self, spacing_ms: float):
        """Handle draggable spacing cursor from histogram."""
        self.min_spacing_spin.setValue(float(spacing_ms))

    def _on_primary_pmt_changed(self, _value: int):
        """Update dependent views when primary PMT selection changes."""
        self._update_spacing_histogram()

    def _on_primary_gate_changed(
        self, x_min: float, x_max: float, y_min: float, y_max: float
    ):
        """Handle rectangle gate edits from primary scatter panels."""
        _, _, width_min, width_max, _area_min, _area_max = validate_gates(
            amp_min=y_min,
            amp_max=y_max,
            width_min=x_min,
            width_max=x_max,
            area_min=self._secondary_gates["area_min"],
            area_max=self._secondary_gates["area_max"],
        )
        self._primary_gates["amp_min"] = float(min(y_min, y_max))
        self._primary_gates["amp_max"] = float(max(y_min, y_max))
        self._primary_gates["width_min"] = float(width_min)
        self._primary_gates["width_max"] = float(width_max)
        self._update_gating()

    def _on_secondary_gate_changed(
        self, x_min: float, x_max: float, _y_min: float, _y_max: float
    ):
        """Handle area gate edits from secondary scatter panel."""
        area_min = float(min(x_min, x_max))
        area_max = float(max(x_min, x_max))
        self._secondary_gates["area_min"] = area_min
        self._secondary_gates["area_max"] = area_max
        if self._secondary_enabled:
            self._update_gating()

    def _update_gating(self):
        """Apply current gate settings and update scatter plots."""
        if not self._peak_results:
            return

        amp_min = float(self._primary_gates["amp_min"])
        amp_max = float(self._primary_gates["amp_max"])
        width_min = float(self._primary_gates["width_min"])
        width_max = float(self._primary_gates["width_max"])
        area_min = float(self._secondary_gates["area_min"])
        area_max = float(self._secondary_gates["area_max"])

        self._masks = []
        for ch_idx, ch_result in enumerate(self._peak_results):
            mask = apply_gating(
                amplitude=ch_result["amplitude"],
                width_ms=ch_result["width_ms"],
                area=ch_result["area"],
                amp_min=amp_min,
                amp_max=amp_max,
                width_min=width_min,
                width_max=width_max,
                area_min=area_min,
                area_max=area_max,
                secondary_enabled=self._secondary_enabled,
            )

            if self._time_gating_enabled and self._time_gates:
                peak_times_s = ch_result["peak_idx"].astype(np.float64) / float(
                    self._fs
                )
                peak_times_s = peak_times_s * float(self._time_scale)
                time_mask = np.zeros(mask.shape[0], dtype=bool)
                for start_s, end_s in self._time_gates:
                    time_mask |= (peak_times_s >= start_s) & (peak_times_s <= end_s)
                mask = mask & time_mask
            self._masks.append(mask)

            # Update scatter panels
            if ch_idx < len(self.scatter_panels):
                self.scatter_panels[ch_idx].update_plot(
                    x=ch_result["width_ms"],
                    y=ch_result["amplitude"],
                    mask=mask,
                    x_gate=(width_min, width_max),
                    y_gate=(amp_min, amp_max),
                )

        # Update area scatter if secondary enabled
        if self._secondary_enabled:
            # Combine all channels for area plot
            all_area = []
            all_amp = []
            all_mask = []
            for ch_idx, ch_result in enumerate(self._peak_results):
                if ch_idx < len(self._masks):
                    all_area.append(ch_result["area"])
                    all_amp.append(ch_result["amplitude"])
                    all_mask.append(self._masks[ch_idx])

            if all_area:
                combined_area = np.concatenate(all_area)
                combined_amp = np.concatenate(all_amp)
                combined_mask = np.concatenate(all_mask)
                self.area_scatter.update_plot(
                    x=combined_area,
                    y=combined_amp,
                    mask=combined_mask,
                    x_gate=(area_min, area_max),
                    y_gate=(amp_min, amp_max),
                )

        # Update spacing histogram
        self._update_spacing_histogram()
        self._update_overview_labels(
            summary=self._analysis_summary, timings=self._analysis_timings
        )
        self._refresh_peak_table()

        self._session.set_primary_gates(amp_min, amp_max, width_min, width_max)
        self._session.set_secondary_gates(self._secondary_enabled, area_min, area_max)
        self._schedule_recovery_save()

    def _update_spacing_histogram(self):
        """Update peak spacing histogram."""
        if not self._peak_results:
            self.spacing_panel.update_histogram(
                np.array([]), float(self.min_spacing_spin.value())
            )
            return

        # Compute spacing from selected primary PMT channel.
        ch_idx = int(self.pmt_selector.value()) - 1
        ch_idx = max(0, min(ch_idx, len(self._peak_results) - 1))
        ch_result = self._peak_results[ch_idx]
        if len(ch_result["peak_idx"]) > 1:
            spacing = np.diff(ch_result["peak_idx"]) / self._fs * 1000.0
            self.spacing_panel.update_histogram(
                spacing, float(self.min_spacing_spin.value())
            )
        else:
            self.spacing_panel.update_histogram(
                np.array([]), float(self.min_spacing_spin.value())
            )

    def _on_save_session(self):
        """Save current session."""
        file_dialog = QFileDialog(self)
        file_dialog.setAcceptMode(QFileDialog.AcceptSave)
        file_dialog.setNameFilter("Session Files (*.json *.yaml *.yml)")
        file_dialog.setDefaultSuffix("json")

        if file_dialog.exec():
            filepath = Path(file_dialog.selectedFiles()[0])
            try:
                self._session.save(filepath)
            except (OSError, TypeError, ValueError) as exc:
                QMessageBox.critical(
                    self, "Session Save Failed", f"Could not save session:\n{exc}"
                )
            else:
                self.status_bar.showMessage(f"Session saved: {filepath.name}")

    def _on_load_session(self):
        """Load a session file."""
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        file_dialog.setNameFilter("Session Files (*.json *.yaml *.yml)")

        if file_dialog.exec():
            filepath = Path(file_dialog.selectedFiles()[0])
            try:
                self._session.load(filepath)
                self._apply_session()
                self.status_bar.showMessage(f"Session loaded: {filepath.name}")
            except Exception as e:
                QMessageBox.critical(
                    self, "Error", f"Failed to load session:\n{str(e)}"
                )

    def _apply_session(self):
        """Apply loaded session settings to UI."""
        sess = self._session.get_session()

        # Thresholds
        self.thresh_up_spin.setValue(sess["thresholds"]["thresh_up"])
        self.thresh_low_spin.setValue(sess["thresholds"]["thresh_low"])

        # Min spacing
        self.min_spacing_spin.setValue(sess["min_spacing_ms"])
        detector_cfg = sess.get("detector", {})
        preset = str(detector_cfg.get("preset", "balanced"))
        if preset not in {p.value for p in DetectorPreset}:
            preset = DetectorPreset.BALANCED.value
        self._detector_preset = preset
        advanced = detector_cfg.get("advanced", {})
        if not isinstance(advanced, dict):
            advanced = {}
        try:
            rel_height = float(advanced.get("rel_height", 0.5))
        except (TypeError, ValueError):
            rel_height = 0.5
        self._detector_rel_height = min(0.99, max(0.01, rel_height))
        self.detector_preset_combo.blockSignals(True)
        self.detector_preset_combo.setCurrentIndex(
            self.detector_preset_combo.findData(self._detector_preset)
        )
        self.detector_preset_combo.blockSignals(False)
        self.rel_height_spin.blockSignals(True)
        self.rel_height_spin.setValue(self._detector_rel_height)
        self.rel_height_spin.blockSignals(False)

        # Secondary gating
        self._secondary_enabled = sess["gating"]["secondary"]["enabled"]
        self._primary_gates["amp_min"] = sess["gating"]["primary"]["amp_min"]
        self._primary_gates["amp_max"] = sess["gating"]["primary"]["amp_max"]
        self._primary_gates["width_min"] = sess["gating"]["primary"]["width_min"]
        self._primary_gates["width_max"] = sess["gating"]["primary"]["width_max"]
        self._secondary_gates["area_min"] = sess["gating"]["secondary"]["area_min"]
        self._secondary_gates["area_max"] = sess["gating"]["secondary"]["area_max"]
        self.secondary_toggle.setText(
            f"Secondary Gating: {'ON' if self._secondary_enabled else 'OFF'}"
        )
        self.secondary_group.setVisible(self._secondary_enabled)

        time_gate_conf = sess.get("time_gating", {"enabled": False, "ranges": []})
        ranges = []
        for gate in time_gate_conf.get("ranges", []):
            if isinstance(gate, (list, tuple)) and len(gate) == 2:
                ranges.append(
                    (float(min(gate[0], gate[1])), float(max(gate[0], gate[1])))
                )
        self._time_gates = ranges
        self.timeline.set_time_gates(ranges)
        self.time_gate_count_label.setText(f"Gates: {len(self._time_gates)}")
        self._set_time_gating_enabled(bool(time_gate_conf.get("enabled", False)))

        # Timeline time-scale
        self._time_scale = float(sess.get("time_scale", 1.0))
        self.time_scale_spin.blockSignals(True)
        self.time_scale_spin.setValue(self._time_scale)
        self.time_scale_spin.blockSignals(False)
        self.timeline.set_time_scale(self._time_scale)

        # Channel display
        channel_display = sess.get("channel_display", {})
        for raw_idx, raw_entry in channel_display.items():
            try:
                ch_idx = int(raw_idx)
            except (TypeError, ValueError):
                continue
            if not isinstance(raw_entry, dict):
                continue
            defaults = self._channel_display.get(
                ch_idx,
                {
                    "visible": True,
                    "order": ch_idx + 1,
                    "color": CHANNEL_COLORS[ch_idx % len(CHANNEL_COLORS)],
                    "opacity": 1.0,
                },
            )
            self._channel_display[ch_idx] = {
                "visible": bool(raw_entry.get("visible", defaults["visible"])),
                "order": int(raw_entry.get("order", defaults["order"])),
                "color": str(raw_entry.get("color", defaults["color"])),
                "opacity": float(raw_entry.get("opacity", defaults["opacity"])),
            }
        for ch_idx in self.channel_visible_checks:
            defaults = self._channel_display[ch_idx]
            entry = channel_display.get(str(ch_idx), channel_display.get(ch_idx, {}))
            self._channel_display[ch_idx] = {
                "visible": bool(entry.get("visible", defaults["visible"])),
                "order": int(entry.get("order", defaults["order"])),
                "color": str(entry.get("color", defaults["color"])),
                "opacity": float(entry.get("opacity", defaults["opacity"])),
            }
            self.channel_visible_checks[ch_idx].blockSignals(True)
            self.channel_visible_checks[ch_idx].setChecked(
                self._channel_display[ch_idx]["visible"]
            )
            self.channel_visible_checks[ch_idx].blockSignals(False)

            self.channel_order_spins[ch_idx].blockSignals(True)
            self.channel_order_spins[ch_idx].setValue(
                self._channel_display[ch_idx]["order"]
            )
            self.channel_order_spins[ch_idx].blockSignals(False)

            self.channel_opacity_spins[ch_idx].blockSignals(True)
            self.channel_opacity_spins[ch_idx].setValue(
                self._channel_display[ch_idx]["opacity"]
            )
            self.channel_opacity_spins[ch_idx].blockSignals(False)
            self._refresh_channel_color_button(ch_idx)

        if self._data is not None:
            self._refresh_timeline()
            if self._peak_results:
                self.timeline.mark_peaks(self._peak_results)
        self._update_gating()

    def _on_export_csv(self):
        """Export peak table to CSV."""
        if not self._peak_results:
            QMessageBox.warning(self, "No Data", "Run analysis first.")
            return

        file_dialog = QFileDialog(self)
        file_dialog.setAcceptMode(QFileDialog.AcceptSave)
        file_dialog.setNameFilter("CSV Files (*.csv)")
        file_dialog.setDefaultSuffix("csv")

        if file_dialog.exec():
            filepath = Path(file_dialog.selectedFiles()[0])
            try:
                from tfads.api import export_results

                export_results(
                    self._peak_results,
                    self._masks,
                    fs=self._fs,
                    time_scale=self._time_scale,
                    detector_preset=self._detector_preset,
                    detector_config={"rel_height": self._detector_rel_height},
                    output_path=filepath,
                )
                self.status_bar.showMessage(f"Exported peaks: {filepath.name}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to export:\n{str(e)}")

    def _on_export_excel(self):
        """Export peak table to Excel."""
        if not self._peak_results:
            QMessageBox.warning(self, "No Data", "Run analysis first.")
            return

        file_dialog = QFileDialog(self)
        file_dialog.setAcceptMode(QFileDialog.AcceptSave)
        file_dialog.setNameFilter("Excel Files (*.xlsx)")
        file_dialog.setDefaultSuffix("xlsx")

        if file_dialog.exec():
            filepath = Path(file_dialog.selectedFiles()[0])
            try:
                from tfads.api import export_results

                export_results(
                    self._peak_results,
                    self._masks,
                    fs=self._fs,
                    time_scale=self._time_scale,
                    detector_preset=self._detector_preset,
                    detector_config={"rel_height": self._detector_rel_height},
                    output_path=filepath,
                    format="excel",
                )
                self.status_bar.showMessage(f"Exported peaks: {filepath.name}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to export:\n{str(e)}")

    def _maybe_offer_fcs_conversion(self, source_path: Path):
        """Offer to save an FCS copy beside newly loaded Excel data."""
        if (
            source_path.suffix.lower() not in {".xls", ".xlsx"}
            or self._raw_data is None
        ):
            return

        output_path = source_path.with_suffix(".fcs")
        answer = QMessageBox.question(
            self,
            "Convert to FCS?",
            "Also convert this Excel trace to FCS and save it beside the source file?\n"
            f"{output_path}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if output_path.exists():
            overwrite = QMessageBox.question(
                self,
                "Overwrite FCS file?",
                f"{output_path.name} already exists. Replace it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if overwrite != QMessageBox.StandardButton.Yes:
                return
        try:
            write_fcs(
                self._raw_data,
                output_path,
                channel_names=[
                    f"PMT-{idx + 1}" for idx in range(self._raw_data.shape[0])
                ],
                fs=self._fs,
                source_name=source_path.name,
                time_ms=self._time_axis_ms(self._raw_data.shape[1]),
            )
            self.status_bar.showMessage(f"FCS copy saved: {output_path.name}")
        except (FCSWriteError, OSError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "FCS conversion failed",
                f"The Excel file was loaded, but FCS conversion failed:\n{exc}",
            )

    def _on_export_fcs(self):
        """Export the currently loaded raw trace to FCS 3.0."""
        if self._raw_data is None:
            QMessageBox.warning(self, "No Data", "Load a data file first.")
            return

        initial_dir = (
            Path(self._data_filepath).parent if self._data_filepath else Path.cwd()
        )
        file_dialog = QFileDialog(self)
        file_dialog.setAcceptMode(QFileDialog.AcceptSave)
        file_dialog.setDirectory(str(initial_dir))
        file_dialog.setNameFilter("FCS Files (*.fcs)")
        file_dialog.setDefaultSuffix("fcs")

        if file_dialog.exec():
            filepath = Path(file_dialog.selectedFiles()[0])
            if filepath.suffix.lower() != ".fcs":
                filepath = filepath.with_suffix(".fcs")
            try:
                write_fcs(
                    self._raw_data,
                    filepath,
                    channel_names=[
                        f"PMT-{idx + 1}" for idx in range(self._raw_data.shape[0])
                    ],
                    fs=self._fs,
                    source_name=(
                        Path(self._data_filepath).name if self._data_filepath else None
                    ),
                    time_ms=self._time_axis_ms(self._raw_data.shape[1]),
                )
                self.status_bar.showMessage(f"Exported FCS: {filepath.name}")
            except (FCSWriteError, OSError, ValueError) as exc:
                QMessageBox.critical(
                    self, "FCS export failed", f"Failed to export FCS:\n{exc}"
                )

    def _time_axis_ms(self, n_samples: int) -> np.ndarray:
        """Return the analyzer's uniform source-time axis in milliseconds."""
        return np.arange(n_samples, dtype=np.float64) / float(self._fs) * 1000.0

    def _on_export_figures(self):
        """Export scatter plots to PNG."""
        if not self._peak_results:
            QMessageBox.warning(self, "No Data", "Run analysis first.")
            return

        dir_dialog = QFileDialog(self)
        dir_dialog.setFileMode(QFileDialog.Directory)
        dir_dialog.setOption(QFileDialog.ShowDirsOnly)

        if dir_dialog.exec():
            out_dir = Path(dir_dialog.selectedFiles()[0])
            try:
                for i, panel in enumerate(self.scatter_panels):
                    panel.export_figure(str(out_dir / f"pmt{i+1}_scatter.png"))
                    panel.export_figure(str(out_dir / f"pmt{i+1}_scatter.svg"))
                self.spacing_panel.figure.savefig(
                    str(out_dir / "spacing_histogram.png"),
                    dpi=300,
                    facecolor=COLORS["background"],
                )
                self.spacing_panel.figure.savefig(
                    str(out_dir / "spacing_histogram.svg"),
                    facecolor=COLORS["background"],
                )
                if self._secondary_enabled:
                    self.area_scatter.export_figure(str(out_dir / "area_scatter.png"))
                    self.area_scatter.export_figure(str(out_dir / "area_scatter.svg"))
                self.status_bar.showMessage(f"Figures exported to: {out_dir}")
            except Exception as e:
                QMessageBox.critical(
                    self, "Error", f"Failed to export figures:\n{str(e)}"
                )

    def _on_copy_stats(self):
        """Copy summary statistics to clipboard."""
        if not self._peak_results:
            QMessageBox.warning(self, "No Data", "Run analysis first.")
            return

        clipboard = QApplication.clipboard()

        lines = ["TFADS Analysis Summary", "=" * 30]
        for ch_idx, ch_result in enumerate(self._peak_results):
            n_peaks = len(ch_result["peak_idx"])
            if ch_idx < len(self._masks):
                n_selected = int(np.sum(self._masks[ch_idx]))
            else:
                n_selected = 0
            lines.append(
                f"{self._channel_label(ch_idx)}: {n_peaks} peaks ({n_selected} selected)"
            )

        text = "\n".join(lines)
        clipboard.setText(text)
        self.status_bar.showMessage("Stats copied to clipboard")

    def _on_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About TFADS-Analysis",
            f"<h3>TFADS-Analysis Desktop v{__version__}</h3>"
            "<p>A pure-Python recreation of the LabVIEW TFADS signal-processing pipeline.</p>"
            "<p>Features: peak detection, amplitude/width/area calculation, "
            "interactive timeline, primary & secondary gating, session persistence.</p>"
            "<p>License: MIT</p>",
        )

    def closeEvent(self, event):
        """Handle window close event."""
        if self._analysis_thread and self._analysis_thread.isRunning():
            self._analysis_thread.request_cancel()
            self._analysis_thread.wait()
        self._recovery_timer.stop()
        try:
            self._recovery_path.unlink(missing_ok=True)
        except OSError:
            pass
        event.accept()
