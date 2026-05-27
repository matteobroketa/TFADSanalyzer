"""Main window for TFADS-Analysis Desktop Application.

Qt-based UI with docking layout, timeline view, scatter plots, and controls panel.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QDoubleSpinBox,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from tfads.io.loader import load_trace
from tfads import __version__
from tfads.analysis.model import (
    DetectorConfigOverride,
    DetectorPreset,
    resolve_detector_config,
)
from tfads.peaks.engine_v2 import detect_peaks_channel_v2, detect_peaks_v2
from tfads.gating.engine import apply_gating, validate_gates
from tfads.settings.session import SessionManager
from tfads.viz.timeline import TimelineView, COLORS, CHANNEL_NAMES, CHANNEL_COLORS
from tfads.viz.scatter import ScatterPlotPanel, SpacingHistogramPanel


class AnalysisWorker(QThread):
    """Background thread for peak detection to keep UI responsive."""

    progress = Signal(int)
    stage = Signal(str)
    finished = Signal(object)  # peak_results
    error = Signal(str)

    def __init__(
        self,
        data: np.ndarray,
        fs: float,
        thresh_up: float,
        thresh_low: float,
        min_spacing_ms: float,
        detector_preset: str = "balanced",
    ):
        super().__init__()
        self.data = data
        self.fs = fs
        self.thresh_up = thresh_up
        self.thresh_low = thresh_low
        self.min_spacing_ms = min_spacing_ms
        self.detector_preset = detector_preset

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
            result_payload = detect_peaks_v2(data=self.data, fs=self.fs, config=config)
            elapsed_s = time.perf_counter() - t0
            channel_timings = result_payload.get("timings", {}).get("channels", [])
            for timing in channel_timings:
                ch_idx = int(timing.get("channel_index", 0))
                ch_total = float(timing.get("total_s", 0.0))
                self.stage.emit(f"PMT-{ch_idx + 1} done ({ch_total:.1f}s)")
            self.progress.emit(100)
            self.stage.emit(f"Analysis complete ({elapsed_s:.1f}s)")
            self.finished.emit(result_payload)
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
        self._peak_results = []
        self._masks = []
        self._analysis_summary: dict = {}
        self._analysis_timings: dict = {}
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
        self._channel_display = {
            idx: {
                "visible": True,
                "order": idx + 1,
                "color": CHANNEL_COLORS[idx],
                "opacity": 1.0,
            }
            for idx in range(3)
        }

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

        file_menu.addSeparator()

        self.action_export_csv = QAction("Export &Peaks (CSV)...", self)
        self.action_export_csv.setShortcut(QKeySequence("Ctrl+E"))
        self.action_export_csv.triggered.connect(self._on_export_csv)
        file_menu.addAction(self.action_export_csv)

        self.action_export_excel = QAction("Export Peaks (&Excel)...", self)
        self.action_export_excel.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.action_export_excel.triggered.connect(self._on_export_excel)
        file_menu.addAction(self.action_export_excel)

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

    def _setup_status_bar(self):
        """Create status bar."""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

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
        self.gain_spinboxes = {}
        for i in range(3):
            spin = QDoubleSpinBox()
            spin.setRange(0.10, 5.00)
            spin.setValue(1.00)
            spin.setSingleStep(0.05)
            spin.setDecimals(3)
            spin.valueChanged.connect(self._on_gain_changed)
            self.gain_spinboxes[i] = spin
            gains_layout.addRow(f"PMT-{i+1}:", spin)
        gains_group.setLayout(gains_layout)
        layout.addWidget(gains_group)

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
        self.pmt_selector.setRange(1, 3)
        self.pmt_selector.setValue(2)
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
        self.channel_visible_checks = {}
        self.channel_order_spins = {}
        self.channel_opacity_spins = {}
        self.channel_color_buttons = {}
        for ch_idx in range(3):
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)

            visible = QCheckBox("On")
            visible.setChecked(True)
            visible.stateChanged.connect(
                lambda _state, idx=ch_idx: self._on_channel_display_changed(idx)
            )
            row_layout.addWidget(visible)

            order = QSpinBox()
            order.setRange(1, 3)
            order.setValue(ch_idx + 1)
            order.setFixedWidth(50)
            order.valueChanged.connect(
                lambda _value, idx=ch_idx: self._on_channel_display_changed(idx)
            )
            row_layout.addWidget(order)

            opacity = QDoubleSpinBox()
            opacity.setRange(0.05, 1.0)
            opacity.setDecimals(2)
            opacity.setSingleStep(0.05)
            opacity.setValue(1.0)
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

            display_layout.addRow(f"PMT-{ch_idx+1}:", row_widget)

            self.channel_visible_checks[ch_idx] = visible
            self.channel_order_spins[ch_idx] = order
            self.channel_opacity_spins[ch_idx] = opacity
            self.channel_color_buttons[ch_idx] = color_btn
            self._refresh_channel_color_button(ch_idx)

        display_group.setLayout(display_layout)
        layout.addWidget(display_group)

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

        layout.addStretch()
        dock.setWidget(widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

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
        overview_layout.addWidget(self.overview_summary_label)
        self.overview_labels = []
        for ch_idx in range(3):
            label = QLabel(f"{CHANNEL_NAMES[ch_idx]}: Detected 0, Selected 0")
            self.overview_labels.append(label)
            overview_layout.addWidget(label)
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

        self.scatter_panels = []
        for i in range(3):
            panel = ScatterPlotPanel(
                title=f"{CHANNEL_NAMES[i]}",
                x_label="Width (ms)",
                y_label="Amplitude (V)",
                color=CHANNEL_COLORS[i],
            )
            panel.setMinimumHeight(220)
            panel.gate_changed.connect(self._on_primary_gate_changed)
            self.scatter_panels.append(panel)
            primary_layout.addWidget(panel)
            panel.update_plot(np.array([]), np.array([]))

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
        peak_table_layout.addWidget(
            QLabel("Peak table baseline: sortable and filterable table planned.")
        )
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

    def _load_data(self, filepath: Path):
        """Load data file and update UI."""
        self.status_bar.showMessage(f"Loading {filepath.name}...")
        try:
            self._raw_data, self._fs = load_trace(filepath, self._fs, return_fs=True)
            self._data_filepath = str(filepath)
            self._apply_channel_scales()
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

    def _on_run_analysis(self):
        """Run peak detection analysis."""
        if self._data is None:
            QMessageBox.warning(self, "No Data", "Please open a data file first.")
            return
        if self._analysis_thread and self._analysis_thread.isRunning():
            return

        self.status_bar.showMessage("Running analysis...")
        self.run_button.setEnabled(False)
        self.action_run_analysis.setEnabled(False)

        thresh_up = float(self.thresh_up_spin.value())
        thresh_low = float(self.thresh_low_spin.value())
        min_spacing = float(self.min_spacing_spin.value())
        self._session.set_min_spacing(min_spacing)
        self._session.set_detector(self._detector_preset, {})

        # Run in background thread
        self._analysis_thread = AnalysisWorker(
            self._data,
            self._fs,
            thresh_up,
            thresh_low,
            min_spacing,
            detector_preset=self._detector_preset,
        )
        self._analysis_thread.progress.connect(self._on_analysis_progress)
        self._analysis_thread.stage.connect(self._on_analysis_stage)
        self._analysis_thread.finished.connect(self._on_analysis_finished)
        self._analysis_thread.error.connect(self._on_analysis_error)
        self._analysis_thread.start()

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
        self.run_button.setEnabled(True)
        self.action_run_analysis.setEnabled(True)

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

    def _update_overview_labels(self, summary: Optional[dict], timings: Optional[dict]):
        """Update overview/performance summaries after analysis."""
        total_detected = 0
        for ch_idx in range(3):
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
            self.overview_labels[ch_idx].setText(
                f"{CHANNEL_NAMES[ch_idx]}: Detected {detected}, Selected {selected}, "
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
        self.run_button.setEnabled(True)
        self.action_run_analysis.setEnabled(True)
        QMessageBox.critical(self, "Analysis Error", f"Failed to analyze data:\n{msg}")
        self.status_bar.showMessage(f"Analysis error: {msg}")

    def _on_threshold_changed(self, thresh_up: float, thresh_low: float):
        """Handle threshold cursor drag on timeline."""
        self.thresh_up_spin.setValue(thresh_up)
        self.thresh_low_spin.setValue(thresh_low)
        self._session.set_thresholds(thresh_up, thresh_low)

    def _on_threshold_spin_changed(self):
        """Handle threshold spinbox change."""
        t_up = float(self.thresh_up_spin.value())
        t_low = float(self.thresh_low_spin.value())
        self.timeline.set_thresholds(t_up, t_low)
        self._session.set_thresholds(t_up, t_low)

    def _on_auto_thresholds(self):
        """Auto-derive thresholds from selected primary PMT statistics."""
        if self._data is None:
            return
        ch_idx = int(self.pmt_selector.value()) - 1
        ch_idx = max(0, min(ch_idx, self._data.shape[0] - 1))
        signal = self._data[ch_idx].astype(np.float64)
        if signal.size == 0:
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
        for ch_idx in range(3):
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
        if self._peak_results:
            self._update_gating()

    def _on_secondary_toggle(self, checked: bool):
        """Toggle secondary gating visibility."""
        self._secondary_enabled = checked
        self.secondary_toggle.setText(f"Secondary Gating: {'ON' if checked else 'OFF'}")
        self.secondary_group.setVisible(checked)
        self._update_gating()

    def _on_min_spacing_changed(self, value: float):
        """Handle spacing spinbox changes."""
        self._session.set_min_spacing(float(value))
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

        self._session.set_primary_gates(amp_min, amp_max, width_min, width_max)
        self._session.set_secondary_gates(self._secondary_enabled, area_min, area_max)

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
            self._session.save(filepath)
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
        for ch_idx in range(3):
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
                    output_path=filepath,
                    format="excel",
                )
                self.status_bar.showMessage(f"Exported peaks: {filepath.name}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to export:\n{str(e)}")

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
                f"{CHANNEL_NAMES[ch_idx]}: {n_peaks} peaks ({n_selected} selected)"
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
            self._analysis_thread.terminate()
            self._analysis_thread.wait()
        event.accept()
