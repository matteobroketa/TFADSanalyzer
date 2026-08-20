"""Timeline view using pyqtgraph for GPU-accelerated waveform visualization."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

# Color scheme matching LabVIEW
COLORS = {
    "PMT-1": "#1f77b4",  # Blue
    "PMT-2": "#2ca02c",  # Green
    "PMT-3": "#d62728",  # Red
    "threshold": "#ff7f0e",  # Orange
    "selected": "#e377c2",  # Magenta
    "background": "#2b2b2b",
    "text": "#ffffff",
    "grid": "#404040",
}

CHANNEL_NAMES = ["PMT-1", "PMT-2", "PMT-3"]
CHANNEL_COLORS = [COLORS["PMT-1"], COLORS["PMT-2"], COLORS["PMT-3"]]


class TimeAxisItem(pg.AxisItem):
    """Axis that renders sample-index x values as scaled time."""

    def __init__(self, orientation: str = "bottom"):
        super().__init__(orientation=orientation)
        self._fs = 1.0
        self._time_scale = 1.0
        self._display_in_minutes = False

    def set_transform(self, fs: float, time_scale: float, display_in_minutes: bool):
        self._fs = max(float(fs), 1e-12)
        self._time_scale = max(float(time_scale), 1e-12)
        self._display_in_minutes = bool(display_in_minutes)

    def tickStrings(self, values, scale, spacing):
        del scale, spacing
        fs = self._fs
        time_scale = self._time_scale
        in_minutes = self._display_in_minutes
        labels = []
        for value in values:
            display_seconds = float(value) / fs * time_scale
            shown = display_seconds / 60.0 if in_minutes else display_seconds
            labels.append(f"{shown:.3f}".rstrip("0").rstrip("."))
        return labels


class TimelineViewBox(pg.ViewBox):
    """Custom view box with explicit wheel-zoom mode mapping.

    Mapping:
    - Wheel: X only
    - Shift + Wheel: Y only
    - Ctrl + Shift + Wheel: X and Y
    """

    def wheelEvent(self, ev, axis=None):
        mods = ev.modifiers()
        if (mods & Qt.ControlModifier) and (mods & Qt.ShiftModifier):
            axis = None
        elif mods & Qt.ShiftModifier:
            axis = 1
        else:
            axis = 0
        super().wheelEvent(ev, axis=axis)


def _normalize_channel_display(
    channel_display: dict[int, dict] | None,
    n_channels: int,
) -> dict[int, dict]:
    """Normalize display config for channels."""
    cfg = {}
    for idx in range(n_channels):
        defaults = {
            "visible": True,
            "order": idx + 1,
            "color": CHANNEL_COLORS[idx % len(CHANNEL_COLORS)],
            "opacity": 1.0,
        }
        user = {}
        if channel_display and idx in channel_display:
            user = channel_display[idx] or {}
        cfg[idx] = {
            "visible": bool(user.get("visible", defaults["visible"])),
            "order": int(user.get("order", defaults["order"])),
            "color": str(user.get("color", defaults["color"])),
            "opacity": float(
                max(0.05, min(1.0, user.get("opacity", defaults["opacity"])))
            ),
        }
    return cfg


def _sample_visible_peaks(
    idx: np.ndarray,
    amp: np.ndarray,
    prominence: np.ndarray | None = None,
    max_markers: int = 5000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Limit visible markers, preferring highest-prominence candidates."""
    idx_arr = np.asarray(idx, dtype=np.int32)
    amp_arr = np.asarray(amp, dtype=np.float32)
    limit = int(max_markers)

    if limit < 1 or idx_arr.size == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
        )
    if idx_arr.size <= limit:
        keep_pos = np.arange(idx_arr.size, dtype=np.int32)
        return idx_arr, amp_arr, keep_pos

    prom = None if prominence is None else np.asarray(prominence, dtype=np.float32)
    if prom is None or prom.size != idx_arr.size:
        step = int(np.ceil(idx_arr.size / limit))
        keep_pos = np.arange(0, idx_arr.size, step, dtype=np.int32)
        return idx_arr[keep_pos], amp_arr[keep_pos], keep_pos

    keep = np.argpartition(prom, -limit)[-limit:]
    keep.sort()
    keep_pos = keep.astype(np.int32, copy=False)
    return idx_arr[keep_pos], amp_arr[keep_pos], keep_pos


class TimelineView(QWidget):
    """Interactive timeline view for raw voltage traces."""

    threshold_changed = Signal(float, float)  # (thresh_up, thresh_low)
    region_selected = Signal(float, float)  # (start_time, end_time)
    time_gates_changed = Signal(object)  # list[(start_s, end_s)] in scaled seconds

    def __init__(self, parent=None):
        super().__init__(parent)
        self._threshold_lines = {}
        self._channel_plots = []
        self._peak_scatters: dict[int, pg.ScatterPlotItem] = {}
        self._time_gate_regions = []
        self._time_gate_ranges: list[tuple[float, float]] = []
        self._suppress_time_gate_signal = False
        self._peak_results: list[dict] = []
        self._focused_peak: tuple[int, int] | None = None
        self._show_baseline_overlay = False
        self._show_boundaries_overlay = False
        self._baseline_curves: dict[int, pg.PlotDataItem] = {}
        self._boundary_scatters: dict[int, pg.ScatterPlotItem] = {}
        self._channels_data: np.ndarray | None = None
        self._fs = 10_000_000.0
        self._n_samples = 0
        self._time_scale = 1.0
        self._display_in_minutes = False
        self._channel_display = _normalize_channel_display(None, 3)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._axis_bottom = TimeAxisItem(orientation="bottom")
        self._view_box = TimelineViewBox(enableMenu=False)
        self.plot_widget = pg.PlotWidget(
            axisItems={"bottom": self._axis_bottom},
            viewBox=self._view_box,
        )
        self.plot_widget.setBackground(COLORS["background"])
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setLabel("left", "Voltage (V)")
        self.plot_widget.setLabel("bottom", "Time (s)")
        self.plot_widget.getAxis("left").setPen(pg.mkPen(COLORS["text"]))
        self.plot_widget.getAxis("bottom").setPen(pg.mkPen(COLORS["text"]))
        self.plot_widget.getAxis("left").setTextPen(pg.mkPen(COLORS["text"]))
        self.plot_widget.getAxis("bottom").setTextPen(pg.mkPen(COLORS["text"]))

        self.plot_widget.setMouseEnabled(x=True, y=True)
        self.plot_widget.enableAutoRange(x=False, y=True)
        self.plot_widget.getPlotItem().sigXRangeChanged.connect(
            self._on_x_range_changed
        )

        self._crosshair_v = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(COLORS["text"], style=Qt.DashLine),
        )
        self._crosshair_v.setZValue(100)
        self._crosshair_v.hide()
        self.plot_widget.addItem(self._crosshair_v)

        self._peak_update_timer = QTimer(self)
        self._peak_update_timer.setSingleShot(True)
        self._peak_update_timer.setInterval(25)
        self._peak_update_timer.timeout.connect(self._update_visible_peak_markers)

        layout.addWidget(self.plot_widget)

    def set_time_scale(self, time_scale: float):
        """Set x-axis time multiplier for display and time gating."""
        self._time_scale = max(float(time_scale), 1e-12)
        self._update_axis_mode()
        # Recompute gate values in scaled seconds against unchanged sample-index regions.
        self._refresh_time_gate_ranges(emit=True)

    def get_time_scale(self) -> float:
        """Return current timeline time scale."""
        return float(self._time_scale)

    def set_channel_display(self, channel_display: dict[int, dict]):
        """Set per-channel display config (visible/order/color/opacity)."""
        self._channel_display = {
            int(ch_idx): dict(config or {})
            for ch_idx, config in channel_display.items()
        }

    def _update_axis_mode(self):
        """Update axis transform and unit label."""
        total_display_seconds = 0.0
        if self._fs > 0 and self._n_samples > 0:
            total_display_seconds = (
                float(self._n_samples) / self._fs
            ) * self._time_scale
        self._display_in_minutes = total_display_seconds > 60.0
        self._axis_bottom.set_transform(
            self._fs,
            self._time_scale,
            self._display_in_minutes,
        )
        unit = "min" if self._display_in_minutes else "s"
        self.plot_widget.setLabel("bottom", f"Time ({unit})")

    def _display_seconds_to_x(self, display_seconds: float) -> float:
        base_seconds = float(display_seconds) / self._time_scale
        return base_seconds * self._fs

    def _x_to_display_seconds(self, x_value: float) -> float:
        base_seconds = float(x_value) / self._fs
        return base_seconds * self._time_scale

    def _make_color(self, color_hex: str, opacity: float):
        color = pg.mkColor(color_hex)
        color.setAlphaF(float(max(0.05, min(1.0, opacity))))
        return color

    def plot_trace(self, channels: np.ndarray, fs: float):
        """Plot voltage traces for all channels."""
        existing_regions_x = [
            tuple(region.getRegion()) for region in self._time_gate_regions
        ]
        self.plot_widget.clear()
        self._channel_plots = []
        self._threshold_lines = {}
        self._peak_scatters = {}
        self._peak_results = []
        self._focused_peak = None
        self._baseline_curves = {}
        self._boundary_scatters = {}
        self._time_gate_regions = []
        self._time_gate_ranges = []
        self._channels_data = None

        self._fs = float(fs)
        self._n_samples = int(channels.shape[1]) if channels.ndim == 2 else 0
        self._channels_data = np.asarray(channels, dtype=np.float32)
        self._channel_display = _normalize_channel_display(
            self._channel_display, int(channels.shape[0])
        )
        self._update_axis_mode()

        n_channels = channels.shape[0]
        ordered = sorted(
            range(n_channels),
            key=lambda idx: (self._channel_display[idx]["order"], idx),
        )

        for ch_idx in ordered:
            style = self._channel_display[ch_idx]
            if not style["visible"]:
                continue
            y_data = np.asarray(channels[ch_idx], dtype=np.float32)
            color = self._make_color(style["color"], style["opacity"])
            pen = pg.mkPen(color, width=1)
            curve = self.plot_widget.plot(
                y=y_data,
                pen=pen,
                name=(
                    CHANNEL_NAMES[ch_idx]
                    if ch_idx < len(CHANNEL_NAMES)
                    else f"CH-{ch_idx}"
                ),
            )
            curve.setClipToView(True)
            curve.setDownsampling(auto=True, method="peak")
            self._channel_plots.append(curve)

        self._add_threshold_lines()

        self._crosshair_v = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(COLORS["text"], style=Qt.DashLine),
        )
        self._crosshair_v.setZValue(100)
        self._crosshair_v.hide()
        self.plot_widget.addItem(self._crosshair_v)

        x_max = max(self._n_samples - 1, 1)
        self.plot_widget.setLimits(xMin=0.0, xMax=float(x_max))
        self.plot_widget.setXRange(0.0, float(x_max), padding=0.0)
        if self._channel_plots:
            self.plot_widget.getViewBox().autoRange(items=self._channel_plots)

        if existing_regions_x:
            self._suppress_time_gate_signal = True
            for x0, x1 in existing_regions_x:
                self._create_time_gate_region_from_x(float(x0), float(x1))
            self._suppress_time_gate_signal = False
            self._refresh_time_gate_ranges(emit=False)

    def _add_threshold_lines(self):
        self._thresh_up_line = pg.InfiniteLine(
            angle=0,
            movable=True,
            pen=pg.mkPen(COLORS["threshold"], width=2),
            label="T_up",
        )
        self._thresh_up_line.sigPositionChanged.connect(self._on_threshold_changed)
        self.plot_widget.addItem(self._thresh_up_line)

        self._thresh_low_line = pg.InfiniteLine(
            angle=0,
            movable=True,
            pen=pg.mkPen(COLORS["threshold"], width=2, style=Qt.DashLine),
            label="T_low",
        )
        self._thresh_low_line.sigPositionChanged.connect(self._on_threshold_changed)
        self.plot_widget.addItem(self._thresh_low_line)

        self._threshold_lines["up"] = self._thresh_up_line
        self._threshold_lines["low"] = self._thresh_low_line

    def set_thresholds(self, thresh_up: float, thresh_low: float):
        if "up" in self._threshold_lines:
            self._threshold_lines["up"].setPos(thresh_up)
        if "low" in self._threshold_lines:
            self._threshold_lines["low"].setPos(thresh_low)

    def _on_threshold_changed(self):
        if "up" in self._threshold_lines and "low" in self._threshold_lines:
            self.threshold_changed.emit(
                self._threshold_lines["up"].value(),
                self._threshold_lines["low"].value(),
            )

    def _create_time_gate_region_from_x(self, x0: float, x1: float):
        region = pg.LinearRegionItem(
            values=[float(min(x0, x1)), float(max(x0, x1))],
            orientation=pg.LinearRegionItem.Vertical,
            movable=True,
            brush=pg.mkBrush(227, 119, 194, 40),
            pen=pg.mkPen(COLORS["selected"], width=2),
            hoverBrush=pg.mkBrush(227, 119, 194, 70),
        )
        region.setZValue(8)
        region.sigRegionChanged.connect(self._on_time_region_changed)
        self.plot_widget.addItem(region)
        self._time_gate_regions.append(region)

    def _create_time_gate_region(self, start_s: float, end_s: float):
        self._create_time_gate_region_from_x(
            self._display_seconds_to_x(start_s),
            self._display_seconds_to_x(end_s),
        )

    def _refresh_time_gate_ranges(self, emit: bool = True):
        ranges: list[tuple[float, float]] = []
        for region in self._time_gate_regions:
            start_x, end_x = region.getRegion()
            start_s = self._x_to_display_seconds(start_x)
            end_s = self._x_to_display_seconds(end_x)
            ranges.append((float(min(start_s, end_s)), float(max(start_s, end_s))))
        ranges.sort(key=lambda item: item[0])
        self._time_gate_ranges = ranges
        if emit and not self._suppress_time_gate_signal:
            self.time_gates_changed.emit(list(self._time_gate_ranges))

    def _on_time_region_changed(self):
        if self._suppress_time_gate_signal:
            return
        self._refresh_time_gate_ranges(emit=True)

    def add_time_gate(self, start_s: float | None = None, end_s: float | None = None):
        view_start, view_end = self.get_view_range()
        if (
            not np.isfinite(view_start)
            or not np.isfinite(view_end)
            or view_end <= view_start
        ):
            view_start, view_end = 0.0, max(1.0 / self._fs, 1.0)
        span = max(1e-9, view_end - view_start)
        if start_s is None or end_s is None:
            start_s = view_start + span * 0.35
            end_s = view_start + span * 0.65
        self._suppress_time_gate_signal = True
        self._create_time_gate_region(
            float(min(start_s, end_s)), float(max(start_s, end_s))
        )
        self._suppress_time_gate_signal = False
        self._refresh_time_gate_ranges(emit=True)

    def clear_time_gates(self, emit: bool = True):
        for region in self._time_gate_regions:
            self.plot_widget.removeItem(region)
        self._time_gate_regions = []
        self._time_gate_ranges = []
        if emit:
            self.time_gates_changed.emit([])

    def get_time_gates(self) -> list[tuple[float, float]]:
        return list(self._time_gate_ranges)

    def set_time_gates(self, ranges: list[tuple[float, float]], emit: bool = True):
        self._suppress_time_gate_signal = True
        self.clear_time_gates(emit=False)
        for start_s, end_s in ranges:
            self._create_time_gate_region(
                float(min(start_s, end_s)), float(max(start_s, end_s))
            )
        self._suppress_time_gate_signal = False
        self._refresh_time_gate_ranges(emit=emit)

    def mark_peaks(self, peak_results: list[dict]):
        self._peak_results = peak_results
        for scatter in self._peak_scatters.values():
            self.plot_widget.removeItem(scatter)
        self._peak_scatters = {}
        for curve in self._baseline_curves.values():
            self.plot_widget.removeItem(curve)
        self._baseline_curves = {}
        for scatter in self._boundary_scatters.values():
            self.plot_widget.removeItem(scatter)
        self._boundary_scatters = {}

        for ch_idx in range(len(peak_results)):
            style = self._channel_display.get(ch_idx, {})
            if not style.get("visible", True):
                continue
            brush = pg.mkBrush(
                self._make_color(
                    style.get("color", "#ffffff"), style.get("opacity", 1.0)
                )
            )
            scatter = pg.ScatterPlotItem(size=4, pen=None, brush=brush)
            scatter.setZValue(50)
            self.plot_widget.addItem(scatter)
            self._peak_scatters[ch_idx] = scatter

        self._sync_overlay_items()
        self._update_visible_peak_markers()

    def focus_peak(self, channel_index: int, peak_position: int):
        """Center the timeline on a peak selected from the linked peak table."""
        if channel_index < 0 or channel_index >= len(self._peak_results):
            return
        peak_idx = np.asarray(
            self._peak_results[channel_index].get("peak_idx", []), dtype=np.int64
        )
        if peak_position < 0 or peak_position >= peak_idx.size:
            return
        sample_index = int(peak_idx[peak_position])
        self._focused_peak = (int(channel_index), int(peak_position))
        self._crosshair_v.setPos(float(sample_index))
        self._crosshair_v.show()

        start_idx = np.asarray(
            self._peak_results[channel_index].get("start_idx", []), dtype=np.int64
        )
        end_idx = np.asarray(
            self._peak_results[channel_index].get("end_idx", []), dtype=np.int64
        )
        if (
            start_idx.size == peak_idx.size
            and end_idx.size == peak_idx.size
            and end_idx[peak_position] >= start_idx[peak_position]
        ):
            width = max(1, int(end_idx[peak_position] - start_idx[peak_position]))
            half_span = max(32, width * 5)
        else:
            half_span = 100
        max_sample = max(1, self._n_samples - 1)
        half_span = min(half_span, max(32, max_sample // 10))
        x_min = max(0, sample_index - half_span)
        x_max = min(max_sample, sample_index + half_span)
        if x_max <= x_min:
            x_min, x_max = max(0, sample_index - 1), min(max_sample, sample_index + 1)
        self.plot_widget.setXRange(float(x_min), float(x_max), padding=0.0)

    def clear_peak_focus(self):
        """Clear the linked peak marker from the timeline."""
        self._focused_peak = None
        self._crosshair_v.hide()

    def set_show_baseline_overlay(self, show: bool):
        """Enable/disable optional baseline overlay rendering."""
        self._show_baseline_overlay = bool(show)
        self._sync_overlay_items()
        self._update_visible_peak_markers()

    def set_show_boundaries_overlay(self, show: bool):
        """Enable/disable optional peak-boundary overlay rendering."""
        self._show_boundaries_overlay = bool(show)
        self._sync_overlay_items()
        self._update_visible_peak_markers()

    def _sync_overlay_items(self):
        for curve in self._baseline_curves.values():
            self.plot_widget.removeItem(curve)
        self._baseline_curves = {}
        for scatter in self._boundary_scatters.values():
            self.plot_widget.removeItem(scatter)
        self._boundary_scatters = {}

        if not self._peak_results or not self._peak_scatters:
            return

        for ch_idx in self._peak_scatters:
            style = self._channel_display.get(ch_idx, {})
            color = self._make_color(
                style.get("color", "#ffffff"), style.get("opacity", 1.0)
            )
            if self._show_baseline_overlay:
                ch_result = self._peak_results[ch_idx]
                baseline = np.asarray(
                    ch_result.get("baseline_V", ch_result.get("baseline", [])),
                    dtype=np.float32,
                )
                if baseline.size == self._n_samples and baseline.size > 0:
                    curve = pg.PlotDataItem(
                        x=np.arange(baseline.size, dtype=np.float32),
                        y=baseline,
                        pen=pg.mkPen(color, width=1, style=Qt.DashLine),
                    )
                    curve.setZValue(25)
                    curve.setClipToView(True)
                    self.plot_widget.addItem(curve)
                    self._baseline_curves[ch_idx] = curve
            if self._show_boundaries_overlay:
                brush = pg.mkBrush(color)
                scatter = pg.ScatterPlotItem(size=3, pen=None, brush=brush)
                scatter.setZValue(45)
                self.plot_widget.addItem(scatter)
                self._boundary_scatters[ch_idx] = scatter

    def _on_x_range_changed(self, _view_box, _range):
        if self._peak_results:
            self._peak_update_timer.start()

    def _update_visible_peak_markers(self):
        if not self._peak_results or not self._peak_scatters:
            return

        x_range = self.plot_widget.viewRange()[0]
        x_min = float(min(x_range[0], x_range[1]))
        x_max = float(max(x_range[0], x_range[1]))
        i0 = max(0, int(np.floor(x_min)))
        i1 = min(max(self._n_samples - 1, 0), int(np.ceil(x_max)))
        max_markers = 5000

        for ch_idx, scatter in self._peak_scatters.items():
            ch_result = self._peak_results[ch_idx]
            peak_idx = np.asarray(ch_result.get("peak_idx", []), dtype=np.int32)
            amplitude = np.asarray(
                ch_result.get("height_V", ch_result.get("amplitude", [])),
                dtype=np.float32,
            )
            prominence = np.asarray(ch_result.get("prominence_V", []), dtype=np.float32)
            if peak_idx.size == 0:
                scatter.setData([], [])
                if ch_idx in self._boundary_scatters:
                    self._boundary_scatters[ch_idx].setData([], [])
                continue
            left = int(np.searchsorted(peak_idx, i0, side="left"))
            right = int(np.searchsorted(peak_idx, i1, side="right"))
            vis_idx = peak_idx[left:right]
            vis_amp = amplitude[left:right]
            vis_prom = (
                prominence[left:right] if prominence.size == peak_idx.size else None
            )
            sampled_idx, sampled_amp, sampled_pos = _sample_visible_peaks(
                vis_idx,
                vis_amp,
                vis_prom,
                max_markers=max_markers,
            )
            scatter.setData(
                x=sampled_idx.astype(np.float32),
                y=sampled_amp.astype(np.float32),
            )

            if ch_idx not in self._boundary_scatters:
                continue
            start_idx = np.asarray(ch_result.get("start_idx", []), dtype=np.int32)
            end_idx = np.asarray(ch_result.get("end_idx", []), dtype=np.int32)
            if start_idx.size != peak_idx.size or end_idx.size != peak_idx.size:
                self._boundary_scatters[ch_idx].setData([], [])
                continue
            vis_start = start_idx[left:right]
            vis_end = end_idx[left:right]
            if vis_idx.size == 0:
                self._boundary_scatters[ch_idx].setData([], [])
                continue
            if sampled_pos.size == 0:
                self._boundary_scatters[ch_idx].setData([], [])
                continue
            if (
                self._channels_data is None
                or ch_idx >= self._channels_data.shape[0]
                or self._channels_data[ch_idx].size == 0
            ):
                self._boundary_scatters[ch_idx].setData([], [])
                continue
            sel_start = vis_start[sampled_pos]
            sel_end = vis_end[sampled_pos]
            signal = self._channels_data[ch_idx]
            sel_start_clipped = np.clip(sel_start, 0, signal.size - 1)
            sel_end_clipped = np.clip(sel_end, 0, signal.size - 1)
            start_amp = signal[sel_start_clipped]
            end_amp = signal[sel_end_clipped]
            bound_x = np.concatenate((sel_start, sel_end)).astype(np.float32)
            bound_y = np.concatenate((start_amp, end_amp)).astype(np.float32)
            self._boundary_scatters[ch_idx].setData(x=bound_x, y=bound_y)

    def get_view_range(self):
        x_range = self.plot_widget.viewRange()[0]
        return self._x_to_display_seconds(x_range[0]), self._x_to_display_seconds(
            x_range[1]
        )

    def get_y_range(self):
        y_range = self.plot_widget.viewRange()[1]
        return y_range[0], y_range[1]

    def set_y_range(self, y_min: float, y_max: float):
        if y_min >= y_max:
            return
        self.plot_widget.setYRange(y_min, y_max, padding=0)

    def auto_y_range(self):
        self.plot_widget.enableAutoRange(y=True)
        self.plot_widget.autoRange()
