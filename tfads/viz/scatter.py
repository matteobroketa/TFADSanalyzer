"""Scatter plot panels for TFADS gating UI.

Uses matplotlib with QtAgg backend for static scatter plots.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector

from tfads.viz.timeline import COLORS


class ScatterPlotPanel(QWidget):
    """Matplotlib scatter plot with draggable gate cursors.

    Displays amplitude vs width (or area vs amplitude) for a single channel.
    """

    gate_changed = Signal(float, float, float, float)  # x_min, x_max, y_min, y_max

    def __init__(
        self,
        title: str = "",
        x_label: str = "X",
        y_label: str = "Y",
        color: str = "#1f77b4",
        parent=None,
    ):
        super().__init__(parent)
        self._color = color
        self._title = title
        self._x_label = x_label
        self._y_label = y_label
        self._selector: Optional[RectangleSelector] = None
        self._current_gate: Optional[tuple[float, float, float, float]] = None
        self._suppress_gate_signal = False
        self._setup_ui()

    def _setup_ui(self):
        """Initialize matplotlib figure and axes."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        self.figure = Figure(figsize=(4, 3.3), dpi=100)
        self.figure.set_facecolor(COLORS["background"])
        self.axes = self.figure.add_subplot(111)
        self.axes.set_facecolor(COLORS["background"])
        self.figure.subplots_adjust(left=0.14, right=0.98, top=0.88, bottom=0.24)

        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        # Store gate rectangles
        self._gate_rect = None
        self._selected_points = None
        self._highlight_index: Optional[int] = None
        self._highlight_artist = None
        self._plot_x = np.empty(0, dtype=np.float32)
        self._plot_y = np.empty(0, dtype=np.float32)
        self._empty = True

    def _on_selector_changed(self, eclick, erelease):
        """Handle user-driven rectangle gate changes."""
        if self._suppress_gate_signal:
            return
        if self._selector is None:
            return
        x0, x1, y0, y1 = self._selector.extents
        x_min, x_max = sorted((float(x0), float(x1)))
        y_min, y_max = sorted((float(y0), float(y1)))
        self._current_gate = (x_min, x_max, y_min, y_max)
        self.gate_changed.emit(x_min, x_max, y_min, y_max)

    def _ensure_selector(self):
        """Create interactive rectangle selector once."""
        if self._selector is not None:
            return
        self._selector = RectangleSelector(
            self.axes,
            self._on_selector_changed,
            useblit=False,
            button=[1],
            interactive=True,
            drag_from_anywhere=True,
            minspanx=0.0,
            minspany=0.0,
            spancoords="data",
        )

    def update_plot(
        self,
        x: np.ndarray,
        y: np.ndarray,
        mask: Optional[np.ndarray] = None,
        x_gate: Optional[tuple] = None,
        y_gate: Optional[tuple] = None,
    ):
        """Update scatter plot with new data.

        Parameters
        ----------
        x : np.ndarray
            X values (e.g., width or area).
        y : np.ndarray
            Y values (e.g., amplitude).
        mask : np.ndarray, optional
            Boolean mask for selected points.
        x_gate : tuple, optional
            (x_min, x_max) gate limits.
        y_gate : tuple, optional
            (y_min, y_max) gate limits.
        """
        self.axes.clear()
        self._highlight_artist = None
        self._plot_x = np.asarray(x)
        self._plot_y = np.asarray(y)

        if len(x) == 0 or len(y) == 0:
            self._empty = True
            self.axes.text(
                0.5,
                0.5,
                "No data",
                ha="center",
                va="center",
                color=COLORS["text"],
                transform=self.axes.transAxes,
            )
            self.canvas.draw()
            return
        self._empty = False

        # Plot all points
        self.axes.scatter(x, y, s=10, c=self._color, alpha=0.6, label="All peaks")

        # Highlight selected points
        if mask is not None and np.any(mask):
            self.axes.scatter(
                x[mask],
                y[mask],
                s=25,
                c=COLORS["selected"],
                alpha=0.9,
                label="Selected",
                edgecolors="white",
                linewidths=0.5,
            )

        self._draw_highlight()

        # Draw gate rectangle
        if x_gate is not None and y_gate is not None:
            rect = Rectangle(
                (x_gate[0], y_gate[0]),
                x_gate[1] - x_gate[0],
                y_gate[1] - y_gate[0],
                fill=False,
                edgecolor=COLORS["threshold"],
                linewidth=2,
                linestyle="--",
            )
            self.axes.add_patch(rect)
            self._current_gate = (
                float(x_gate[0]),
                float(x_gate[1]),
                float(y_gate[0]),
                float(y_gate[1]),
            )
        else:
            self._current_gate = None

        self.axes.set_title(self._title, color=COLORS["text"], fontsize=10)
        self.axes.set_xlabel(self._x_label, color=COLORS["text"])
        self.axes.set_ylabel(self._y_label, color=COLORS["text"])
        self.axes.tick_params(colors=COLORS["text"])
        self.axes.spines["bottom"].set_color(COLORS["grid"])
        self.axes.spines["top"].set_color(COLORS["grid"])
        self.axes.spines["left"].set_color(COLORS["grid"])
        self.axes.spines["right"].set_color(COLORS["grid"])

        if mask is not None and np.any(mask):
            self.axes.legend(
                facecolor=COLORS["background"],
                edgecolor=COLORS["grid"],
                labelcolor=COLORS["text"],
            )

        # Keep selector interactive and synchronized with current gate.
        self._ensure_selector()
        if self._selector is not None:
            self._selector.set_active(True)
            if self._current_gate is not None:
                self._suppress_gate_signal = True
                self._selector.extents = self._current_gate
                self._suppress_gate_signal = False

        self.canvas.draw()

    def _draw_highlight(self):
        """Draw the linked-inspection marker for the currently focused point."""
        if self._highlight_index is None:
            return
        index = int(self._highlight_index)
        if index < 0 or index >= self._plot_x.size or index >= self._plot_y.size:
            return
        self._highlight_artist = self.axes.scatter(
            [self._plot_x[index]],
            [self._plot_y[index]],
            s=90,
            facecolors="none",
            edgecolors=COLORS["text"],
            linewidths=1.5,
            zorder=10,
            label="Focused peak",
        )

    def highlight_point(self, index: int | None):
        """Highlight one plotted point by its row index, or clear the highlight."""
        self._highlight_index = None if index is None else int(index)
        if self._highlight_artist is not None:
            try:
                self._highlight_artist.remove()
            except (ValueError, AttributeError):
                pass
            self._highlight_artist = None
        if not self._empty:
            self._draw_highlight()
            self.canvas.draw_idle()

    def export_figure(self, filepath: str, dpi: int = 300):
        """Export the figure to PNG or SVG.

        Parameters
        ----------
        filepath : str
            Output file path (.png or .svg).
        dpi : int
            Resolution for PNG export.
        """
        self.figure.savefig(
            filepath, dpi=dpi, facecolor=COLORS["background"], bbox_inches="tight"
        )


class SpacingHistogramPanel(QWidget):
    """Histogram panel for peak spacing visualization."""

    min_spacing_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._spacing_line = None
        self._dragging_spacing = False
        self._setup_ui()

    def _setup_ui(self):
        """Initialize matplotlib figure and axes."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        self.figure = Figure(figsize=(4, 3), dpi=100)
        self.figure.set_facecolor(COLORS["background"])
        self.axes = self.figure.add_subplot(111)
        self.axes.set_facecolor(COLORS["background"])

        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)

    def _on_press(self, event):
        if event.inaxes != self.axes or event.xdata is None:
            return
        if self._spacing_line is None:
            return
        x_line = float(self._spacing_line.get_xdata()[0])
        if abs(float(event.xdata) - x_line) <= max(0.001, x_line * 0.05):
            self._dragging_spacing = True

    def _on_release(self, _event):
        self._dragging_spacing = False

    def _on_motion(self, event):
        if not self._dragging_spacing:
            return
        if event.inaxes != self.axes or event.xdata is None:
            return
        new_spacing = max(0.0, float(event.xdata))
        if self._spacing_line is not None:
            self._spacing_line.set_xdata([new_spacing, new_spacing])
            self.canvas.draw_idle()
            self.min_spacing_changed.emit(new_spacing)

    def update_histogram(self, spacing_ms: np.ndarray, min_spacing: float = 0.1):
        """Update histogram with peak spacing data.

        Parameters
        ----------
        spacing_ms : np.ndarray
            Peak spacing values in milliseconds.
        min_spacing : float
            Minimum spacing gate value.
        """
        self.axes.clear()

        if len(spacing_ms) == 0:
            self.axes.text(
                0.5,
                0.5,
                "No data",
                ha="center",
                va="center",
                color=COLORS["text"],
                transform=self.axes.transAxes,
            )
        else:
            self.axes.hist(
                spacing_ms, bins=50, color=COLORS["PMT-1"], alpha=0.7, edgecolor="white"
            )
            self._spacing_line = self.axes.axvline(
                min_spacing,
                color=COLORS["threshold"],
                linewidth=2,
                linestyle="--",
                label=f"Min: {min_spacing:.3f} ms",
            )
            self.axes.legend(
                facecolor=COLORS["background"],
                edgecolor=COLORS["grid"],
                labelcolor=COLORS["text"],
            )

        self.axes.set_title("Peak Spacing", color=COLORS["text"], fontsize=10)
        self.axes.set_xlabel("Spacing (ms)", color=COLORS["text"])
        self.axes.set_ylabel("Count", color=COLORS["text"])
        self.axes.tick_params(colors=COLORS["text"])
        self.axes.spines["bottom"].set_color(COLORS["grid"])
        self.axes.spines["top"].set_color(COLORS["grid"])
        self.axes.spines["left"].set_color(COLORS["grid"])
        self.axes.spines["right"].set_color(COLORS["grid"])
        self.figure.subplots_adjust(left=0.14, right=0.98, top=0.88, bottom=0.24)

        self.canvas.draw()
