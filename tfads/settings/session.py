"""Session persistence manager for TFADS.

Saves/loads analysis sessions in JSON/YAML format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import yaml

# Default session structure
DEFAULT_SESSION = {
    "version": "2.0.0",
    "data": {
        "filepath": None,
        "fs": 10_000_000,
        "gains": {0: 1.0, 1: 1.0, 2: 1.0},
    },
    "thresholds": {
        "thresh_up": 0.1,
        "thresh_low": 0.09,
    },
    "gating": {
        "primary": {
            "amp_min": 0.0,
            "amp_max": 50.0,
            "width_min": 0.0,
            "width_max": 50.0,
        },
        "secondary": {
            "enabled": False,
            "area_min": 0.0,
            "area_max": 50.0,
        },
    },
    "min_spacing_ms": 0.1,
    "time_gating": {
        "enabled": False,
        "ranges": [],
    },
    "time_scale": 1.0,
    "detector": {
        "preset": "balanced",
        "advanced": {},
    },
    "channel_display": {
        "0": {"visible": True, "order": 1, "color": "#1f77b4", "opacity": 1.0},
        "1": {"visible": True, "order": 2, "color": "#2ca02c", "opacity": 1.0},
        "2": {"visible": True, "order": 3, "color": "#d62728", "opacity": 1.0},
    },
    "ui_state": {
        "timeline_zoom": 1.0,
        "timeline_pan_x": 0.0,
        "selected_pmt": 0,
    },
}


def _is_legacy_or_missing_version(version: object) -> bool:
    """Return True when version should be migrated to schema 2.0.0."""
    if version is None:
        return True
    if not isinstance(version, str):
        return True
    return version.startswith("1.")


class SessionManager:
    """Manages saving and loading of TFADS analysis sessions."""

    def __init__(self):
        self.session = self._new_session()

    def _new_session(self) -> dict:
        """Create a new session with default values."""
        import copy

        return copy.deepcopy(DEFAULT_SESSION)

    def _ensure_schema(self):
        """Fill in fields added in newer session versions."""
        if not isinstance(self.session, dict):
            raise ValueError("Session root must be an object")
        if _is_legacy_or_missing_version(self.session.get("version")):
            self.session["version"] = "2.0.0"
        if "time_gating" not in self.session:
            self.session["time_gating"] = {"enabled": False, "ranges": []}
        if "time_scale" not in self.session:
            self.session["time_scale"] = 1.0
        detector = self.session.get("detector")
        if not isinstance(detector, dict):
            self.session["detector"] = {"preset": "balanced", "advanced": {}}
        else:
            if "preset" not in detector:
                detector["preset"] = "balanced"
            if "advanced" not in detector:
                detector["advanced"] = {}
        if "channel_display" not in self.session:
            self.session["channel_display"] = {
                "0": {"visible": True, "order": 1, "color": "#1f77b4", "opacity": 1.0},
                "1": {"visible": True, "order": 2, "color": "#2ca02c", "opacity": 1.0},
                "2": {"visible": True, "order": 3, "color": "#d62728", "opacity": 1.0},
            }

    def set_data_info(self, filepath: str, fs: float, gains: Optional[dict] = None):
        """Set data file information."""
        self.session["data"]["filepath"] = filepath
        self.session["data"]["fs"] = fs
        if gains:
            self.session["data"]["gains"] = gains

    def set_thresholds(self, thresh_up: float, thresh_low: float):
        """Set detection thresholds."""
        self.session["thresholds"]["thresh_up"] = thresh_up
        self.session["thresholds"]["thresh_low"] = thresh_low

    def set_primary_gates(
        self, amp_min: float, amp_max: float, width_min: float, width_max: float
    ):
        """Set primary gate limits."""
        self.session["gating"]["primary"]["amp_min"] = amp_min
        self.session["gating"]["primary"]["amp_max"] = amp_max
        self.session["gating"]["primary"]["width_min"] = width_min
        self.session["gating"]["primary"]["width_max"] = width_max

    def set_secondary_gates(self, enabled: bool, area_min: float, area_max: float):
        """Set secondary gate limits."""
        self.session["gating"]["secondary"]["enabled"] = enabled
        self.session["gating"]["secondary"]["area_min"] = area_min
        self.session["gating"]["secondary"]["area_max"] = area_max

    def set_min_spacing(self, min_spacing_ms: float):
        """Set minimum peak spacing."""
        self.session["min_spacing_ms"] = min_spacing_ms

    def set_time_gates(self, enabled: bool, ranges: list[tuple[float, float]]):
        """Set inclusive timeline gating ranges in seconds."""
        normalized = []
        for start_s, end_s in ranges:
            start = float(min(start_s, end_s))
            end = float(max(start_s, end_s))
            normalized.append([start, end])
        self.session["time_gating"]["enabled"] = bool(enabled)
        self.session["time_gating"]["ranges"] = normalized

    def set_time_scale(self, time_scale: float):
        """Set timeline time multiplier."""
        self.session["time_scale"] = float(max(1e-12, time_scale))

    def set_channel_display(self, channel_display: dict[int, dict]):
        """Set per-channel timeline display settings."""
        serialized = {}
        for ch_idx, cfg in channel_display.items():
            serialized[str(int(ch_idx))] = {
                "visible": bool(cfg.get("visible", True)),
                "order": int(cfg.get("order", int(ch_idx) + 1)),
                "color": str(cfg.get("color", "#ffffff")),
                "opacity": float(cfg.get("opacity", 1.0)),
            }
        self.session["channel_display"] = serialized

    def set_detector(self, preset: str, advanced: Optional[dict] = None):
        """Set detector preset/advanced overrides for v2 analysis."""
        detector = self.session.get("detector")
        if not isinstance(detector, dict):
            detector = {"preset": "balanced", "advanced": {}}
        detector["preset"] = str(preset)
        detector["advanced"] = dict(advanced or {})
        self.session["detector"] = detector

    def set_ui_state(self, zoom: float, pan_x: float, selected_pmt: int):
        """Save UI state."""
        self.session["ui_state"]["timeline_zoom"] = zoom
        self.session["ui_state"]["timeline_pan_x"] = pan_x
        self.session["ui_state"]["selected_pmt"] = selected_pmt

    def save_json(self, filepath: str | Path):
        """Save session to JSON file."""
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            json.dump(self.session, f, indent=2)

    def load_json(self, filepath: str | Path):
        """Load session from JSON file."""
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            self.session = json.load(f)
        if not isinstance(self.session, dict):
            raise ValueError("Session root must be an object")
        self._ensure_schema()
        return self.session

    def save_yaml(self, filepath: str | Path):
        """Save session to YAML file."""
        filepath = Path(filepath)
        with open(filepath, "w") as f:
            yaml.dump(self.session, f, default_flow_style=False)

    def load_yaml(self, filepath: str | Path):
        """Load session from YAML file."""
        filepath = Path(filepath)
        with open(filepath, "r") as f:
            self.session = yaml.safe_load(f)
        if not isinstance(self.session, dict):
            raise ValueError("Session root must be an object")
        self._ensure_schema()
        return self.session

    def save(self, filepath: str | Path):
        """Save session (auto-detect format from extension)."""
        filepath = Path(filepath)
        if filepath.suffix.lower() in (".yaml", ".yml"):
            self.save_yaml(filepath)
        else:
            self.save_json(filepath)

    def load(self, filepath: str | Path):
        """Load session (auto-detect format from extension)."""
        filepath = Path(filepath)
        if filepath.suffix.lower() in (".yaml", ".yml"):
            return self.load_yaml(filepath)
        else:
            return self.load_json(filepath)

    def get_session(self) -> dict:
        """Get current session dict."""
        return self.session

    def reset(self):
        """Reset session to defaults."""
        self.session = self._new_session()
