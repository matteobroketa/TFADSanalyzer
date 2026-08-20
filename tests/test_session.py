"""Tests for TFADS settings/session module."""

import json

import pytest

from tfads.settings.session import SessionManager


class TestSessionManager:
    """Test session persistence."""

    def test_new_session_defaults(self):
        """Test new session has correct defaults."""
        mgr = SessionManager()
        session = mgr.get_session()

        assert session["version"] == "2.0.0"
        assert session["data"]["fs"] == 10_000_000
        assert session["thresholds"]["thresh_up"] == 0.1
        assert session["thresholds"]["thresh_low"] == 0.09
        assert session["time_scale"] == 1.0
        assert session["channel_display"]["0"]["visible"] is True

    def test_set_data_info(self):
        """Test setting data information."""
        mgr = SessionManager()
        mgr.set_data_info("/path/to/file.csv", 10_000_000, {0: 0.5, 1: 0.6, 2: 0.7})

        session = mgr.get_session()
        assert session["data"]["filepath"] == "/path/to/file.csv"
        assert session["data"]["fs"] == 10_000_000
        assert session["data"]["gains"] == {0: 0.5, 1: 0.6, 2: 0.7}

    def test_set_thresholds(self):
        """Test setting thresholds."""
        mgr = SessionManager()
        mgr.set_thresholds(0.2, 0.15)

        session = mgr.get_session()
        assert session["thresholds"]["thresh_up"] == 0.2
        assert session["thresholds"]["thresh_low"] == 0.15

    def test_set_primary_gates(self):
        """Test setting primary gate limits."""
        mgr = SessionManager()
        mgr.set_primary_gates(0.1, 1.0, 0.5, 5.0)

        session = mgr.get_session()
        assert session["gating"]["primary"]["amp_min"] == 0.1
        assert session["gating"]["primary"]["amp_max"] == 1.0
        assert session["gating"]["primary"]["width_min"] == 0.5
        assert session["gating"]["primary"]["width_max"] == 5.0

    def test_set_secondary_gates(self):
        """Test setting secondary gate limits."""
        mgr = SessionManager()
        mgr.set_secondary_gates(True, 0.5, 10.0)

        session = mgr.get_session()
        assert session["gating"]["secondary"]["enabled"] is True
        assert session["gating"]["secondary"]["area_min"] == 0.5
        assert session["gating"]["secondary"]["area_max"] == 10.0

    def test_set_min_spacing(self):
        """Test setting minimum spacing."""
        mgr = SessionManager()
        mgr.set_min_spacing(0.5)

        session = mgr.get_session()
        assert session["min_spacing_ms"] == 0.5

    def test_set_time_gates(self):
        """Test setting inclusive timeline gates."""
        mgr = SessionManager()
        mgr.set_time_gates(True, [(3.0, 1.0), (4.5, 5.0)])

        session = mgr.get_session()
        assert session["time_gating"]["enabled"] is True
        assert session["time_gating"]["ranges"] == [[1.0, 3.0], [4.5, 5.0]]

    def test_set_time_scale(self):
        """Test setting timeline time-scale."""
        mgr = SessionManager()
        mgr.set_time_scale(12.5)
        assert mgr.get_session()["time_scale"] == 12.5

    def test_set_channel_display(self):
        """Test setting timeline display style per channel."""
        mgr = SessionManager()
        mgr.set_channel_display(
            {
                0: {"visible": False, "order": 3, "color": "#123456", "opacity": 0.35},
                1: {"visible": True, "order": 1, "color": "#abcdef", "opacity": 0.9},
            }
        )
        sess = mgr.get_session()
        assert sess["channel_display"]["0"]["visible"] is False
        assert sess["channel_display"]["0"]["order"] == 3
        assert sess["channel_display"]["0"]["color"] == "#123456"
        assert abs(sess["channel_display"]["0"]["opacity"] - 0.35) < 1e-12
        assert sess["channel_display"]["1"]["order"] == 1

    def test_save_load_json(self, tmp_path):
        """Test saving and loading JSON session."""
        mgr = SessionManager()
        mgr.set_data_info("/test/path.csv", 10_000_000)
        mgr.set_thresholds(0.3, 0.25)

        json_path = tmp_path / "session.json"
        mgr.save_json(json_path)

        # Verify file was written
        assert json_path.exists()

        # Load into new manager
        mgr2 = SessionManager()
        mgr2.load_json(json_path)

        session = mgr2.get_session()
        assert session["data"]["filepath"] == "/test/path.csv"
        assert session["thresholds"]["thresh_up"] == 0.3

    def test_load_json_backfills_time_gating(self, tmp_path):
        """Test loading old session files without time_gating key."""
        old_session = {
            "version": "1.0.0",
            "data": {
                "filepath": None,
                "fs": 10_000_000,
                "gains": {0: 1.0, 1: 1.0, 2: 1.0},
            },
            "thresholds": {"thresh_up": 0.1, "thresh_low": 0.09},
            "gating": {
                "primary": {
                    "amp_min": 0.0,
                    "amp_max": 50.0,
                    "width_min": 0.0,
                    "width_max": 50.0,
                },
                "secondary": {"enabled": False, "area_min": 0.0, "area_max": 50.0},
            },
            "min_spacing_ms": 0.1,
            "ui_state": {
                "timeline_zoom": 1.0,
                "timeline_pan_x": 0.0,
                "selected_pmt": 0,
            },
        }
        json_path = tmp_path / "old_session.json"
        with open(json_path, "w") as f:
            json.dump(old_session, f)

        mgr = SessionManager()
        mgr.load_json(json_path)
        loaded = mgr.get_session()
        assert loaded["version"] == "2.0.0"
        assert loaded["time_gating"]["enabled"] is False
        assert loaded["time_gating"]["ranges"] == []
        assert loaded["time_scale"] == 1.0
        assert loaded["detector"]["preset"] == "balanced"
        assert loaded["detector"]["advanced"] == {}
        assert loaded["channel_display"]["2"]["visible"] is True

    def test_load_json_malformed_detector_migrates_to_defaults(self, tmp_path):
        """Test malformed detector config is replaced with safe defaults."""
        malformed_session = {
            "version": "1.2.0",
            "data": {
                "filepath": None,
                "fs": 10_000_000,
                "gains": {0: 1.0, 1: 1.0, 2: 1.0},
            },
            "thresholds": {"thresh_up": 0.1, "thresh_low": 0.09},
            "gating": {
                "primary": {
                    "amp_min": 0.0,
                    "amp_max": 50.0,
                    "width_min": 0.0,
                    "width_max": 50.0,
                },
                "secondary": {"enabled": False, "area_min": 0.0, "area_max": 50.0},
            },
            "min_spacing_ms": 0.1,
            "detector": None,
            "ui_state": {
                "timeline_zoom": 1.0,
                "timeline_pan_x": 0.0,
                "selected_pmt": 0,
            },
        }
        json_path = tmp_path / "malformed_detector_session.json"
        with open(json_path, "w") as f:
            json.dump(malformed_session, f)

        mgr = SessionManager()
        mgr.load_json(json_path)
        loaded = mgr.get_session()
        assert loaded["version"] == "2.0.0"
        assert loaded["detector"] == {"preset": "balanced", "advanced": {}}

    def test_load_json_backfills_partial_nested_schema(self, tmp_path):
        """Partially populated sessions receive missing nested defaults."""
        json_path = tmp_path / "partial_session.json"
        with open(json_path, "w") as f:
            json.dump({"version": "2.0.0", "gating": {}}, f)

        mgr = SessionManager()
        mgr.load_json(json_path)
        loaded = mgr.get_session()

        assert loaded["gating"]["primary"]["amp_max"] == 50.0
        assert loaded["data"]["fs"] == 10_000_000
        assert loaded["channel_display"]["2"]["visible"] is True

    def test_load_json_preserves_newer_major_version(self, tmp_path):
        """Test schema migration does not rewrite newer major session version."""
        newer_session = {
            "version": "3.1.0",
            "data": {
                "filepath": None,
                "fs": 10_000_000,
                "gains": {0: 1.0, 1: 1.0, 2: 1.0},
            },
            "thresholds": {"thresh_up": 0.1, "thresh_low": 0.09},
            "gating": {
                "primary": {
                    "amp_min": 0.0,
                    "amp_max": 50.0,
                    "width_min": 0.0,
                    "width_max": 50.0,
                },
                "secondary": {"enabled": False, "area_min": 0.0, "area_max": 50.0},
            },
            "min_spacing_ms": 0.1,
            "ui_state": {
                "timeline_zoom": 1.0,
                "timeline_pan_x": 0.0,
                "selected_pmt": 0,
            },
        }
        json_path = tmp_path / "newer_session.json"
        with open(json_path, "w") as f:
            json.dump(newer_session, f)

        mgr = SessionManager()
        mgr.load_json(json_path)
        loaded = mgr.get_session()
        assert loaded["version"] == "3.1.0"
        assert loaded["detector"]["preset"] == "balanced"
        assert loaded["detector"]["advanced"] == {}

    def test_load_json_rejects_non_object_root(self, tmp_path):
        """Session JSON root must be an object/dict."""
        json_path = tmp_path / "bad_root.json"
        with open(json_path, "w") as f:
            json.dump([], f)

        mgr = SessionManager()
        with pytest.raises(ValueError, match="Session root must be an object"):
            mgr.load_json(json_path)

    def test_load_yaml_rejects_non_object_root(self, tmp_path):
        """Session YAML root must be an object/dict."""
        yaml_path = tmp_path / "bad_root.yml"
        with open(yaml_path, "w") as f:
            f.write("- item\n")

        mgr = SessionManager()
        with pytest.raises(ValueError, match="Session root must be an object"):
            mgr.load_yaml(yaml_path)

    def test_session_defaults_include_detector_preset(self):
        """Test v2 defaults include detector config block."""
        mgr = SessionManager()
        session = mgr.get_session()
        assert "detector" in session
        assert session["detector"]["preset"] == "balanced"

    def test_session_roundtrip_preserves_detector_preset(self, tmp_path):
        """Test save/load preserves detector preset values."""
        mgr = SessionManager()
        mgr.session["detector"]["preset"] = "conservative"
        out_path = tmp_path / "session_v2.json"
        mgr.save(out_path)

        mgr2 = SessionManager()
        mgr2.load(out_path)
        assert mgr2.session["detector"]["preset"] == "conservative"

    def test_save_creates_atomic_backup_of_previous_session(self, tmp_path):
        """Protect an existing session when a newer save replaces it."""
        out_path = tmp_path / "session.json"
        mgr = SessionManager()
        mgr.set_thresholds(0.2, 0.1)
        mgr.save(out_path)

        mgr.set_thresholds(0.4, 0.3)
        mgr.save(out_path)

        backup = out_path.with_suffix(".json.bak")
        assert backup.exists()
        backup_mgr = SessionManager()
        backup_mgr.load(backup)
        assert backup_mgr.session["thresholds"]["thresh_up"] == 0.2

    def test_save_load_yaml(self, tmp_path):
        """Test saving and loading YAML session."""
        mgr = SessionManager()
        mgr.set_data_info("/test/path.csv", 10_000_000)
        mgr.set_thresholds(0.3, 0.25)

        yaml_path = tmp_path / "session.yaml"
        mgr.save_yaml(yaml_path)

        assert yaml_path.exists()

        mgr2 = SessionManager()
        mgr2.load_yaml(yaml_path)

        session = mgr2.get_session()
        assert session["data"]["filepath"] == "/test/path.csv"

    def test_save_load_auto_format(self, tmp_path):
        """Test auto-detect format from extension."""
        mgr = SessionManager()
        mgr.set_thresholds(0.5, 0.4)

        # JSON
        json_path = tmp_path / "session.json"
        mgr.save(json_path)

        mgr2 = SessionManager()
        mgr2.load(json_path)
        assert mgr2.get_session()["thresholds"]["thresh_up"] == 0.5

        # YAML
        yaml_path = tmp_path / "session.yml"
        mgr.save(yaml_path)

        mgr3 = SessionManager()
        mgr3.load(yaml_path)
        assert mgr3.get_session()["thresholds"]["thresh_up"] == 0.5

    def test_reset_session(self):
        """Test resetting session to defaults."""
        mgr = SessionManager()
        mgr.set_thresholds(0.9, 0.8)
        mgr.set_time_gates(True, [(0.0, 1.0)])
        mgr.set_time_scale(4.0)
        mgr.reset()

        session = mgr.get_session()
        assert session["thresholds"]["thresh_up"] == 0.1
        assert session["thresholds"]["thresh_low"] == 0.09
        assert session["time_gating"]["enabled"] is False
        assert session["time_gating"]["ranges"] == []
        assert session["time_scale"] == 1.0
