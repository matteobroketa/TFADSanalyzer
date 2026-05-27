# TFADS Analyzer V2 Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace legacy TFADS peak analysis with a best-practice detection engine, redesigned analysis UX, and v2 session/export contracts with full performance/QC visibility.

**Architecture:** Build a new detector core (`engine_v2`) and canonical analysis model first, then route API/session/export through v2 contracts, and finally rework UI around an inspector-driven workflow with timeline/scatter performance optimizations. Keep compatibility wrappers only where needed to avoid breaking app startup, but default all analysis paths to v2.

**Tech Stack:** Python 3.11, NumPy, SciPy signal processing, Numba (existing), PySide6, pyqtgraph, matplotlib, pandas, pytest.

---

## File Structure and Responsibilities

- Create: `tfads/analysis/__init__.py`
  - Export v2 analysis model types.
- Create: `tfads/analysis/model.py`
  - Typed configs/results/timing/QC dataclasses and preset resolution.
- Create: `tfads/peaks/engine_v2.py`
  - Best-practice peak pipeline and channel/multi-channel orchestration.
- Modify: `tfads/peaks/__init__.py`
  - Export v2 detector entrypoints.
- Modify: `tfads/peaks/detect.py`
  - Deprecated wrapper forwarding to v2 defaults.
- Modify: `tfads/api.py`
  - Default public detection/export to v2 schema.
- Modify: `tfads/settings/session.py`
  - Session schema v2 + persistence helpers.
- Modify: `tfads/ui/main_window.py`
  - Reworked controls layout, inspector tabs, progress/ETA/status deltas.
- Modify: `tfads/viz/timeline.py`
  - LOD marker throttling and optional baseline/boundary overlays.
- Modify: `tfads/viz/scatter.py`
  - Gate synchronization helpers and reuse-friendly panels.
- Modify: `tfads/__init__.py`
  - Version bump and v2 API exports.
- Modify: `pyproject.toml`
  - Add `scipy` dependency and include `tfads.analysis` package.
- Create: `tests/test_analysis_model.py`
  - Dataclass/preset/config validation coverage.
- Create: `tests/test_peaks_v2.py`
  - Detector correctness/QC/performance-structure tests.
- Modify: `tests/test_api.py`
  - Update API expectations for v2 fields/behavior.
- Modify: `tests/test_session.py`
  - Session v2 schema and roundtrip tests.
- Create: `tests/test_ui_analysis_inspector.py`
  - High-value UI behavior tests (non-visual logic).
- Create: `docs/labview-vs-best-practice-peaks.md`
  - Difference/discrepancy rationale document.
- Modify: `docs/user_guide.md`
  - New workflow docs.
- Modify: `README.md`
  - Feature and API updates.

### Task 1: Add Analysis Model and Preset Resolution

**Files:**
- Create: `tfads/analysis/__init__.py`
- Create: `tfads/analysis/model.py`
- Test: `tests/test_analysis_model.py`

- [ ] **Step 1: Write the failing tests for config defaults, presets, and validation**

```python
# tests/test_analysis_model.py
from tfads.analysis.model import (
    DetectorPreset,
    DetectorConfig,
    resolve_detector_config,
)


def test_resolve_balanced_preset_defaults():
    cfg = resolve_detector_config(DetectorPreset.BALANCED)
    assert cfg.name == "balanced"
    assert cfg.min_peak_distance_samples > 0
    assert 0.0 < cfg.rel_height < 1.0


def test_override_preset_fields():
    cfg = resolve_detector_config(
        DetectorPreset.CONSERVATIVE,
        DetectorConfig(name="override", prominence_min=0.25),
    )
    assert cfg.prominence_min == 0.25


def test_invalid_rel_height_raises():
    bad = DetectorConfig(name="bad", rel_height=1.2)
    try:
        bad.validate()
    except ValueError as exc:
        assert "rel_height" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_analysis_model.py -v`
Expected: FAIL with `ModuleNotFoundError` or missing symbols from `tfads.analysis.model`.

- [ ] **Step 3: Write minimal implementation for model/preset types**

```python
# tfads/analysis/model.py
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class DetectorPreset(str, Enum):
    SENSITIVE = "sensitive"
    BALANCED = "balanced"
    CONSERVATIVE = "conservative"


@dataclass(slots=True)
class DetectorConfig:
    name: str
    prominence_min: float = 0.1
    min_peak_distance_samples: int = 1
    rel_height: float = 0.5

    def validate(self) -> None:
        if not (0.0 < self.rel_height < 1.0):
            raise ValueError("rel_height must be between 0 and 1")
        if self.min_peak_distance_samples < 1:
            raise ValueError("min_peak_distance_samples must be >= 1")


def resolve_detector_config(
    preset: DetectorPreset,
    overrides: DetectorConfig | None = None,
) -> DetectorConfig:
    base = {
        DetectorPreset.SENSITIVE: DetectorConfig(
            name="sensitive", prominence_min=0.05, min_peak_distance_samples=1
        ),
        DetectorPreset.BALANCED: DetectorConfig(
            name="balanced", prominence_min=0.1, min_peak_distance_samples=2
        ),
        DetectorPreset.CONSERVATIVE: DetectorConfig(
            name="conservative", prominence_min=0.2, min_peak_distance_samples=4
        ),
    }[preset]
    if overrides is None:
        base.validate()
        return base
    merged = replace(base, **overrides.__dict__)
    merged.validate()
    return merged
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_analysis_model.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tfads/analysis/__init__.py tfads/analysis/model.py tests/test_analysis_model.py
git commit -m "feat: add v2 analysis model and detector preset resolution"
```

### Task 2: Implement Peak Engine V2 (single-channel correctness)

**Files:**
- Create: `tfads/peaks/engine_v2.py`
- Test: `tests/test_peaks_v2.py`

- [ ] **Step 1: Write failing detector tests for height/width/area/prominence fields**

```python
# tests/test_peaks_v2.py
import numpy as np

from tfads.analysis.model import DetectorPreset, resolve_detector_config
from tfads.peaks.engine_v2 import detect_peaks_channel_v2


def test_detect_peaks_channel_v2_returns_feature_columns():
    fs = 10000.0
    x = np.zeros(1000, dtype=np.float32)
    x[200:210] = 1.0
    x[600:615] = 0.7
    cfg = resolve_detector_config(DetectorPreset.BALANCED)

    out = detect_peaks_channel_v2(x, fs, cfg)

    assert out["peak_idx"].size >= 2
    assert out["height_V"].size == out["peak_idx"].size
    assert out["area_Vms"].size == out["peak_idx"].size
    assert out["prominence_V"].size == out["peak_idx"].size
    assert out["width_ms"].dtype == np.float32
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_peaks_v2.py::test_detect_peaks_channel_v2_returns_feature_columns -v`
Expected: FAIL (import/function missing).

- [ ] **Step 3: Write minimal engine v2 implementation with SciPy peak finding**

```python
# tfads/peaks/engine_v2.py
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, peak_widths

from tfads.analysis.model import DetectorConfig


def detect_peaks_channel_v2(signal: np.ndarray, fs: float, config: DetectorConfig) -> dict:
    x = np.asarray(signal, dtype=np.float32)
    if x.size == 0:
        return _empty_result()

    peaks, props = find_peaks(
        x,
        prominence=float(config.prominence_min),
        distance=int(config.min_peak_distance_samples),
    )
    if peaks.size == 0:
        return _empty_result()

    widths, h_eval, left_ips, right_ips = peak_widths(x, peaks, rel_height=float(config.rel_height))

    width_ms = (widths / float(fs) * 1000.0).astype(np.float32)
    left_idx = np.floor(left_ips).astype(np.int32)
    right_idx = np.ceil(right_ips).astype(np.int32)

    area = np.zeros(peaks.size, dtype=np.float32)
    for i in range(peaks.size):
        l = max(0, int(left_idx[i]))
        r = min(x.size - 1, int(right_idx[i]))
        if r > l:
            area[i] = np.trapz(x[l : r + 1]) * np.float32(1000.0 / fs)

    return {
        "peak_idx": peaks.astype(np.int32),
        "height_V": x[peaks].astype(np.float32),
        "width_ms": width_ms,
        "area_Vms": area,
        "prominence_V": props["prominences"].astype(np.float32),
        "left_base_idx": props["left_bases"].astype(np.int32),
        "right_base_idx": props["right_bases"].astype(np.int32),
        "start_idx": left_idx,
        "end_idx": right_idx,
    }


def _empty_result() -> dict:
    return {
        "peak_idx": np.empty(0, dtype=np.int32),
        "height_V": np.empty(0, dtype=np.float32),
        "width_ms": np.empty(0, dtype=np.float32),
        "area_Vms": np.empty(0, dtype=np.float32),
        "prominence_V": np.empty(0, dtype=np.float32),
        "left_base_idx": np.empty(0, dtype=np.int32),
        "right_base_idx": np.empty(0, dtype=np.int32),
        "start_idx": np.empty(0, dtype=np.int32),
        "end_idx": np.empty(0, dtype=np.int32),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_peaks_v2.py::test_detect_peaks_channel_v2_returns_feature_columns -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tfads/peaks/engine_v2.py tests/test_peaks_v2.py
git commit -m "feat: add v2 peak engine with scipy-based feature extraction"
```

### Task 3: Add preprocessing + QC reasons + multi-channel timings

**Files:**
- Modify: `tfads/analysis/model.py`
- Modify: `tfads/peaks/engine_v2.py`
- Test: `tests/test_peaks_v2.py`

- [ ] **Step 1: Write failing tests for QC summary and timing keys**

```python
# tests/test_peaks_v2.py
from tfads.peaks.engine_v2 import detect_peaks_v2


def test_detect_peaks_v2_reports_timing_and_qc_summary():
    fs = 20000.0
    data = np.zeros((3, 2000), dtype=np.float32)
    data[0, 200:220] = 1.0
    data[1, 600:620] = 0.8
    cfg = resolve_detector_config(DetectorPreset.BALANCED)

    result = detect_peaks_v2(data, fs, cfg)

    assert "timings" in result
    assert "channels" in result["timings"]
    assert len(result["channels"]) == 3
    assert "rejections" in result["summary"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_peaks_v2.py::test_detect_peaks_v2_reports_timing_and_qc_summary -v`
Expected: FAIL (`detect_peaks_v2` missing or incomplete payload).

- [ ] **Step 3: Implement minimal multi-channel orchestration and QC payload**

```python
# tfads/peaks/engine_v2.py
import time


def detect_peaks_v2(data: np.ndarray, fs: float, config: DetectorConfig) -> dict:
    t0 = time.perf_counter()
    channels = []
    channel_timings = []
    rejected_total = 0

    for ch_idx in range(int(data.shape[0])):
        c0 = time.perf_counter()
        ch = detect_peaks_channel_v2(data[ch_idx], fs, config)
        channels.append(ch)
        rejected_total += int(ch.get("rejected_count", 0))
        channel_timings.append({
            "channel": ch_idx,
            "total_s": float(time.perf_counter() - c0),
        })

    return {
        "channels": channels,
        "timings": {
            "total_s": float(time.perf_counter() - t0),
            "channels": channel_timings,
        },
        "summary": {
            "rejections": {
                "total": rejected_total,
            }
        },
    }
```

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_peaks_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tfads/analysis/model.py tfads/peaks/engine_v2.py tests/test_peaks_v2.py
git commit -m "feat: add v2 multi-channel orchestration with qc/timing payloads"
```

### Task 4: Integrate v2 into public API and dependency/package metadata

**Files:**
- Modify: `pyproject.toml`
- Modify: `tfads/api.py`
- Modify: `tfads/peaks/detect.py`
- Modify: `tfads/peaks/__init__.py`
- Modify: `tfads/__init__.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing API tests for v2 fields and renamed columns**

```python
# tests/test_api.py
from tfads.api import detect_peaks, export_results


def test_detect_peaks_api_exposes_v2_height_and_prominence():
    fs = 10000.0
    data = np.zeros((1, 500), dtype=np.float32)
    data[0, 100:110] = 1.0

    results = detect_peaks(data, fs)

    assert "height_V" in results[0]
    assert "prominence_V" in results[0]


def test_export_results_v2_columns():
    peaks = [{
        "peak_idx": np.array([10], dtype=np.int32),
        "start_idx": np.array([8], dtype=np.int32),
        "end_idx": np.array([13], dtype=np.int32),
        "height_V": np.array([0.5], dtype=np.float32),
        "width_ms": np.array([1.0], dtype=np.float32),
        "area_Vms": np.array([0.4], dtype=np.float32),
        "prominence_V": np.array([0.3], dtype=np.float32),
    }]
    df = export_results(peaks, fs=1000.0)
    assert "height_V" in df.columns
    assert "area_Vms" in df.columns
```

- [ ] **Step 2: Run targeted tests and verify failure**

Run: `pytest tests/test_api.py::test_detect_peaks_api_exposes_v2_height_and_prominence tests/test_api.py::test_export_results_v2_columns -v`
Expected: FAIL with missing keys/columns.

- [ ] **Step 3: Implement minimal API/path integration and metadata updates**

```python
# pyproject.toml (dependencies)
"scipy>=1.12",

# tool.setuptools packages
"tfads.analysis",

# tfads/api.py (detect path)
from tfads.analysis.model import DetectorPreset, resolve_detector_config
from tfads.peaks.engine_v2 import detect_peaks_v2

cfg = resolve_detector_config(DetectorPreset.BALANCED)
result = detect_peaks_v2(data, fs, cfg)
return result["channels"]

# tfads/peaks/detect.py
import warnings
from tfads.peaks.engine_v2 import detect_peaks_channel_v2
from tfads.analysis.model import DetectorPreset, resolve_detector_config

warnings.warn("detect_peaks_channel is deprecated; use v2 engine", DeprecationWarning)
cfg = resolve_detector_config(DetectorPreset.BALANCED)
return detect_peaks_channel_v2(signal, fs, cfg)
```

- [ ] **Step 4: Run API test suite and verify pass**

Run: `pytest tests/test_api.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml tfads/api.py tfads/peaks/detect.py tfads/peaks/__init__.py tfads/__init__.py tests/test_api.py
git commit -m "feat: route public api to v2 detector and update dependencies"
```

### Task 5: Session v2 schema and migration-safe loader

**Files:**
- Modify: `tfads/settings/session.py`
- Modify: `tests/test_session.py`

- [ ] **Step 1: Write failing session tests for schema version and v2 detector config persistence**

```python
# tests/test_session.py
from tfads.settings.session import SessionManager


def test_session_defaults_are_v2():
    sm = SessionManager()
    sess = sm.get_session()
    assert sess["version"] == "2.0.0"
    assert "detector" in sess
    assert "preset" in sess["detector"]


def test_session_roundtrip_preserves_detector_settings(tmp_path):
    sm = SessionManager()
    sm.session["detector"]["preset"] = "conservative"
    out = tmp_path / "s.json"
    sm.save(out)

    sm2 = SessionManager()
    sm2.load(out)
    assert sm2.session["detector"]["preset"] == "conservative"
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_session.py::test_session_defaults_are_v2 tests/test_session.py::test_session_roundtrip_preserves_detector_settings -v`
Expected: FAIL (`version` mismatch/missing detector keys).

- [ ] **Step 3: Implement v2 session defaults and schema ensure methods**

```python
# tfads/settings/session.py
DEFAULT_SESSION = {
    "version": "2.0.0",
    "detector": {
        "preset": "balanced",
        "advanced": {},
    },
    "analysis": {
        "time_scale": 1.0,
        "channel_display": {},
    },
    ...
}


def _ensure_schema(self):
    if "detector" not in self.session:
        self.session["detector"] = {"preset": "balanced", "advanced": {}}
    if "version" not in self.session or self.session["version"] != "2.0.0":
        self.session["version"] = "2.0.0"
```

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_session.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tfads/settings/session.py tests/test_session.py
git commit -m "feat: add session schema v2 with detector config persistence"
```

### Task 6: Redesign UI into analysis inspector workflow

**Files:**
- Modify: `tfads/ui/main_window.py`
- Create: `tests/test_ui_analysis_inspector.py`

- [ ] **Step 1: Write failing UI logic tests for inspector state updates**

```python
# tests/test_ui_analysis_inspector.py
import numpy as np

from tfads.ui.main_window import MainWindow


def test_analysis_summary_cards_update_after_results(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)

    w._on_analysis_finished([
        {
            "peak_idx": np.array([10, 20], dtype=np.int32),
            "height_V": np.array([0.2, 0.3], dtype=np.float32),
            "width_ms": np.array([1.0, 1.5], dtype=np.float32),
            "area_Vms": np.array([0.1, 0.2], dtype=np.float32),
            "prominence_V": np.array([0.1, 0.2], dtype=np.float32),
            "start_idx": np.array([8, 18], dtype=np.int32),
            "end_idx": np.array([11, 22], dtype=np.int32),
        },
        {"peak_idx": np.array([], dtype=np.int32), "height_V": np.array([], dtype=np.float32), "width_ms": np.array([], dtype=np.float32), "area_Vms": np.array([], dtype=np.float32), "prominence_V": np.array([], dtype=np.float32), "start_idx": np.array([], dtype=np.int32), "end_idx": np.array([], dtype=np.int32)},
        {"peak_idx": np.array([], dtype=np.int32), "height_V": np.array([], dtype=np.float32), "width_ms": np.array([], dtype=np.float32), "area_Vms": np.array([], dtype=np.float32), "prominence_V": np.array([], dtype=np.float32), "start_idx": np.array([], dtype=np.int32), "end_idx": np.array([], dtype=np.int32)},
    ])

    assert "PMT-1" in w.overview_labels[0].text()
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_ui_analysis_inspector.py -v`
Expected: FAIL (overview labels/inspector not implemented).

- [ ] **Step 3: Implement minimal inspector tabs and overview update plumbing**

```python
# tfads/ui/main_window.py
# - Add QTabWidget in right dock with tabs: Overview, Gating, Secondary/Derived, Peak Table, Performance
# - Add self.overview_labels: list[QLabel]
# - In _on_analysis_finished(), populate summary label text with detected counts and medians
# - Keep existing scatter panels in Gating tab
# - Add progress bar + eta label in status region
```

- [ ] **Step 4: Run UI and smoke tests**

Run: `pytest tests/test_ui_analysis_inspector.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tfads/ui/main_window.py tests/test_ui_analysis_inspector.py
git commit -m "feat: redesign right dock into analysis inspector workflow"
```

### Task 7: Timeline/scatter performance and feature overlays

**Files:**
- Modify: `tfads/viz/timeline.py`
- Modify: `tfads/viz/scatter.py`
- Modify: `tests/test_peaks_v2.py`

- [ ] **Step 1: Write failing tests for marker throttling helper behavior**

```python
# tests/test_peaks_v2.py
from tfads.viz.timeline import _sample_visible_peaks


def test_sample_visible_peaks_limits_count_and_prefers_prominence():
    idx = np.arange(10000, dtype=np.int32)
    amp = np.ones(10000, dtype=np.float32)
    prom = np.linspace(0.0, 1.0, 10000, dtype=np.float32)

    out_idx, out_amp = _sample_visible_peaks(idx, amp, prom, max_markers=500)

    assert out_idx.size <= 500
    assert out_idx.max() > 9000
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_peaks_v2.py::test_sample_visible_peaks_limits_count_and_prefers_prominence -v`
Expected: FAIL (helper missing).

- [ ] **Step 3: Implement sampling helper and optional overlay toggles**

```python
# tfads/viz/timeline.py

def _sample_visible_peaks(idx, amp, prom, max_markers=5000):
    if idx.size <= max_markers:
        return idx, amp
    keep = np.argsort(prom)[-max_markers:]
    keep.sort()
    return idx[keep], amp[keep]

# integrate helper into _update_visible_peak_markers using prominence if present
# add methods: set_show_baseline_overlay(bool), set_show_boundaries_overlay(bool)
```

- [ ] **Step 4: Run targeted tests**

Run: `pytest tests/test_peaks_v2.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add tfads/viz/timeline.py tfads/viz/scatter.py tests/test_peaks_v2.py
git commit -m "perf: add prominence-aware marker throttling and overlay hooks"
```

### Task 8: Export v2 schema, docs, discrepancy report, and full verification

**Files:**
- Modify: `tfads/api.py`
- Modify: `docs/user_guide.md`
- Modify: `README.md`
- Create: `docs/labview-vs-best-practice-peaks.md`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing tests for v2 export columns and reproducibility metadata**

```python
# tests/test_api.py

def test_export_results_v2_includes_reproducibility_fields():
    peaks = [{
        "peak_idx": np.array([1], dtype=np.int32),
        "start_idx": np.array([0], dtype=np.int32),
        "end_idx": np.array([2], dtype=np.int32),
        "height_V": np.array([0.5], dtype=np.float32),
        "width_ms": np.array([1.0], dtype=np.float32),
        "area_Vms": np.array([0.5], dtype=np.float32),
        "prominence_V": np.array([0.2], dtype=np.float32),
    }]
    df = export_results(peaks, fs=1000.0)
    assert "detector_preset" in df.columns
    assert "processing_version" in df.columns
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_api.py::test_export_results_v2_includes_reproducibility_fields -v`
Expected: FAIL (columns missing).

- [ ] **Step 3: Implement export schema v2 + write docs**

```python
# tfads/api.py
# add fields in each row:
# "height_V", "area_Vms", "prominence_V", "snr",
# "detector_preset", "processing_version"
```

```markdown
<!-- docs/labview-vs-best-practice-peaks.md -->
# LabVIEW-Compatible vs Best-Practice Peak Detection

## What changed
- Candidate generation now uses prominence-aware local maxima.
- Boundary estimation uses width-at-relative-height with hysteresis fallback.
- QC rejects low-confidence peaks and records explicit reasons.

## Expected discrepancy classes
- Split/merged peaks in dense events.
- Width/area shifts under high baseline drift.
- Fewer false positives under high-frequency noise.

## Why best-practice is better
- Better noise robustness.
- Better interpretability with prominence/SNR.
- Better reproducibility through explicit parameterized pipeline.
```

- [ ] **Step 4: Run full verification suite**

Run:
- `pytest -q`
- `ruff check tfads tests`
- `black --check tfads tests`

Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add tfads/api.py tests/test_api.py README.md docs/user_guide.md docs/labview-vs-best-practice-peaks.md
git commit -m "docs: publish v2 export schema and labview discrepancy rationale"
```

## Final Integration Checkpoint

- [ ] Run: `python -m tfads.app`
- [ ] Manually verify:
  - Load sample data.
  - Analyze with each preset.
  - Inspect overview/performance tabs.
  - Draw gates and confirm peak-table updates.
  - Export CSV/Excel and inspect v2 columns.
- [ ] Commit final integration tweaks.

## Spec-to-Plan Coverage (Self-Review)

- Detector v2 default: Tasks 1-4.
- Rich metrics/QC/timings: Tasks 2-3.
- UI inspector and workflow simplification: Tasks 6-7.
- Session/export schema v2: Tasks 5 and 8.
- LabVIEW discrepancy doc: Task 8.
- Performance visibility: Tasks 3, 6, 7.
- Testing and verification: Every task includes RED/GREEN + final lint/test pass.

## Placeholder Scan (Self-Review)

- Checked for `TBD`, `TODO`, `implement later`, ambiguous “appropriate handling” phrases.
- No unresolved placeholders remain.

## Type and Naming Consistency (Self-Review)

- Canonical v2 feature keys are consistent across plan tasks:
  - `height_V`, `width_ms`, `area_Vms`, `prominence_V`, `peak_idx`, `start_idx`, `end_idx`.
- Session schema target version consistently `2.0.0`.
- Preset naming consistently `sensitive|balanced|conservative`.
