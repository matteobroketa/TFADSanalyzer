# TFADS Analyzer Completion Design (Peak Engine + UX Redesign)

Date: 2026-05-27
Status: Approved (architecture, detector spec, UX spec)
Scope: Version-bump redesign with best-practice detection as the default behavior

## 1. Context

The current TFADS analyzer has a functional trace analysis window, but peak detection confidence and analyst workflow are limited:

- Unclear operational confidence around area/height fidelity for diverse trace shapes.
- Limited insight into run-time performance and stage-level cost.
- Right-side viewer is cluttered and not optimized for high-volume interactive review.
- Settings are functionally complete but clunky for iterative analysis.

The objective is to bring the tool to a complete, production-grade analyst workflow by improving detector quality, speed transparency, and UI/UX.

## 2. Goals

- Replace legacy peak detection behavior with a best-practice detector pipeline.
- Expose richer per-peak and per-run quality metrics.
- Redesign analyst workflow UI for clarity, speed, and high-volume usability.
- Version-bump session and export schemas to support a cleaner data model.
- Ship a technical discrepancy document explaining differences from LabVIEW-compatible behavior and why the new method is better.

## 3. Non-Goals

- Backward compatibility for session/export schema.
- Maintaining strict legacy detector semantics as default.
- Hardware control changes (project remains analysis-focused).

## 4. Design Options Considered

1. Incremental in-place edits.
- Pros: fastest initial coding.
- Cons: preserves structural constraints and UI clutter.

2. Layered redesign (selected).
- Pros: strongest maintainability, cleaner model boundaries, better performance instrumentation.
- Cons: larger one-time refactor.

3. Plugin-architecture overhaul.
- Pros: maximum extensibility.
- Cons: excess complexity for current goals.

Selected approach: Option 2.

## 5. Target Architecture

### 5.1 New/updated modules

- `tfads/peaks/engine_v2.py`
- `tfads/analysis/model.py`
- `tfads/ui/main_window.py` (restructured controls + inspector docking)
- `tfads/viz/timeline.py` (LOD and marker improvements)
- `tfads/viz/scatter.py` (linked gating interactions)
- `tfads/api.py` (v2-oriented API and schema contract)
- `tfads/settings/session.py` (schema v2)

### 5.2 Responsibilities

- Detector engine v2: candidate detection, robust boundaries, feature extraction, rejection reasons.
- Analysis model: canonical state container for detector config, results, timings, QC summaries.
- UI layer: task-ordered controls, analysis inspector tabs, performant table/scatter synchronization.

## 6. Peak Detection v2 Specification

### 6.1 Core method

- Candidate peaks via `scipy.signal.find_peaks` with configurable:
  - `prominence`
  - `distance`
  - `height`
  - optional `threshold`

### 6.2 Preprocessing

Per channel, configurable and toggleable:

- Robust baseline subtraction:
  - rolling quantile or asymmetric least-squares baseline
- Noise floor estimation:
  - MAD-based estimator
- Optional denoise smoothing:
  - Savitzky-Golay

### 6.3 Boundary model

- Primary: `scipy.signal.peak_widths` at configurable `rel_height`.
- Fallback: hysteresis edge-walk using threshold up/low when width boundary confidence is weak.

### 6.4 Computed features

Per accepted peak:

- `peak_index`, `time_ms`
- `height_V`
- `width_ms`
- `area_Vms`
- `prominence_V`
- `left_base_idx`, `right_base_idx`
- `rise_time_ms`, `fall_time_ms`
- `asymmetry`
- `snr`

### 6.5 Rejections and QC

- Rejection reason taxonomy:
  - low prominence
  - clipped boundary
  - too narrow
  - too wide
  - low SNR
- Channel summary:
  - candidates, accepted, rejected by reason
- Run summary:
  - parameter echo and deterministic processing signature

### 6.6 Parallelism and speed visibility

- Parallel execution per channel.
- Warm-up stage and cache-friendly first run.
- Stage-level timings:
  - preprocess
  - candidate find
  - boundary compute
  - feature extraction
  - gating projection

## 7. UX/UI Redesign Specification

### 7.1 Left controls (task-ordered)

- Data and channel context
- Detection preset selector:
  - Sensitive
  - Balanced (default)
  - Conservative
- Advanced detection panel (collapsed by default)
- Threshold and baseline controls (advanced)
- Action buttons:
  - Analyze
  - Recompute Gates Only

### 7.2 Right side: Analysis Inspector tabs

- Overview
  - per-channel cards: detected/accepted, selected %, median width, median area, median SNR
- Gating
  - synchronized scatter views and gate presets
- Secondary/Derived
  - area/prominence/SNR exploration
- Peak Table
  - virtualized table, sortable/filterable, jump-to-peak interaction
- Performance
  - stage timing, throughput, memory estimate

### 7.3 Timeline upgrades

- Zoom-aware level-of-detail decimation tuning
- Marker density throttling using importance-aware sampling (prefer high prominence under crowding)
- Optional overlays:
  - baseline
  - detected boundaries

### 7.4 Feedback and guardrails

- Visible progress bar with stage text and ETA
- Post-run change summary versus prior run
- Inline warnings for suspicious settings (e.g., distance too small for given fs)

## 8. Versioning and Data Contracts

### 8.1 Session schema

- Bump session schema to v2.
- Replace minimal gate config with structured detector config, QC config, and inspector state.
- Explicitly store active preset + advanced overrides.

### 8.2 Export schema

- Bump export schema to v2.
- Add derived columns (prominence, SNR, rise/fall, asymmetry, rejection status/reason).
- Preserve reproducibility fields (detector preset, key thresholds, fs, processing version).

## 9. LabVIEW Difference Documentation Requirement

Create:

- `docs/labview-vs-best-practice-peaks.md`

Must include:

- exact behavior differences (candidate logic, boundary determination, filtering)
- known discrepancy classes and expected impact direction
- rationale for quality improvements (noise robustness, interpretability, reproducibility, analyst control)
- migration guidance for teams comparing historical results

## 10. Testing Strategy

### 10.1 Unit tests

- detector v2 behavior on synthetic traces with known truth
- boundary and area stability across waveform families
- rejection-reason correctness
- config validation and serialization

### 10.2 Integration tests

- end-to-end API tests using representative multi-channel fixtures
- session save/load v2 roundtrip
- export v2 schema verification

### 10.3 UI behavior tests (where practical)

- gate synchronization
- table-to-timeline jump
- performance tab population

### 10.4 Performance tests

- benchmark harness for throughput and memory
- explicit reporting in CI-friendly text output

## 11. Acceptance Criteria

- Detector v2 is default and stable across supported input formats.
- Right-side workflow is fully reorganized into the inspector tabs.
- Peak table remains responsive on large peak sets.
- Stage timings and throughput are visible in-app.
- Session/export v2 works end-to-end.
- LabVIEW difference document is delivered.
- Test suite passes with new detector + schema behavior.

## 12. Risks and Mitigations

- Risk: Feature-rich detector over-parameterization.
  - Mitigation: strong presets + advanced section collapsed by default.

- Risk: UI complexity growth.
  - Mitigation: tabbed inspector with strict information grouping.

- Risk: Performance regressions with richer features.
  - Mitigation: vectorized operations, per-stage profiling, decimation strategy.

## 13. Implementation Handoff

After this approved design, implementation proceeds via a detailed execution plan (TDD-first), then staged delivery:

1. Data model and detector v2 foundation.
2. API/session/export v2 contract updates.
3. UI inspector redesign and timeline improvements.
4. Performance instrumentation and optimization.
5. Documentation and discrepancy report completion.
