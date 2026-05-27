# LabVIEW vs Best-Practice Peaks (v2)

## Behavior Differences

- **Detection core**
  - LabVIEW-style flow relies on dual-threshold hysteresis behavior.
  - TFADS v2 uses `scipy.signal.find_peaks` with prominence and minimum distance.
- **Peak boundaries**
  - LabVIEW-style boundaries are threshold-walk dependent.
  - TFADS v2 boundaries come from width/prominence geometry (`peak_widths`) with deterministic index outputs.
- **Metrics**
  - LabVIEW-style outputs are typically amplitude/width/area centric.
  - TFADS v2 exports height, width, area, prominence, and explicit base/boundary indices.
- **Reproducibility metadata**
  - TFADS v2 export includes `detector_preset` and `processing_version` per row.

## Discrepancy Classes and Impact Direction

- **Count discrepancies**
  - v2 may report fewer peaks in noisy plateaus because prominence rejects shallow local maxima.
  - v2 may report more valid peaks where hysteresis previously merged nearby events.
- **Height discrepancies**
  - Usually small; can increase/decrease if boundary handling previously shifted detected maxima.
- **Width/area discrepancies**
  - Often the largest shift: v2 geometric boundaries can narrow or widen integration windows versus threshold crossings.
  - Narrower boundaries tend to reduce area; wider boundaries tend to increase area.
- **Selection/gating discrepancies**
  - Any width/area shift can move events across gate edges, affecting selected fractions.

## Why Best Practice Is Better

- Uses widely validated scientific tooling (`SciPy`) instead of ad-hoc threshold-only heuristics.
- Provides stronger noise robustness through prominence semantics.
- Produces richer and more explicit per-peak provenance (bases/boundaries + reproducibility columns).
- Improves long-term maintainability: deterministic, testable, and easier to benchmark.

## Migration Guidance

1. Rebaseline acceptance metrics on a representative historical dataset before switching operational thresholds.
2. Start with the `balanced` preset, then retune `thresh_up` and `min_spacing_ms` to match target sensitivity.
3. Update downstream scripts to consume v2 columns:
   - `height_V`, `area_Vms`, `prominence_V`
   - `left_base_index`, `right_base_index`, `start_index`, `end_index`
   - `detector_preset`, `processing_version`
4. Keep legacy compatibility temporarily (`amplitude`/`area` inputs still map), but migrate analytics to v2 names.
5. For discrepancy reviews, compare distributions (count, width, area, selected fraction) instead of one-to-one peak IDs only.
