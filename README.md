# TFADS-Analysis

TFADS-Analysis is a Python desktop application for TFADS peak analysis with a best-practice v2 detector and an interactive workflow for timeline inspection and gating.

## What It Does

- Loads multi-channel PMT traces from `csv`, `tsv`, `xls/xlsx`, `fcs`, `h5/hdf5`, `tdms`, and binary sources.
- Detects peaks with prominence + minimum spacing logic (`scipy.signal.find_peaks`) and robust boundary extraction.
- Computes v2 metrics: height, width, area, prominence, peak/base/boundary indices.
- Supports three PMT channels with independent trace display and shared analysis controls.
- Provides primary and secondary gating views.
- Adds inclusive time-window gating from the timeline.
- Supports timeline time scaling (`time_scale`) for datasets with known export timing bugs.
- Exports selected peaks to CSV/Excel with v2 reproducibility metadata columns.
- Saves/loads sessions (thresholds, gates, time-scale, display settings).

## Current UI Features

- Interactive timeline with pan/zoom
- Wheel zoom modes:
  - wheel = X zoom
  - Shift + wheel = Y zoom
  - Ctrl + Shift + wheel = X+Y zoom
- Manual and auto Y-axis range controls
- Channel display controls:
  - show/hide per channel
  - draw order
  - color picker
  - opacity
- Time-gate regions (inclusive) for downstream gating/export

## Installation

### Option 1: Local Development (recommended)

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Windows CMD:
```cmd
.venv\Scripts\activate.bat
pip install -e ".[dev]"
```

Linux/macOS:
```bash
source .venv/bin/activate
pip install -e ".[dev]"
```

### Option 2: Windows helper script

```cmd
setup.bat
```

## Run the App

```bash
tfads
```

or

```bash
python -m tfads.app
```

## Basic Usage

1. Open a data file.
2. Adjust detection settings (threshold/prominence proxy and minimum spacing).
3. Run analysis.
4. Draw/update gates in scatter plots.
5. Add timeline time gates if needed.
6. Export selected peaks.

## Programmatic API

```python
from tfads import load_data, detect_peaks, apply_gates, export_results

data = load_data("path/to/file.csv", fs=10_000_000)
peaks = detect_peaks(data["data"], data["fs"])
masks = apply_gates(peaks)
export_results(peaks, masks, fs=data["fs"], output_path="peaks.csv")
```

### v2 Export Schema

`export_results(...)` now writes a stable v2 table schema including:

- Core metrics: `height_V`, `width_ms`, `area_Vms`, `prominence_V`
- Indices: `peak_index`, `start_index`, `end_index`, `left_base_index`, `right_base_index`
- Selection + reproducibility: `selected`, `detector_preset`, `processing_version`

Legacy inputs (`amplitude`, `area`) are still accepted and mapped into v2 columns.

## Validation and Quality Checks

```bash
ruff check tfads tests
black --check tfads tests
pytest -q
python ci/validate_labview_match.py
```

Example-data parity report:

```bash
python ci/validate_example_match.py
```

## Build Windows Executable

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows_exe.ps1
```

Output:
- `dist/TFADS-Analysis.exe`

## Repository Hygiene Notes

- Large example datasets are intentionally not tracked in git (`/Example_data` is ignored).
- Local build/test artifacts are ignored (`dist/`, `build/`, caches, coverage files).
- Machine-local scratch/debug artifacts are ignored.

## Attribution and Citation

If this project supports your work, please cite:

1. The original TFADS LabVIEW pipeline authors (TFADS Team / original method authors).
2. This Python desktop implementation by **Matteo Broketa**.

Citation metadata is provided in [`CITATION.cff`](CITATION.cff).

## License

MIT. See [`LICENSE`](LICENSE).
