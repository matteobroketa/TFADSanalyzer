## TFADS‑Analysis Desktop Application – Architecture & Implementation Plan  
*(Pure‑analysis version – no hardware control, sorting, counting or recording)*  

---  

### 1. Goal Statement
- **Exact 1:1 recreation** of the LabVIEW TFADS signal‑processing pipeline (peak detection, amplitude, width, area, spacing, gating).  
- **Add** an interactive “timeline” view of the live voltage trace (zoom, pan, cursor‑driven threshold/gate editing).  
- Preserve every original *gate* UI element, colour‑coding, and default values so results are numerically identical to the LabVIEW version.  

---  

## 2. High‑Level Functional Requirements  

| ID | Requirement | Description |
|----|-------------|-------------|
| F‑001 | **Data Import** | Load raw voltage traces (binary, CSV, HDF5) exported from the LabVIEW TFADS acquisition module. |
| F‑002 | **Peak Detection** | Replicate LabVIEW’s “Peak Finder” algorithm (threshold crossing, minimum spacing, width & area calculation). |
| F‑003 | **Channel Separation** | Support three PMT channels (PMT‑1, PMT‑2, PMT‑3) with independent processing pipelines. |
| F‑004 | **Gating UI** | Primary gating (amplitude & width per channel, minimum peak spacing) + optional secondary gating (peak area). |
| F‑005 | **Visualization** | Four static scatter plots (same layout as LabVIEW) and a *timeline* view of the raw trace with draggable cursors. |
| F‑006 | **Parameter Persistence** | Save / load analysis sessions (gate positions, gain settings, metadata) in a single JSON/YAML file. |
| F‑007 | **Export** | Export detected‑peak tables & scatter data to CSV/Excel, and export figures to PNG/SVG. |
| F‑008 | **Exact Numeric Matching** | All derived metrics must match LabVIEW output to within machine‑precision (single‑float) for the same input file. |
| F‑009 | **Cross‑Platform Desktop** | Windows 10+ (primary target) – optional Mac/Linux builds in the future. |
| F‑010 | **Extensible Plugin/API** | Provide a Python API for downstream custom analyses (e.g., clustering). |

---  

## 3. Non‑Functional Requirements  

| ID | Requirement | Target |
|----|-------------|--------|
| NF‑001 | **Performance** | Process 10 s of 10 MHz multi‑channel data (< 2 s on a typical i7‑9700F). |
| NF‑002 | **Memory** | ≤ 2 GB peak RAM for 60 s of raw data. |
| NF‑003 | **Determinism** | No randomised steps; results reproducible across runs & machines. |
| NF‑004 | **UI Responsiveness** | ≥ 30 fps during timeline navigation (zoom/pan). |
| NF‑005 | **Maintainability** | Modular code base, ≥ 80 % unit‑test coverage. |
| NF‑006 | **Licensing** | All dependencies MIT/BSD‑compatible; no LabVIEW runtime required. |
| NF‑007 | **Documentation** | Auto‑generated API docs + user manual. |

---  

## 4. System Architecture  

```
+---------------------------------------------------------------+
|                       Desktop Application                      |
|  +----------------+   +----------------+   +---------------+ |
|  |  UI Layer      |   |  Core Engine   |   |  Persistence  | |
|  | (Qt / PySide)  |   | (Python)       |   | (JSON/YAML)   | |
|  +----------------+   +----------------+   +---------------+ |
|         |                     |                     |       |
|   +-----------+        +------------+        +-------------+|
|   | Timeline  |<------>| PeakProc   |<------>| FileIO      ||
|   | View      |        | (Numba)    |        | (pandas)    ||
|   +-----------+        +------------+        +-------------+|
|         |                     |                     |       |
|   +-----------+        +------------+        +-------------+|
|   | Scatter   |<------>| Gating      |<------| SettingsMgr ||
|   | Plots     |        | (pure‑Python) |    | (pyyaml)     ||
|   +-----------+        +------------+        +-------------+|
+---------------------------------------------------------------+
```

### 4.1 Module Overview  

| Module | Language / Tech | Core responsibilities |
|--------|----------------|------------------------|
| **UI Layer** | Python 3.11 + Qt6 (PySide6) | Main window, docking layout, timeline canvas (QtGraph), scatter plots (Matplotlib/QtAgg). |
| **FileIO** | pandas, h5py | Load raw traces (CSV, binary, HDF5); apply scaling factors; write CSV exports. |
| **PeakProc** | Numba‑JIT compiled functions (or Cython) | Fast peak detection, width & area integration, spacing enforcement – deterministic to LabVIEW. |
| **Gating** | pure‑Python | Store gate limits, evaluate each peak, produce “selected” mask. |
| **SettingsMgr** | pyyaml / json | Save/load session files, hold PMT gain values (for display only). |
| **Visualization** | QtGraph for timeline, Matplotlib for static scatter windows | Synchronise cursors ↔ gating values, update on‑the‑fly. |
| **API** | expose `tfads.analysis` package | Functions: `load_data()`, `detect_peaks()`, `apply_gates()`, `export_results()`. |

---  

## 5. Signal‑Processing Replication Details  

> **Goal:** Identical numerical output to LabVIEW “TFADS_LabVIEW_Application_2022” for a given raw trace.  

### 5.1 Raw Data Format  

| Channel | LabVIEW datatype | Export format (expected) |
|---------|-----------------|--------------------------|
| PMT‑1   | 16‑bit signed integer | `int16` binary or CSV column |
| PMT‑2   | 16‑bit signed integer | same |
| PMT‑3   | 16‑bit signed integer | same |
| Sampling rate | 10 MHz (default) | stored in metadata header (`fs`) |

**Action:** In `FileIO.load_data()` parse the header (if present) or require the user to specify sampling frequency (`fs`). Store data in `np.ndarray` shape `(n_channels, n_samples)` of `float32` (apply optional gain scaling if user provides PMT gain values).  

### 5.2 Peak Definition (LabVIEW)

LabVIEW TFADS uses the following rules (derived from the original publication and source VI):

1. **Threshold crossing** – a peak is detected when the signal rises **above** a user‑defined threshold (`T_up`) and subsequently falls **below** `T_low` (normally `T_low = T_up - hysteresis`).  
2. **Minimum peak spacing** – two peaks must be separated by at least `Δt_min` (user‑defined in ms).  
3. **Peak amplitude** – maximum voltage between the two threshold crossings.  
4. **Peak width** – time (ms) from the first crossing of `T_up` to the last crossing of `T_low`.  
5. **Peak area** – trapezoidal integration of the signal between the same start/end points.  

All calculations are performed in **sample units** then converted to **milliseconds** via `t_ms = samples / fs * 1000`.  

### 5.3 Exact Algorithm (Numba pseudo‑code)

```python
import numpy as np
from numba import njit

@njit
def detect_peaks(signal, fs, thresh_up, thresh_low, min_spacing_ms):
    """
    Returns arrays:
        peaks_idx   – index of peak maximum
        amp        – amplitude (V)
        width_ms   – width (ms)
        area       – area (V·ms)
        start_idx  – start sample (threshold up crossing)
        end_idx    – end sample (threshold low crossing)
    """
    min_spacing = int(min_spacing_ms * fs / 1000)
    n = signal.shape[0]

    peaks = []
    i = 0
    last_peak = -min_spacing

    while i < n:
        # find rising edge above thresh_up
        if signal[i] > thresh_up:
            start = i
            # find falling edge below thresh_low
            while i < n and signal[i] > thresh_low:
                i += 1
            end = i - 1

            # enforce spacing
            if start - last_peak < min_spacing:
                # skip this peak – too close
                continue

            # locate maximum within [start, end]
            max_idx = start
            max_val = signal[start]
            for j in range(start, end + 1):
                if signal[j] > max_val:
                    max_val = signal[j]
                    max_idx = j

            # width in ms
            width = (end - start) / fs * 1000.0

            # area using trapezoidal rule
            area = 0.0
            for j in range(start, end):
                area += 0.5 * (signal[j] + signal[j + 1]) / fs * 1000.0

            peaks.append((max_idx, max_val, width, area,
                         start, end))
            last_peak = start
        else:
            i += 1

    # unpack to separate arrays
    if len(peaks) == 0:
        return (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))

    idx, amp, w, a, s, e = zip(*peaks)
    return (np.array(idx, dtype=np.int32),
            np.array(amp, dtype=np.float32),
            np.array(w, dtype=np.float32),
            np.array(a, dtype=np.float32),
            np.array(s, dtype=np.int32),
            np.array(e, dtype=np.int32))
```

**Key points to retain LabVIEW fidelity**  

| LabVIEW behaviour | Implementation note |
|------------------|----------------------|
| Floating‑point rounding to **single precision** before any comparison | Cast thresholds & signal to `np.float32` early. |
| **Hysteresis** (different low vs high threshold) – LabVIEW default: low = up – 0.01 V | Expose low‑threshold as derived value; allow user override. |
| **Peak spacing** is enforced **after** a peak is identified (not before). | `last_peak` stores the *start* index of the previously accepted peak. |
| **Peak area** computed in ***voltage‑millisecond*** units (V·ms) | Multiply by `1000 / fs` during integration. |
| **Zero‑padding** when a peak touches the start/end of the trace – LabVIEW discards incomplete peaks. | Skip any peak where start==0 or end==n‑1. |
| **Gating cursors** are stored as **(x,y)** points on the scatter plots; the *x* coordinate is the **gate value** (amplitude, width, area) and *y* is the **channel index** (only used for UI). | UI module maps cursor positions directly to numeric limits used by the `Gating` module. |

### 5.4 Validation Procedure  

1. Run LabVIEW TFADS on a known RAW file → export **Peak Table** (`peak_amplitude`, `peak_width`, `peak_area`, `peak_time`).  
2. Run the Python implementation on the *exact same* file, using the same threshold and spacing values.  
3. Compare each column with `np.allclose(..., atol=1e-6)` (single‑precision tolerance).  
4. Any deviation > 1 LSB triggers a review of the corresponding step (e.g., rounding order).  

---  

## 6. UI / UX Specification  

### 6.1 Layout Overview (Qt **Dockable** architecture)

| Dock | Content | Size (default) | Notes |
|------|---------|----------------|-------|
| **Live Timeline** (center) | Interactive waveform canvas (all 3 channels stacked, shared time axis). | 60 % of window height | Zoom (mouse wheel) + pan (drag). Cursors for thresholds & spacing. |
| **Primary Gating** (right‑top) | 4 scatter plots: PMT‑1 amplitude vs width, PMT‑2 amplitude vs width, PMT‑3 amplitude vs width, **Peak Spacing** histogram. | 30 % width, 50 % height | Each plot has two draggable rectangular cursors (lower/upper gate). |
| **Secondary Gating** (right‑bottom) | 1 scatter plot: **Peak Area** (selected PMT) vs amplitude. Toggle button to show/hide. | 30 % width, 30 % height | Same cursor style. |
| **Controls Panel** (left) | *PMT Gains* (spinbox 0.25‑0.60 V), *Primary PMT selector*, *Threshold values* (up & low), *Min Spacing* (ms). | 10 % width | Values are displayed but not sent to hardware (analysis‑only). |
| **Export / Session** (bottom) | Buttons: **Save Session**, **Load Session**, **Export Peaks (CSV)**, **Export Figures**, **Copy Stats**. | Full width, 5 % height | Keyboard shortcuts: `Ctrl+S`, `Ctrl+O`, `Ctrl+E`. |

### 6.2 Interactive Timeline Details  

| Feature | Interaction |
|---------|--------------|
| **Zoom** | Mouse wheel → exponential scaling centered on cursor position. |
| **Pan** | Click‑drag on empty background. |
| **Threshold cursors** | Two horizontal lines per channel (up & low). Drag to adjust; values displayed in **Controls Panel** in real time. |
| **Peak spacing cursor** | Vertical line on the **Peak Spacing** histogram; dragging adjusts `Δt_min`. |
| **Peak hover tooltip** | Hovering over a detected peak shows **(time, amp, width, area)**. |
| **Selection box** | Click‑drag to create a time window → temporary “zoom to selection”. |
| **Sync** | When a gate is moved on a scatter plot, the corresponding numeric limits update the timeline cursors instantly. |

### 6.3 Gating UI Behavior  

- **Lower gate** defaults to `(0, 0)`.  
- **Upper gate** defaults to `(50, 50)` (as described in the ReadMe).  
- Cursor movement is **clamped** to the data range; crossing one another swaps limits automatically (prevents inverted gates).  
- **Enable/disable** secondary gating via a toggle button; when disabled the area plot and its cursors are hidden.  

### 6.4 Colour Scheme (replicates LabVIEW)

| Element | Colour |
|--------|--------|
| PMT‑1 trace / scatter points | **Blue** (`#1f77b4`) |
| PMT‑2 trace / scatter points | **Green** (`#2ca02c`) |
| PMT‑3 trace / scatter points | **Red** (`#d62728`) |
| Threshold cursors | **Orange** (`#ff7f0e`) |
| Selected peaks (highlight) | **Magenta** (`#e377c2`) |
| Background | Dark gray (`#2b2b2b`) with white text for readability. |

---  

## 7. Technology Stack  

| Layer | Recommended Tech | Rationale |
|-------|------------------|-----------|
| **Language** | Python 3.11 | Mature scientific ecosystem, easy cross‑platform packaging. |
| **GUI** | Qt6 via PySide6 (or PyQt6) | Native‑look, docking, high‑performance graphics (QtGraph). |
| **Plotting** | QtGraph for timeline (GPU‑accelerated), Matplotlib (QtAgg) for static scatter plots. | QtGraph handles > 10 M points smoothly; Matplotlib provides familiar figure export. |
| **Numerical** | NumPy 1.26, Numba 0.60 | Vectorised operations + JIT for deterministic, LabVIEW‑compatible speed. |
| **File I/O** | pandas for CSV, h5py for HDF5, custom binary parser for LabVIEW `.tdms` if needed (via `nptdms`). |
| **Packaging** | PyInstaller (Windows) → single‑exe installer; optional conda‑forge channel for developer install. |
| **Testing** | pytest, hypothesis (property‑based), coverage. |
| **Version control** | Git (GitHub/GitLab) with `main`/`dev` branches, GitHub Actions for CI (run unit tests on Windows & Linux). |
| **Documentation** | Sphinx + MyST‑Markdown → HTML + PDF. |

---  

## 8. Implementation Roadmap  

| Sprint | Duration | Deliverables |
|--------|----------|--------------|
| **Sprint 0 – Setup** | 1 wk | Repository, CI pipeline, coding standards (PEP8 + black). |
| **Sprint 1 – Data I/O** | 2 wks | `tfads.io` module: CSV, binary, HDF5 loaders; unit tests with synthetic data. |
| **Sprint 2 – Core Peak Detection** | 3 wks | `tfads.peaks` implementation (Numba); benchmark vs LabVIEW; validation suite; export of peak table. |
| **Sprint 3 – Gating Engine** | 2 wks | `tfads.gating` with primary & secondary gates; test against known gating scenarios. |
| **Sprint 4 – UI Skeleton** | 2 wks | Main window, docking layout, empty timeline canvas; basic menu & toolbar. |
| **Sprint 5 – Timeline View** | 3 wks | Interactive plot (QtGraph), threshold cursors, zoom/pan, tooltip. |
| **Sprint 6 – Scatter Plots & Gating UI** | 3 wks | Matplotlib scatter panels, draggable gate rectangles, sync with timeline. |
| **Sprint 7 – Session Persistence & Export** | 2 wks | JSON/YAML save‑load; CSV & PNG export; UI bindings. |
| **Sprint 8 – Validation & Performance Tuning** | 2 wks | Full‑pipeline comparison to LabVIEW on 5 benchmark files; profiling, Numba cache warm‑up. |
| **Sprint 9 – Polish & Documentation** | 2 wks | User manual, API docs, installer creation, final CI pass. |
| **Release** | – | Version `1.0.0` – “TFADS‑Analysis Desktop”. |

*Total effort ≈ 20 weeks (5 months) for a 2‑person team (Python dev + UI/UX specialist).*

---  

## 9. Testing & Validation Plan  

### 9.1 Unit Tests  
- **Signal import** – verify correct shape, dtype, scaling.  
- **Peak detection** – synthetic sine + spikes; compare against hand‑computed peaks.  
- **Gating** – random gate limits; ensure `apply_gates()` correctly classifies peaks.  

### 9.2 Integration Tests  
- Load a **real LabVIEW raw file** and run the full pipeline.  
- Compare generated **peak CSV** with the LabVIEW export (column‑wise `np.allclose`).  

### 9.3 Performance Benchmarks  
| Data size | Expected time (peak detection) |
|-----------|---------------------------------|
| 1 s @ 10 MHz (3 ch) | < 200 ms |
| 10 s @ 10 MHz | < 1.5 s |
| 60 s @ 10 MHz | < 8 s |

Use `timeit` in CI; fail if > 150 % of target.  

### 9.4 Regression Suite  
- Store 5 baseline sessions (raw + LabVIEW results).  
- Automated script `ci/validate_labview_match.py` runs on each commit.  

---  

## 10. UI/UX Mock‑ups (ASCII schematic)  

```
+---------------------------------------------------------------+
|  [File] [Edit] [View] [Help]                                 |
+---------------------------------------------------------------+
|  |-------------------|   |---------------------------|       |
|  |   Controls Panel  |   |       Timeline View       |       |
|  |   (gains, thresh |   |  (stacked PMT traces)     |       |
|  |    spacing)       |   |  <--- draggable cursors -->|       |
|  |-------------------|   |---------------------------|       |
|  | Primary Gating    |   | Secondary Gating (toggle) |       |
|  |  (4 scatter plots)|   |   (area vs amplitude)     |       |
|  |-------------------|   |---------------------------|       |
|  | Export / Session  |   |   Status Bar (messages)   |       |
+---------------------------------------------------------------+
```

---  

## 11. Risks & Mitigations  

| Risk | Impact | Mitigation |
|------|--------|-------------|
| **Algorithmic mismatch** – subtle LabVIEW rounding differences | Critical (numeric divergence) | Write deterministic NumPy/Numba code, enforce `float32` everywhere; create a **reference implementation** from LabVIEW source (exported .vi as plain text) to verify each step. |
| **Large data handling** – UI freezes on > 20 M points | High | Use QtGraph’s `setData(x, y, downsample=…)` and render only visible window; compute peaks in a background thread (QThread) and emit progress signals. |
| **Cross‑platform packaging** – missing DLLs for QtGraph | Medium | Use PyInstaller spec with explicit hiddenimports; test installers on clean Windows VM. |
| **User‑defined file formats** (custom binary) | Low | Provide a **plugin hook** in `tfads.io` where developers can register a custom loader. |

---  

## 12. Deliverables Checklist  

- ✅ Source repository with full CI/CD (GitHub Actions).  
- ✅ `tfads` Python package (core engine).  
- ✅ Executable installer (`TFADS-Analysis-Setup.exe`).  
- ✅ Comprehensive unit & integration tests (≥ 80 % coverage).  
- ✅ Validation report (lab‑to‑lab comparison on 5 datasets).  
- ✅ User manual (PDF) + quick‑start guide.  
- ✅ API documentation (Sphinx HTML).  

---  

**End of plan – ready for hand‑off to the development team.**