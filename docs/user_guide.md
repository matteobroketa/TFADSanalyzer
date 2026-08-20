# User Guide

## Installation

### Developer Install

```bash
git clone https://github.com/matteobroketa/TFADSanalyzer.git
cd TFADSanalyzer
pip install -e ".[dev]"
```

### Run the Application

```bash
tfads
```

Or:

```bash
python -m tfads.app
```

## Getting Started

### 1. Loading Data

- Click `File > Open` or use `Ctrl+Shift+O`
- Select a CSV/TSV, Excel, FCS, binary (.bin/.dat), HDF5 (.h5/.hdf5), or TDMS (.tdms) file
- The data will appear in the Timeline View
- The Overview tab reports sample shape, duration, finite-value coverage, and warnings for constant or non-finite channels.

### 2. Setting Detection Controls

- In the Controls Panel, adjust:
  - **Threshold Up (V)**: Prominence proxy used by the v2 detector
  - **Threshold Low (V)**: Legacy compatibility field (ignored in v2; deprecated)
- **Auto From Primary PMT**: Sets thresholds from channel statistics
- **Min Spacing (ms)**: Minimum distance between peaks
- **Detector Configuration**: Select Sensitive, Balanced, or Conservative and set width relative height.
- Or drag the orange threshold lines directly on the Timeline

### 2b. Timeline Y Axis

- Use **Timeline Y-Axis** controls in the left panel:
  - **Auto Y Range** to fit current data
  - **Y Min / Y Max** + **Apply Y Range** for manual limits
- Mouse wheel/drag also supports Y navigation in the timeline.

### 2c. Timeline Time Scale

- Use **Timeline Time-Scale** in the left panel to multiply displayed time when source timing is known to be incorrect.
- The timeline axis automatically switches to minutes when total displayed duration exceeds 60 seconds.

### 2d. Timeline Channel Display

- Use **Timeline Channel Display** to:
  - Toggle channel visibility
  - Change draw order
  - Change channel color
  - Set channel opacity

### 3. Running Analysis

- Click `Run Analysis` or press `Ctrl+R`
- Detected peaks will be marked on the Timeline
- Scatter plots will update with peak data
- Progress is reported per channel; use **Cancel Analysis** to stop safely between channels.
- If the app closes unexpectedly, use `File > Restore Last Autosave` to recover the last settings and source path.

### 4. Gating Peaks

- The Primary Gating panel shows Amplitude vs Width for each PMT channel
- Draw a gate with click-drag directly on a scatter panel
- Then drag the gate edges or center to adjust it
- Toggle Secondary Gating to filter by peak area
- Add inclusive timeline windows using **Add Time Gate**
- Drag time-gate handles directly on the timeline to refine windows

### 4b. Inspecting individual peaks

- Open the **Peak Table** tab to sort and review all detected peaks and their metrics.
- Selecting a row centers the timeline on that peak, shows a crosshair, and highlights the matching scatter point.

### 5. Exporting Results

- **Peaks to CSV**: `File > Export Peaks (CSV)` or `Ctrl+E`
- **Peaks to Excel**: `File > Export Peaks (Excel)` or `Ctrl+Shift+E`
- **Figures to PNG**: `File > Export Figures`
- **Session**: `File > Save Session` / `Load Session`

Session saves are written atomically; replacing an existing session retains a `.bak` copy.

Peak exports now use a stable v2 schema with reproducibility metadata:
- Core metrics: `height_V`, `width_ms`, `area_Vms`, `prominence_V`
- Index columns: `peak_index`, `start_index`, `end_index`, `left_base_index`, `right_base_index`
- Reproducibility columns: `detector_preset`, `processing_version`
- Selection state: `selected`

Legacy peak payloads are still accepted by the API and mapped into v2 columns.

## Data Formats

### CSV

Expected columns:
```
time,PMT-1,PMT-2,PMT-3
0.0,0.123,0.234,0.345
...
```

### Binary

- Raw int16 data, interleaved by channel
- Optional 64-byte header with metadata

### HDF5

- Dataset `/data` with shape (n_channels, n_samples)
- Attribute `/@fs` for sampling rate

### TDMS

- Native LabVIEW format
- Channels named "PMT-1", "PMT-2", "PMT-3"

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+Shift+O` | Open Data File |
| `Ctrl+O` | Load Session |
| `Ctrl+S` | Save Session |
| `Ctrl+E` | Export Peaks (CSV) |
| `Ctrl+Shift+E` | Export Peaks (Excel) |
| `Ctrl+R` | Run Analysis |
| Mouse Wheel | Zoom X |
| `Shift` + Mouse Wheel | Zoom Y |
| `Ctrl` + `Shift` + Mouse Wheel | Zoom X and Y |
| Click-Drag | Pan Timeline |

## Troubleshooting

### "No data" in scatter plots
- Run analysis first with `Ctrl+R`

### Slow performance with large files
- The timeline automatically downsamples for display
- Peak detection runs in a background thread

### Peaks not detected
- Check threshold values are below your signal amplitude
- Verify minimum spacing isn't too large
