# TFADS-Analysis Documentation

```{toctree}
:maxdepth: 2
:caption: Contents:

api
user_guide
```

## Overview

TFADS-Analysis is a pure-Python recreation of the LabVIEW TFADS signal-processing pipeline with an interactive timeline view.

### Features

- Exact 1:1 LabVIEW replication
- Interactive timeline view
- Three PMT channels
- Primary & secondary gating
- Session persistence
- Export capabilities

### Installation

```bash
pip install -e ".[dev]"
```

### Quick Start

```python
from tfads import load_data, detect_peaks, apply_gates, export_results

# Load data
data = load_data("path/to/data.csv", fs=10_000_000)

# Detect peaks
peaks = detect_peaks(data["data"], data["fs"])

# Apply gates
masks = apply_gates(peaks)

# Export results
export_results(peaks, masks, data["fs"], output_path="peaks.csv")
```
