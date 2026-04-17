"""FCS file loader for TFADS data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from tfads.io.csv_loader import _derive_fs_from_time, _extract_channels_from_df


def load_fcs(filepath: Path) -> tuple[np.ndarray, Optional[float]]:
    """Load raw voltage traces from an FCS file.

    Parameters
    ----------
    filepath : Path
        Path to the .fcs file.

    Returns
    -------
    tuple[np.ndarray, Optional[float]]
        - data: np.ndarray of shape (n_channels, n_samples), dtype float32
        - fs: detected sampling frequency (or None if not found)
    """
    try:
        from fcsparser import parse
    except (
        ImportError
    ) as exc:  # pragma: no cover - exercised in environments without fcsparser
        raise ImportError(
            "FCS support requires the optional dependency 'fcsparser'. "
            "Install it with: pip install fcsparser"
        ) from exc

    _meta, df = parse(str(filepath), reformat_meta=True)
    fs = _derive_fs_from_time(df)
    data = _extract_channels_from_df(df)
    return data.astype(np.float32), fs
