"""TFADS peak detection module."""

from tfads.peaks.detect import detect_peaks_channel
from tfads.peaks.engine_v2 import detect_peaks_channel_v2, detect_peaks_v2

__all__ = ["detect_peaks_channel", "detect_peaks_channel_v2", "detect_peaks_v2"]
