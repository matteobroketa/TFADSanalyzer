"""Tests for analysis model preset resolution."""

import pytest

from tfads.analysis.model import (
    DetectorConfig,
    DetectorConfigOverride,
    DetectorPreset,
    resolve_detector_config,
)


def test_resolve_detector_config_balanced_defaults():
    """Balanced preset returns valid baseline defaults."""
    cfg = resolve_detector_config(DetectorPreset.BALANCED)

    assert cfg.name == "balanced"
    assert cfg.min_peak_distance_samples > 0
    assert 0 < cfg.rel_height < 1


def test_resolve_detector_config_applies_override():
    """Explicit override values should win over preset defaults."""
    override = DetectorConfigOverride(name="override", prominence_min=0.25)

    cfg = resolve_detector_config(DetectorPreset.CONSERVATIVE, overrides=override)

    assert cfg.prominence_min == 0.25
    assert cfg.min_peak_distance_samples == 8
    assert cfg.rel_height == 0.5


def test_detector_config_validate_rejects_invalid_rel_height():
    """rel_height must be strictly between 0 and 1."""
    cfg = DetectorConfig(rel_height=1.0)

    with pytest.raises(ValueError, match="rel_height"):
        cfg.validate()


def test_detector_config_validate_rejects_invalid_min_peak_distance_samples():
    """min_peak_distance_samples must be >= 1."""
    cfg = DetectorConfig(min_peak_distance_samples=0)

    with pytest.raises(ValueError, match="min_peak_distance_samples"):
        cfg.validate()


@pytest.mark.parametrize("bad_prominence", [float("nan"), float("inf")])
def test_detector_config_validate_rejects_non_finite_prominence(bad_prominence):
    """prominence_min must be finite."""
    cfg = DetectorConfig(prominence_min=bad_prominence)

    with pytest.raises(ValueError, match="prominence_min"):
        cfg.validate()


@pytest.mark.parametrize("bad_rel_height", [float("nan"), float("inf")])
def test_detector_config_validate_rejects_non_finite_rel_height(bad_rel_height):
    """rel_height must be finite."""
    cfg = DetectorConfig(rel_height=bad_rel_height)

    with pytest.raises(ValueError, match="rel_height"):
        cfg.validate()
