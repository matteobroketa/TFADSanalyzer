"""Analysis model primitives for detector preset resolution."""

import math
from dataclasses import dataclass, fields, replace
from enum import Enum


class DetectorPreset(str, Enum):
    """Named detector preset levels."""

    SENSITIVE = "sensitive"
    BALANCED = "balanced"
    CONSERVATIVE = "conservative"


@dataclass(slots=True)
class DetectorConfig:
    """Detector configuration values with basic validation."""

    name: str = "balanced"
    prominence_min: float = 0.1
    min_peak_distance_samples: int = 5
    rel_height: float = 0.5

    def validate(self) -> None:
        """Validate field bounds for detector configuration."""
        if not math.isfinite(self.prominence_min):
            raise ValueError("prominence_min must be finite")
        if self.prominence_min <= 0:
            raise ValueError("prominence_min must be > 0")
        if self.min_peak_distance_samples < 1:
            raise ValueError("min_peak_distance_samples must be >= 1")
        if not math.isfinite(self.rel_height):
            raise ValueError("rel_height must be finite")
        if not (0 < self.rel_height < 1):
            raise ValueError("rel_height must be strictly between 0 and 1")


@dataclass(slots=True)
class DetectorConfigOverride:
    """Sparse override values applied on top of a concrete preset config."""

    name: str | None = None
    prominence_min: float | None = None
    min_peak_distance_samples: int | None = None
    rel_height: float | None = None


_PRESET_CONFIGS: dict[DetectorPreset, DetectorConfig] = {
    DetectorPreset.SENSITIVE: DetectorConfig(
        name="sensitive",
        prominence_min=0.05,
        min_peak_distance_samples=3,
        rel_height=0.5,
    ),
    DetectorPreset.BALANCED: DetectorConfig(
        name="balanced",
        prominence_min=0.1,
        min_peak_distance_samples=5,
        rel_height=0.5,
    ),
    DetectorPreset.CONSERVATIVE: DetectorConfig(
        name="conservative",
        prominence_min=0.2,
        min_peak_distance_samples=8,
        rel_height=0.5,
    ),
}


def resolve_detector_config(
    preset: DetectorPreset,
    overrides: DetectorConfigOverride | DetectorConfig | None = None,
) -> DetectorConfig:
    """Resolve a concrete detector configuration from preset + overrides."""
    base = _PRESET_CONFIGS[preset]
    base.validate()

    if overrides is None:
        resolved = replace(base)
        resolved.validate()
        return resolved

    updates = {}
    override_values = overrides
    if isinstance(overrides, DetectorConfig):
        override_values = DetectorConfigOverride(
            name=overrides.name,
            prominence_min=overrides.prominence_min,
            min_peak_distance_samples=overrides.min_peak_distance_samples,
            rel_height=overrides.rel_height,
        )

    for config_field in fields(DetectorConfigOverride):
        value = getattr(override_values, config_field.name)
        if value is not None:
            updates[config_field.name] = value
    resolved = replace(base, **updates)
    resolved.validate()
    return resolved
