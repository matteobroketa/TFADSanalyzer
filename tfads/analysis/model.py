"""Analysis model primitives for detector preset resolution."""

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

    name: str | None = None
    prominence_min: float | None = None
    min_peak_distance_samples: int | None = None
    rel_height: float | None = None

    def validate(self) -> None:
        """Validate field bounds for detector configuration."""
        if self.rel_height is not None and not (0 < self.rel_height < 1):
            raise ValueError("rel_height must be strictly between 0 and 1")
        if (
            self.min_peak_distance_samples is not None
            and self.min_peak_distance_samples < 1
        ):
            raise ValueError("min_peak_distance_samples must be >= 1")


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
    preset: DetectorPreset, overrides: DetectorConfig | None = None
) -> DetectorConfig:
    """Resolve a concrete detector configuration from preset + overrides."""
    base = _PRESET_CONFIGS[preset]
    base.validate()

    if overrides is None:
        resolved = replace(base)
        resolved.validate()
        return resolved

    updates = {}
    for config_field in fields(DetectorConfig):
        value = getattr(overrides, config_field.name)
        if value is not None:
            updates[config_field.name] = value
    resolved = replace(base, **updates)
    resolved.validate()
    return resolved
