"""Data contracts for Welford online dark-sky feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "sqm_mag",
    "cloud_cover_idx",
    "seeing_arcsec",
    "horizon_clearance_deg",
    "wind_gust_mps",
)


@dataclass(frozen=True)
class FeatureStatsSummary:
    """Frozen mean, variance, and eps-stabilized standard deviation for one feature."""

    feature_name: str
    count: int
    mean: float
    variance: float
    std_safe: float
    zero_variance_clamped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": round(self.mean, 9),
            "variance": round(self.variance, 12),
            "std_safe": round(self.std_safe, 9),
            "zero_variance_clamped": self.zero_variance_clamped,
        }


@dataclass(frozen=True)
class FrozenScalerStats:
    """Immutable 5-feature Welford statistics snapshot used for batch-invariant scaling."""

    eps: float
    features: tuple[FeatureStatsSummary, ...]
    stats_source: str

    def as_map(self) -> dict[str, FeatureStatsSummary]:
        return {item.feature_name: item for item in self.features}

    def to_dict(self) -> dict[str, Any]:
        return {
            "eps": self.eps,
            "stats_source": self.stats_source,
            "features": [item.to_dict() for item in self.features],
        }


@dataclass(frozen=True)
class NormalizedCampFeatures:
    """Normalized feature vector for a single camp candidate."""

    camp_id: str
    terrain: str
    bortle_class: int
    raw_values: dict[str, float]
    z_values: dict[str, float]
    is_padding: bool
    diagnostics: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "raw_values": dict(self.raw_values),
            "z_values": {k: round(v, 9) for k, v in self.z_values.items()},
            "is_padding": self.is_padding,
            "diagnostics": list(self.diagnostics),
        }


@dataclass(frozen=True)
class WelfordBatchReport:
    """Normalized candidate batch paired with frozen Welford calibration metadata."""

    frozen_stats: FrozenScalerStats
    normalized_camps: tuple[NormalizedCampFeatures, ...]
    valid_count: int
    padding_count: int
    zero_variance_features: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frozen_stats": self.frozen_stats.to_dict(),
            "valid_count": self.valid_count,
            "padding_count": self.padding_count,
            "zero_variance_features": list(self.zero_variance_features),
            "normalized_camps": [item.to_dict() for item in self.normalized_camps],
        }
