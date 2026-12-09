"""Online Welford feature normalization facade for Bortle and sky-quality telemetry."""

from __future__ import annotations

from stargaze_camp_rank.bortle_welford.contracts import (
    FEATURE_NAMES,
    FeatureStatsSummary,
    FrozenScalerStats,
    NormalizedCampFeatures,
    WelfordBatchReport,
)
from stargaze_camp_rank.bortle_welford.service import (
    build_frozen_stats_from_priors,
    fit_welford_stats,
    normalize_camp_batch,
    normalize_single_camp,
)

__all__ = [
    "FEATURE_NAMES",
    "FeatureStatsSummary",
    "FrozenScalerStats",
    "NormalizedCampFeatures",
    "WelfordBatchReport",
    "build_frozen_stats_from_priors",
    "fit_welford_stats",
    "normalize_camp_batch",
    "normalize_single_camp",
]
