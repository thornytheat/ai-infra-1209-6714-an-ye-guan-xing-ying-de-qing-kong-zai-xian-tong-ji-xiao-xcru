"""Public service API for dark-sky telemetry feature normalization."""

from __future__ import annotations

import math
from typing import Any, Sequence

from stargaze_camp_rank.astro_ctx_prep import CampTelemetry
from stargaze_camp_rank.bortle_welford.contracts import (
    FEATURE_NAMES,
    FeatureStatsSummary,
    FrozenScalerStats,
    NormalizedCampFeatures,
    WelfordBatchReport,
)
from stargaze_camp_rank.bortle_welford.welford_scaler import (
    compute_welford_vector_stats,
    standardize_value,
)
from stargaze_camp_rank.core import DarkSkyDomainError


def build_frozen_stats_from_priors(
    priors: dict[str, dict[str, float]],
    eps: float = 1e-8,
) -> FrozenScalerStats:
    """Construct frozen scaler statistics from policy calibration priors."""
    if eps <= 0.0 or not math.isfinite(eps):
        raise DarkSkyDomainError(
            code="ERR_INVALID_WELFORD_EPS",
            message=f"Welford eps must be positive and finite, got {eps}",
            http_status=400,
        )
    summaries: list[FeatureStatsSummary] = []
    for fname in FEATURE_NAMES:
        spec = priors.get(fname)
        if not isinstance(spec, dict):
            raise DarkSkyDomainError(
                code="ERR_MISSING_CALIBRATION_PRIOR",
                message=f"Missing calibration prior for feature '{fname}'",
                http_status=400,
            )
        mean = float(spec.get("mean", 0.0))
        std = float(spec.get("std", 1.0))
        variance = max(0.0, std * std)
        std_safe = math.sqrt(variance + eps)
        summaries.append(
            FeatureStatsSummary(
                feature_name=fname,
                count=0,
                mean=mean,
                variance=variance,
                std_safe=std_safe,
                zero_variance_clamped=variance <= 1e-15,
            )
        )
    return FrozenScalerStats(
        eps=eps,
        features=tuple(summaries),
        stats_source="policy_calibration_priors",
    )


def fit_welford_stats(
    camps: Sequence[CampTelemetry],
    eps: float = 1e-8,
) -> FrozenScalerStats:
    """Fit single-pass Welford statistics over non-padding camp telemetry records."""
    valid_vectors = [camp.feature_vector() for camp in camps if not camp.is_padding]
    return compute_welford_vector_stats(valid_vectors, eps=eps, feature_names=FEATURE_NAMES, ddof=0)


def normalize_single_camp(
    camp: CampTelemetry,
    frozen_stats: FrozenScalerStats,
) -> NormalizedCampFeatures:
    """Normalize one camp deterministically against frozen statistics."""
    stats_map = frozen_stats.as_map()
    raw_tuple = camp.feature_vector()
    raw_values: dict[str, float] = {}
    z_values: dict[str, float] = {}
    diagnostics: list[str] = []

    if camp.is_padding:
        for idx, fname in enumerate(FEATURE_NAMES):
            raw_values[fname] = float(raw_tuple[idx])
            z_values[fname] = 0.0
        diagnostics.append("PADDING_SLOT_ZEROED")
    else:
        for idx, fname in enumerate(FEATURE_NAMES):
            val = float(raw_tuple[idx])
            raw_values[fname] = val
            summary = stats_map[fname]
            z_values[fname] = standardize_value(val, summary)
            if summary.zero_variance_clamped:
                diagnostics.append(f"ZERO_VARIANCE_CLAMPED:{fname}")

    return NormalizedCampFeatures(
        camp_id=camp.camp_id,
        terrain=camp.terrain,
        bortle_class=camp.bortle_class,
        raw_values=raw_values,
        z_values=z_values,
        is_padding=camp.is_padding,
        diagnostics=tuple(diagnostics),
    )


def normalize_camp_batch(
    camps: Sequence[CampTelemetry],
    frozen_stats: FrozenScalerStats | None = None,
    eps: float = 1e-8,
) -> WelfordBatchReport:
    """Normalize a batch of camps while preserving single-sample batch invariance."""
    valid_camps = [c for c in camps if not c.is_padding]
    padding_count = len(camps) - len(valid_camps)
    if frozen_stats is None:
        if not valid_camps:
            raise DarkSkyDomainError(
                code="ERR_EMPTY_WELFORD_INPUT",
                message="No non-padding camps available to fit Welford statistics",
                http_status=400,
            )
        active_stats = fit_welford_stats(valid_camps, eps=eps)
    else:
        active_stats = frozen_stats

    normalized = tuple(normalize_single_camp(camp, active_stats) for camp in camps)
    zero_var_cols = tuple(
        item.feature_name for item in active_stats.features if item.zero_variance_clamped
    )
    return WelfordBatchReport(
        frozen_stats=active_stats,
        normalized_camps=normalized,
        valid_count=len(valid_camps),
        padding_count=padding_count,
        zero_variance_features=zero_var_cols,
    )
