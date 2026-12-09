"""Single-pass Welford online mean/variance estimator and zero-variance safe scaler."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from stargaze_camp_rank.bortle_welford.contracts import (
    FEATURE_NAMES,
    FeatureStatsSummary,
    FrozenScalerStats,
)
from stargaze_camp_rank.core import DarkSkyDomainError


class OnlineWelfordAccumulator:
    """Numerically stable single-pass Welford mean and M2 variance accumulator."""

    def __init__(self, feature_name: str, eps: float = 1e-8) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise DarkSkyDomainError(
                code="ERR_INVALID_WELFORD_EPS",
                message=f"Welford eps must be positive and finite, got {eps}",
                http_status=400,
            )
        self.feature_name = feature_name
        self.eps = float(eps)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise DarkSkyDomainError(
                code="ERR_NON_FINITE_FEATURE",
                message=f"Non-finite value '{value}' encountered for feature '{self.feature_name}'",
                http_status=400,
            )
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def variance(self, ddof: int = 0) -> float:
        if self.count <= ddof:
            return 0.0
        raw_var = self.m2 / float(self.count - ddof)
        return max(0.0, raw_var)

    def std_safe(self, ddof: int = 0) -> float:
        return math.sqrt(self.variance(ddof=ddof) + self.eps)

    def finalize(self, ddof: int = 0) -> FeatureStatsSummary:
        var = self.variance(ddof=ddof)
        zero_var = var <= 1e-15
        return FeatureStatsSummary(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            variance=var,
            std_safe=math.sqrt(var + self.eps),
            zero_variance_clamped=zero_var,
        )


def compute_welford_vector_stats(
    rows: Sequence[Sequence[float]],
    eps: float = 1e-8,
    feature_names: tuple[str, ...] = FEATURE_NAMES,
    ddof: int = 0,
) -> FrozenScalerStats:
    """Fit frozen Welford stats across an iterable of feature vectors."""
    if not rows:
        raise DarkSkyDomainError(
            code="ERR_EMPTY_WELFORD_INPUT",
            message="Cannot fit Welford statistics on an empty feature sequence",
            http_status=400,
        )
    dim = len(feature_names)
    accumulators = [OnlineWelfordAccumulator(name, eps=eps) for name in feature_names]
    for row_idx, row in enumerate(rows):
        if len(row) != dim:
            raise DarkSkyDomainError(
                code="ERR_FEATURE_DIM_MISMATCH",
                message=f"Row {row_idx} has {len(row)} features, expected {dim}",
                http_status=400,
            )
        for col_idx, val in enumerate(row):
            accumulators[col_idx].update(float(val))

    summaries = tuple(acc.finalize(ddof=ddof) for acc in accumulators)
    return FrozenScalerStats(
        eps=eps,
        features=summaries,
        stats_source="online_welford_fit",
    )


def standardize_value(value: float, summary: FeatureStatsSummary) -> float:
    """Standardize a scalar feature using frozen Welford mean and eps-guarded std."""
    if not math.isfinite(value):
        raise DarkSkyDomainError(
            code="ERR_NON_FINITE_FEATURE",
            message=f"Non-finite value '{value}' for '{summary.feature_name}'",
            http_status=400,
        )
    return (value - summary.mean) / summary.std_safe
