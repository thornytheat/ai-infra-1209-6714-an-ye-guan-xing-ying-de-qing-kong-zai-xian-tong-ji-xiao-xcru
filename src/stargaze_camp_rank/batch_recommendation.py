"""Alias module for the batch recommendation subsystem."""

from stargaze_camp_rank.batch_recommend import (
    BatchRecommendationOutcome,
    BatchRecommendationService,
    BatchRecommendService,
    ClearForecastBook,
    run_batched_recommendation,
)

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationService",
    "BatchRecommendationOutcome",
    "ClearForecastBook",
    "run_batched_recommendation",
]
