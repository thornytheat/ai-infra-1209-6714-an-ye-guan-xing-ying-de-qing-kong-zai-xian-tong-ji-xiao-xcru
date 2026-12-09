"""Alias module for batched ranking (see :mod:`batch_recommend`)."""

from stargaze_camp_rank.batch_recommend import (
    BatchRankOrchestrator,
    BatchRecommendationService,
    BatchRecommendService,
    run_batched_recommendation,
    run_budget_benchmark,
)

BatchRankingService = BatchRecommendService

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationService",
    "BatchRankOrchestrator",
    "BatchRankingService",
    "run_batched_recommendation",
    "run_budget_benchmark",
]
