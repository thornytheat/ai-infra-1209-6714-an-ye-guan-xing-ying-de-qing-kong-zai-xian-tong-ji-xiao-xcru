"""Alias module for split-batch slate consensus (see :mod:`batch_recommend`)."""

from stargaze_camp_rank.batch_recommend import (
    BatchRecommendationOrchestrator,
    BatchRecommendationService,
    BatchRecommendService,
    ClearForecastBook,
    compare_slate_sections,
    run_batched_recommendation,
    run_fault_replay,
    split_camps_into_batches,
)

BatchSlateService = BatchRecommendService

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationService",
    "BatchRecommendationOrchestrator",
    "BatchSlateService",
    "ClearForecastBook",
    "compare_slate_sections",
    "split_camps_into_batches",
    "run_batched_recommendation",
    "run_fault_replay",
]
