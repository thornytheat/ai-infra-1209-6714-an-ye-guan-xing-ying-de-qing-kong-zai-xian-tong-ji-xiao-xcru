"""Alias module for deterministic batch splitting and consensus merge."""

from stargaze_camp_rank.batch_recommend import (
    BatchRecommendationOrchestrator,
    BatchRecommendService,
    build_slice_plans,
    split_camps_into_batches,
)

SplitBatchOrchestrator = BatchRecommendationOrchestrator

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationOrchestrator",
    "SplitBatchOrchestrator",
    "split_camps_into_batches",
    "build_slice_plans",
]
