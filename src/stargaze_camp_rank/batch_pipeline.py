"""Alias module for the split-batch recommendation pipeline."""

from stargaze_camp_rank.batch_recommend import (
    BatchRecommendService,
    run_batched_recommendation,
)

BatchPipelineService = BatchRecommendService

__all__ = ["BatchRecommendService", "BatchPipelineService", "run_batched_recommendation"]
