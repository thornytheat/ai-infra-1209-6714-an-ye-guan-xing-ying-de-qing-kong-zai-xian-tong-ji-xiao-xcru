"""Top-level functional alias for batched camp recommendation."""

from stargaze_camp_rank.batch_recommend import (
    BatchRecommendationService,
    BatchRecommendService,
    run_batched_recommendation,
)

recommend_batch = run_batched_recommendation
batch_recommendation_run = run_batched_recommendation

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationService",
    "run_batched_recommendation",
    "recommend_batch",
    "batch_recommendation_run",
]
