"""Top-level alias for the split-batch global consensus engine."""

from stargaze_camp_rank.batch_recommend import (
    BatchConsensusEngine,
    BatchRecommendationOrchestrator,
    BatchRecommendService,
    compare_slate_sections,
    run_batched_recommendation,
)

BatchConsensusService = BatchRecommendService

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationOrchestrator",
    "BatchConsensusEngine",
    "BatchConsensusService",
    "compare_slate_sections",
    "run_batched_recommendation",
]
