"""Public service facade for split-batch recommendation consensus.

The implementation lives in :mod:`stargaze_camp_rank.batch_recommend.orchestrator`;
this module follows the repository convention of a ``service.py`` facade.
"""

from __future__ import annotations

from stargaze_camp_rank.batch_recommend.orchestrator import BatchRecommendService

# Convention/alias names.
BatchRecommendationService = BatchRecommendService
BatchRecommendationOrchestrator = BatchRecommendService
BatchRankOrchestrator = BatchRecommendService
BatchConsensusEngine = BatchRecommendService
BatchRecommendationEngine = BatchRecommendService

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationService",
    "BatchRecommendationOrchestrator",
    "BatchRankOrchestrator",
    "BatchConsensusEngine",
    "BatchRecommendationEngine",
]
