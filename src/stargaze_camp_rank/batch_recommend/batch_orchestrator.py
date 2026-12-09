"""Alias module for the batch orchestrator implementation."""

from __future__ import annotations

from stargaze_camp_rank.batch_recommend.orchestrator import (
    BatchRecommendService,
    _BatchSession,
)

BatchRecommendationOrchestrator = BatchRecommendService
BatchSplitOrchestrator = BatchRecommendService

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationOrchestrator",
    "BatchSplitOrchestrator",
    "_BatchSession",
]
