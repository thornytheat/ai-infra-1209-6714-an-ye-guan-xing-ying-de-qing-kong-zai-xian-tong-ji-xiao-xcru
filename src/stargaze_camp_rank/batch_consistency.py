"""Alias module for batch-consistency checks (see :mod:`batch_recommend`)."""

from stargaze_camp_rank.batch_recommend import (
    BatchRecommendService,
    compare_slate_sections,
    run_batched_recommendation,
    run_fault_replay,
    split_camps_into_batches,
)

__all__ = [
    "BatchRecommendService",
    "compare_slate_sections",
    "split_camps_into_batches",
    "run_batched_recommendation",
    "run_fault_replay",
]
