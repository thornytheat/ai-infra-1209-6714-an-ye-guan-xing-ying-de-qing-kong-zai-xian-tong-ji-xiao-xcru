"""Alias module for deterministic batch splitting (see :mod:`batch_recommend`)."""

from stargaze_camp_rank.batch_recommend import (
    BatchRecommendService,
    build_slice_plans,
    slice_order_indices,
    split_camps_into_batches,
    split_records_into_batches,
)

__all__ = [
    "BatchRecommendService",
    "split_camps_into_batches",
    "split_records_into_batches",
    "build_slice_plans",
    "slice_order_indices",
]
