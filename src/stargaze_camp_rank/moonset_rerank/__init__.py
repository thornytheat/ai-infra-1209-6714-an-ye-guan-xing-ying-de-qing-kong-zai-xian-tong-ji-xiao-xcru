"""Moonset & clear-sky window time-decay reranker public facade."""

from __future__ import annotations

from stargaze_camp_rank.moonset_rerank.clear_window_decay import (
    compute_net_clear_overlap,
    compute_time_decay_factor,
)
from stargaze_camp_rank.moonset_rerank.contracts import (
    MoonsetRerankResult,
    RerankedCampEntry,
    WindowBlockedCamp,
)
from stargaze_camp_rank.moonset_rerank.service import MoonsetRerankService

__all__ = [
    "MoonsetRerankResult",
    "MoonsetRerankService",
    "RerankedCampEntry",
    "WindowBlockedCamp",
    "compute_net_clear_overlap",
    "compute_time_decay_factor",
]
