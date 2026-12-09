"""Top-level convenience alias for :mod:`stargaze_camp_rank.batch_recommend`.

The split-batch consensus subsystem lives in the ``batch_recommend`` package; this
module re-exports its public API so callers can use either import path.
"""

from __future__ import annotations

from stargaze_camp_rank.batch_recommend import (
    BatchBudgetReport,
    BatchGovernanceStore,
    BatchRankOrchestrator,
    BatchRecommendationOrchestrator,
    BatchRecommendationOutcome,
    BatchRecommendationService,
    BatchRecommendService,
    BatchSlicePlan,
    CampScoreArtifact,
    ClearForecastBook,
    ForecastRevision,
    PolicyCurrency,
    compare_slate_sections,
    generate_benchmark_camps,
    run_batched_recommendation,
    run_budget_benchmark,
    run_fault_replay,
    split_camps_into_batches,
)

__all__ = [
    "BatchRecommendService",
    "BatchRecommendationService",
    "BatchRecommendationOrchestrator",
    "BatchRankOrchestrator",
    "BatchRecommendationOutcome",
    "BatchSlicePlan",
    "BatchBudgetReport",
    "CampScoreArtifact",
    "ForecastRevision",
    "PolicyCurrency",
    "ClearForecastBook",
    "BatchGovernanceStore",
    "compare_slate_sections",
    "split_camps_into_batches",
    "run_batched_recommendation",
    "run_budget_benchmark",
    "generate_benchmark_camps",
    "run_fault_replay",
]
