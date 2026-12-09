"""Split-batch recommendation consensus, forecast withdrawal, and checkpoint governance.

Public entry points
-------------------
- :class:`BatchRecommendService` — orchestrator over the existing seven modules;
  aliases ``BatchRecommendationService`` / ``BatchRecommendationOrchestrator`` /
  ``BatchRankOrchestrator``.
- :func:`run_batched_recommendation` — one-shot functional entry point.
- :class:`ClearForecastBook` — late forecast corrections and slot withdrawals.
- :func:`split_camps_into_batches` / :func:`build_batch_plans` — deterministic slicing.
- :func:`run_budget_benchmark` / :func:`generate_benchmark_camps` — 1000-camp budget.
- :func:`run_fault_replay` — adversarial end-to-end invariant replay.
"""

from __future__ import annotations

from stargaze_camp_rank.batch_recommend.benchmark import (
    generate_benchmark_camps,
    generate_benchmark_expedition,
    measure_split_batch,
    measure_whole_batch,
    run_budget_benchmark,
    run_isolated_budget_benchmark,
)
from stargaze_camp_rank.batch_recommend.checkpoint_store import BatchGovernanceStore
from stargaze_camp_rank.batch_recommend.compose import compare_slate_sections
from stargaze_camp_rank.batch_recommend.contracts import (
    ACTION_RESTORE_WINDOW,
    ACTION_REVISE_WINDOW,
    ACTION_REVOKE_SLOT,
    ORDER_INPUT,
    ORDER_REVERSE,
    ORDER_SHUFFLED,
    BatchBudgetReport,
    BatchRecommendationOutcome,
    BatchSlicePlan,
    CampScoreArtifact,
    ForecastRevision,
    PolicyCurrency,
)
from stargaze_camp_rank.batch_recommend.forecast_book import (
    ClearForecastBook,
    parse_forecast_revision,
    subtract_half_open_interval,
)
from stargaze_camp_rank.batch_recommend.fault_replay import run_fault_replay
from stargaze_camp_rank.batch_recommend.orchestrator import BatchRecommendService
from stargaze_camp_rank.batch_recommend.splitter import (
    build_slice_plans,
    slice_order_indices,
    split_records_into_batches,
)

# Descriptive / compatibility aliases for the central orchestrator.
BatchRecommendationService = BatchRecommendService
BatchRecommendationOrchestrator = BatchRecommendService
BatchRankOrchestrator = BatchRecommendService
BatchSplitOrchestrator = BatchRecommendService
BatchConsensusEngine = BatchRecommendService
BatchRecommendationEngine = BatchRecommendService


def split_camps_into_batches(camps: list, batch_size: int) -> list[list]:
    """Split parsed CampTelemetry-like camps into contiguous batches."""
    return [list(camps[start:end]) for start, end in _ranges(len(camps), batch_size)]


def _ranges(total: int, batch_size: int) -> list[tuple[int, int]]:
    size = max(1, int(batch_size))
    return [(start, min(start + size, total)) for start in range(0, total, size)]


def build_batch_plans(camps, batch_size: int):
    """Build deterministic :class:`BatchSlicePlan` objects over parsed camps."""
    return build_slice_plans(camps, batch_size)


def run_batched_recommendation(
    runtime,
    expedition_payload: dict,
    candidates_payload: list[dict],
    *,
    batch_size: int = 64,
    order: str = ORDER_INPUT,
    shuffle_seed: int = 20261209,
    forecast_revisions=None,
    **kwargs,
) -> dict:
    """Functional one-shot split-batch recommendation against a runtime."""
    service = BatchRecommendService(runtime)
    return service.run(
        expedition_payload,
        candidates_payload,
        batch_size=batch_size,
        order=order,
        shuffle_seed=shuffle_seed,
        forecast_revisions=forecast_revisions,
        **kwargs,
    )


# Additional functional entry-point aliases.
recommend_batches = run_batched_recommendation
batch_recommend = run_batched_recommendation


__all__ = [
    # orchestrator / service
    "BatchRecommendService",
    "BatchRecommendationService",
    "BatchRecommendationOrchestrator",
    "BatchRankOrchestrator",
    "BatchSplitOrchestrator",
    "BatchConsensusEngine",
    "BatchRecommendationEngine",
    "run_batched_recommendation",
    "recommend_batches",
    "batch_recommend",
    # contracts
    "BatchRecommendationOutcome",
    "BatchSlicePlan",
    "BatchBudgetReport",
    "CampScoreArtifact",
    "ForecastRevision",
    "PolicyCurrency",
    # orders / actions
    "ORDER_INPUT",
    "ORDER_REVERSE",
    "ORDER_SHUFFLED",
    "ACTION_REVISE_WINDOW",
    "ACTION_REVOKE_SLOT",
    "ACTION_RESTORE_WINDOW",
    # forecast
    "ClearForecastBook",
    "parse_forecast_revision",
    "subtract_half_open_interval",
    # splitting
    "split_camps_into_batches",
    "build_batch_plans",
    "build_slice_plans",
    "slice_order_indices",
    "split_records_into_batches",
    # persistence / composition
    "BatchGovernanceStore",
    "compare_slate_sections",
    # benchmark / replay
    "run_budget_benchmark",
    "run_isolated_budget_benchmark",
    "generate_benchmark_camps",
    "generate_benchmark_expedition",
    "measure_whole_batch",
    "measure_split_batch",
    "run_fault_replay",
]
