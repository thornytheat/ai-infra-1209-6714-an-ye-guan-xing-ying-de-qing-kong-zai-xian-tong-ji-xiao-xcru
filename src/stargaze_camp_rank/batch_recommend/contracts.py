"""Contracts for order-independent, split-batch camp recommendation consensus."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

#: Deterministic slice processing orders supported by the batch orchestrator.
ORDER_INPUT = "input"
ORDER_REVERSE = "reverse"
ORDER_SHUFFLED = "shuffled"
SUPPORTED_ORDERS: tuple[str, ...] = (ORDER_INPUT, ORDER_REVERSE, ORDER_SHUFFLED)

#: Policy currency labels attached to every batch-produced list.
CURRENCY_CURRENT = "CURRENT"
CURRENCY_STALE_POLICY = "STALE_POLICY_VERSION"
CURRENCY_STALE_FORECAST = "STALE_FORECAST_REVISION"
CURRENCY_FENCED = "POLICY_FENCED_NOT_SERVED"

#: Forecast revision actions.
ACTION_REVISE_WINDOW = "REVISE_CLEAR_WINDOW"
ACTION_REVOKE_SLOT = "REVOKE_CLEAR_SLOT"
ACTION_RESTORE_WINDOW = "RESTORE_CLEAR_WINDOW"

FORECAST_ACTIONS: tuple[str, ...] = (
    ACTION_REVISE_WINDOW,
    ACTION_REVOKE_SLOT,
    ACTION_RESTORE_WINDOW,
)


@dataclass(frozen=True)
class ForecastRevision:
    """One late-arriving clear-sky forecast correction or slot withdrawal."""

    seq: int
    camp_id: str
    action: str
    clear_start_epoch: int | None = None
    clear_end_epoch: int | None = None
    revoke_start_epoch: int | None = None
    revoke_end_epoch: int | None = None
    reason: str = ""
    issued_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "camp_id": self.camp_id,
            "action": self.action,
            "clear_start_epoch": self.clear_start_epoch,
            "clear_end_epoch": self.clear_end_epoch,
            "revoke_start_epoch": self.revoke_start_epoch,
            "revoke_end_epoch": self.revoke_end_epoch,
            "reason": self.reason,
            "issued_at_utc": self.issued_at_utc,
        }


@dataclass(frozen=True)
class CampScoreArtifact:
    """Order-independent per-camp map-stage output.

    The global Softmax / terrain mixer / moonset rerank are deliberately deferred to
    the single merge step so that splitting, reordering, or backfilling slices can
    never change a camp's dark-night score or the final consensus list.
    """

    seq: int
    camp_id: str
    name: str
    terrain: str
    bortle_class: int
    accepted: bool
    raw_logit: float | None
    free_energy: float
    channel_logits: tuple[float, float, float, float]
    ood_reason: str | None
    ood_detail: str | None
    sqm_mag: float
    cloud_cover_idx: float
    seeing_arcsec: float
    moonset_start_epoch: int
    moonset_end_epoch: int
    clear_start_epoch: int
    clear_end_epoch: int
    moonset_start_iso: str = ""
    moonset_end_iso: str = ""
    clear_start_iso: str = ""
    clear_end_iso: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "camp_id": self.camp_id,
            "name": self.name,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "accepted": self.accepted,
            "raw_logit": self.raw_logit,
            "free_energy": self.free_energy,
            "channel_logits": list(self.channel_logits),
            "ood_reason": self.ood_reason,
            "ood_detail": self.ood_detail,
            "sqm_mag": self.sqm_mag,
            "cloud_cover_idx": self.cloud_cover_idx,
            "seeing_arcsec": self.seeing_arcsec,
            "moonset_start_epoch": self.moonset_start_epoch,
            "moonset_end_epoch": self.moonset_end_epoch,
            "clear_start_epoch": self.clear_start_epoch,
            "clear_end_epoch": self.clear_end_epoch,
            "moonset_start_iso": self.moonset_start_iso,
            "moonset_end_iso": self.moonset_end_iso,
            "clear_start_iso": self.clear_start_iso,
            "clear_end_iso": self.clear_end_iso,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CampScoreArtifact":
        return cls(
            seq=int(data["seq"]),
            camp_id=str(data["camp_id"]),
            name=str(data.get("name", data["camp_id"])),
            terrain=str(data["terrain"]),
            bortle_class=int(data["bortle_class"]),
            accepted=bool(data["accepted"]),
            raw_logit=(None if data.get("raw_logit") is None else float(data["raw_logit"])),
            free_energy=float(data.get("free_energy", 0.0)),
            channel_logits=tuple(float(x) for x in data.get("channel_logits", (0.0, 0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            ood_reason=data.get("ood_reason"),
            ood_detail=data.get("ood_detail"),
            sqm_mag=float(data.get("sqm_mag", 0.0)),
            cloud_cover_idx=float(data.get("cloud_cover_idx", 0.0)),
            seeing_arcsec=float(data.get("seeing_arcsec", 0.0)),
            moonset_start_epoch=int(data["moonset_start_epoch"]),
            moonset_end_epoch=int(data["moonset_end_epoch"]),
            clear_start_epoch=int(data["clear_start_epoch"]),
            clear_end_epoch=int(data["clear_end_epoch"]),
            moonset_start_iso=str(data.get("moonset_start_iso", "")),
            moonset_end_iso=str(data.get("moonset_end_iso", "")),
            clear_start_iso=str(data.get("clear_start_iso", "")),
            clear_end_iso=str(data.get("clear_end_iso", "")),
        )


@dataclass(frozen=True)
class BatchSlicePlan:
    """Deterministic description of one candidate slice."""

    slice_index: int
    start_seq: int
    end_seq: int
    camp_ids: tuple[str, ...]
    digest: str

    @property
    def camp_count(self) -> int:
        return self.end_seq - self.start_seq

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_index": self.slice_index,
            "start_seq": self.start_seq,
            "end_seq": self.end_seq,
            "camp_count": self.camp_count,
            "camp_ids": list(self.camp_ids),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class PolicyCurrency:
    """Fencing verdict binding a batch list to the live policy pointer."""

    pinned_policy_version: int
    pinned_config_hash: str
    active_policy_version: int
    active_config_hash: str
    forecast_revision_seq: int = 0
    latest_forecast_revision_seq: int = 0

    @property
    def is_current(self) -> bool:
        return (
            self.pinned_policy_version == self.active_policy_version
            and self.pinned_config_hash == self.active_config_hash
            and self.forecast_revision_seq == self.latest_forecast_revision_seq
        )

    @property
    def status(self) -> str:
        if self.pinned_policy_version != self.active_policy_version or (
            self.pinned_config_hash != self.active_config_hash
        ):
            return CURRENCY_STALE_POLICY
        if self.forecast_revision_seq != self.latest_forecast_revision_seq:
            return CURRENCY_STALE_FORECAST
        return CURRENCY_CURRENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "pinned_policy_version": self.pinned_policy_version,
            "pinned_config_hash": self.pinned_config_hash,
            "active_policy_version": self.active_policy_version,
            "active_config_hash": self.active_config_hash,
            "forecast_revision_seq": self.forecast_revision_seq,
            "latest_forecast_revision_seq": self.latest_forecast_revision_seq,
            "is_current": self.is_current,
            "status": self.status,
            "served_as_current": self.is_current,
        }


@dataclass
class BatchRecommendationOutcome:
    """Full pipeline-shaped result plus batch consensus metadata."""

    result: dict[str, Any]
    session_id: str
    plan: tuple[BatchSlicePlan, ...]
    order: str
    processing_order: tuple[int, ...]
    currency: PolicyCurrency
    checkpoint_hits: int = 0
    checkpoint_misses: int = 0
    resumed: bool = False
    elapsed_sec: float = 0.0
    forecast_seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return self.result


@dataclass
class BatchBudgetReport:
    """Whole-batch vs split-batch time and peak-memory measurement."""

    n_camps: int
    batch_size: int
    order: str
    whole: dict[str, Any]
    batched: dict[str, Any]
    time_ratio: float
    peak_alloc_ratio: float
    process_rss_ratio: float | None
    time_within_budget: bool
    memory_within_budget: bool
    within_budget: bool
    tolerance: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_camps": self.n_camps,
            "batch_size": self.batch_size,
            "order": self.order,
            "whole_batch": self.whole,
            "split_batch": self.batched,
            "ratios": {
                "elapsed_sec_split_over_whole": round(self.time_ratio, 6),
                "tracemalloc_peak_alloc_split_over_whole": round(self.peak_alloc_ratio, 6),
                "process_peak_rss_split_over_whole": (
                    round(self.process_rss_ratio, 6) if self.process_rss_ratio is not None else None
                ),
            },
            "budget": {
                "time_limit_sec": self.whole.get("elapsed_sec"),
                "memory_limit_peak_alloc_mib": self.whole.get("tracemalloc_peak_mib"),
                "time_within_budget": self.time_within_budget,
                "memory_within_budget": self.memory_within_budget,
                "within_budget": self.within_budget,
                "tolerance": self.tolerance,
            },
        }
