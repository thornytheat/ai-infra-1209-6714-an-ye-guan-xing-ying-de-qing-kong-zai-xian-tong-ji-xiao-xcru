"""Data contracts for stargazing slate audit logging and atomic JSON exports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CampDecisionRecord:
    """Single camp disposition record stored for audit traceability."""

    camp_id: str
    terrain: str
    bortle_class: int
    disposition: str
    reason_code: str
    final_score: float
    clear_overlap_minutes: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "disposition": self.disposition,
            "reason_code": self.reason_code,
            "final_score": round(self.final_score, 9),
            "clear_overlap_minutes": round(self.clear_overlap_minutes, 3),
        }


@dataclass(frozen=True)
class ArchivedSlateRecord:
    """Persisted ranking execution record bound to policy version and config_hash."""

    run_id: str
    expedition_id: str
    config_hash: str
    policy_version: int
    pool_status: str
    is_current_policy: bool
    final_slate: list[dict[str, Any]]
    excluded: list[dict[str, Any]]
    metrics: dict[str, Any]
    created_at_utc: str
    export_status: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "run_id": self.run_id,
            "expedition_id": self.expedition_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "pool_status": self.pool_status,
            "is_current_policy": self.is_current_policy,
            "final_slate": self.final_slate,
            "excluded": self.excluded,
            "metrics": self.metrics,
            "created_at_utc": self.created_at_utc,
        }
        if self.export_status is not None:
            data["export_status"] = self.export_status
        return data


@dataclass(frozen=True)
class ArchiveQueryResponse:
    """Query response listing archived ranking runs and cache metadata."""

    active_config_hash: str
    active_policy_version: int
    cache_hit: bool
    total_returned: int
    records: tuple[ArchivedSlateRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_config_hash": self.active_config_hash,
            "active_policy_version": self.active_policy_version,
            "cache_hit": self.cache_hit,
            "total_returned": self.total_returned,
            "records": [rec.to_dict() for rec in self.records],
        }
