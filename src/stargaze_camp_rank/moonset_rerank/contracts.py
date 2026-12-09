"""Data contracts for moonset clear-window time-decay reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RerankedCampEntry:
    """Final ranked stargazing camp entry with moonless clear-sky window metrics."""

    final_rank: int
    camp_id: str
    name: str
    terrain: str
    bortle_class: int
    calibrated_prob: float
    clear_overlap_minutes: float
    coverage_ratio: float
    decay_weight: float
    final_score: float
    net_window_start_epoch: int
    net_window_end_epoch: int
    placement_mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "camp_id": self.camp_id,
            "name": self.name,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "calibrated_prob": round(self.calibrated_prob, 9),
            "clear_overlap_minutes": round(self.clear_overlap_minutes, 3),
            "coverage_ratio": round(self.coverage_ratio, 6),
            "decay_weight": round(self.decay_weight, 6),
            "final_score": round(self.final_score, 9),
            "net_window_start_epoch": self.net_window_start_epoch,
            "net_window_end_epoch": self.net_window_end_epoch,
            "placement_mode": self.placement_mode,
        }


@dataclass(frozen=True)
class WindowBlockedCamp:
    """Camp filtered out during moonless/clear-sky window overlap enforcement."""

    camp_id: str
    name: str
    terrain: str
    bortle_class: int
    overlap_minutes: float
    min_required_minutes: float
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "name": self.name,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "overlap_minutes": round(self.overlap_minutes, 3),
            "min_required_minutes": self.min_required_minutes,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class MoonsetRerankResult:
    """Final reranked slate with explicit empty-pool safety status and summary metrics."""

    config_hash: str
    policy_version: int
    pool_status: str
    final_slate: tuple[RerankedCampEntry, ...]
    window_blocked: tuple[WindowBlockedCamp, ...]
    mean_final_score: float
    mean_overlap_minutes: float
    cache_hit: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "pool_status": self.pool_status,
            "final_count": len(self.final_slate),
            "window_blocked_count": len(self.window_blocked),
            "mean_final_score": round(self.mean_final_score, 9),
            "mean_overlap_minutes": round(self.mean_overlap_minutes, 3),
            "cache_hit": self.cache_hit,
            "final_slate": [item.to_dict() for item in self.final_slate],
            "window_blocked": [item.to_dict() for item in self.window_blocked],
        }
