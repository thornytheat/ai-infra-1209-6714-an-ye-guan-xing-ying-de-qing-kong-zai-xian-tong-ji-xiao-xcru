"""Data contracts for terrain diversity quotas and sliding-window slate mixing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from stargaze_camp_rank.sky_fine_ranker import FineRankedCamp


@dataclass(frozen=True)
class DiversifiedCampSlot:
    """Single camp placement after terrain quota and sliding-window diversity mixing."""

    diversity_rank: int
    camp: FineRankedCamp
    placement_mode: str
    window_terrain_count: int
    window_bortle_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "diversity_rank": self.diversity_rank,
            "camp_id": self.camp.camp_id,
            "name": self.camp.name,
            "terrain": self.camp.terrain,
            "bortle_class": self.camp.bortle_class,
            "calibrated_prob": round(self.camp.calibrated_prob, 9),
            "placement_mode": self.placement_mode,
            "window_terrain_count": self.window_terrain_count,
            "window_bortle_count": self.window_bortle_count,
        }


@dataclass(frozen=True)
class TerrainDiversityResult:
    """Output of Hamilton quota allocation and sliding-window landform mixing."""

    target_slate_size: int
    effective_slate_size: int
    target_quotas: dict[str, int]
    actual_counts: dict[str, int]
    quota_sum_conserved: bool
    relaxed_slots: int
    slots: tuple[DiversifiedCampSlot, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_slate_size": self.target_slate_size,
            "effective_slate_size": self.effective_slate_size,
            "target_quotas": dict(self.target_quotas),
            "actual_counts": dict(self.actual_counts),
            "quota_sum_conserved": self.quota_sum_conserved,
            "relaxed_slots": self.relaxed_slots,
            "slots": [slot.to_dict() for slot in self.slots],
        }
