"""Public service facade for landform diversity mixing and quota conservation."""

from __future__ import annotations

from typing import Sequence

from stargaze_camp_rank.sky_fine_ranker import FineRankedCamp
from stargaze_camp_rank.terrain_div_mix.contracts import TerrainDiversityResult
from stargaze_camp_rank.terrain_div_mix.hamilton_mixer import (
    allocate_hamilton_quotas,
    schedule_sliding_diversity,
)


def mix_terrain_slate(
    ranked_camps: Sequence[FineRankedCamp],
    slate_size: int,
    terrain_weights: dict[str, float],
    window_size: int = 3,
    max_same_terrain: int = 1,
    max_same_bortle: int = 2,
    preferred_terrains: Sequence[str] | None = None,
) -> TerrainDiversityResult:
    """Allocate Hamilton terrain quotas and interleave camps under sliding-window bounds."""
    effective_size = min(max(0, slate_size), len(ranked_camps))
    adjusted_weights = dict(terrain_weights)
    if preferred_terrains:
        pref_set = set(preferred_terrains)
        for key in list(adjusted_weights.keys()):
            if key in pref_set:
                adjusted_weights[key] = adjusted_weights[key] * 1.15

    target_quotas = allocate_hamilton_quotas(effective_size, adjusted_weights)
    placed_slots, actual_counts = schedule_sliding_diversity(
        candidates=ranked_camps,
        target_quotas=target_quotas,
        effective_slate_size=effective_size,
        window_size=window_size,
        max_same_terrain=max_same_terrain,
        max_same_bortle=max_same_bortle,
    )
    relaxed_slots = sum(
        1 for item in placed_slots if item.placement_mode != "STRICT_QUOTA_WINDOW"
    )
    conserved = sum(target_quotas.values()) == effective_size and sum(actual_counts.values()) == len(
        placed_slots
    )
    return TerrainDiversityResult(
        target_slate_size=slate_size,
        effective_slate_size=effective_size,
        target_quotas=target_quotas,
        actual_counts=actual_counts,
        quota_sum_conserved=conserved,
        relaxed_slots=relaxed_slots,
        slots=tuple(placed_slots),
    )
