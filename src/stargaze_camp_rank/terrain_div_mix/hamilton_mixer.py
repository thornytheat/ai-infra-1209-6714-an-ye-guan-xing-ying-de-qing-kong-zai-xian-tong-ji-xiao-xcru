"""Hamilton largest-remainder quota allocation and sliding-window diversity mixer."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Sequence

from stargaze_camp_rank.core import DarkSkyDomainError
from stargaze_camp_rank.sky_fine_ranker import FineRankedCamp
from stargaze_camp_rank.terrain_div_mix.contracts import DiversifiedCampSlot


def allocate_hamilton_quotas(
    total_slots: int,
    weights: dict[str, float],
) -> dict[str, int]:
    """Allocate integer terrain quotas using Hamilton largest-remainder method."""
    if total_slots < 0:
        raise DarkSkyDomainError(
            code="ERR_INVALID_QUOTA_TOTAL",
            message=f"total_slots must be non-negative, got {total_slots}",
            http_status=400,
        )
    if not weights:
        raise DarkSkyDomainError(
            code="ERR_EMPTY_QUOTA_WEIGHTS",
            message="Terrain weights dictionary must not be empty",
            http_status=400,
        )
    if total_slots == 0:
        return {key: 0 for key in sorted(weights.keys())}

    decimal_weights: dict[str, Decimal] = {}
    for key, val in weights.items():
        if not math.isfinite(val) or val < 0.0:
            raise DarkSkyDomainError(
                code="ERR_INVALID_QUOTA_WEIGHT",
                message=f"Invalid weight '{val}' for terrain '{key}'",
                http_status=400,
            )
        decimal_weights[key] = Decimal(str(val))

    weight_sum = sum(decimal_weights.values(), Decimal("0"))
    if weight_sum <= Decimal("0"):
        raise DarkSkyDomainError(
            code="ERR_ZERO_QUOTA_WEIGHT_SUM",
            message="Sum of terrain weights must be strictly positive",
            http_status=400,
        )

    total_dec = Decimal(total_slots)
    floors: dict[str, int] = {}
    remainders: list[tuple[Decimal, str]] = []

    for terrain in sorted(decimal_weights.keys()):
        exact = (decimal_weights[terrain] / weight_sum) * total_dec
        base = int(exact)
        floors[terrain] = base
        remainders.append((exact - Decimal(base), terrain))

    residual = total_slots - sum(floors.values())
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for idx in range(residual):
        _, terrain = remainders[idx]
        floors[terrain] += 1

    if sum(floors.values()) != total_slots:
        raise DarkSkyDomainError(
            code="ERR_QUOTA_CONSERVATION_FAILED",
            message="Internal Hamilton quota conservation check failed",
            http_status=500,
        )
    return floors


def _window_counts(
    placed: Sequence[DiversifiedCampSlot],
    window_size: int,
    terrain: str,
    bortle_class: int,
) -> tuple[int, int]:
    lookback = max(0, window_size - 1)
    recent = placed[-lookback:] if lookback > 0 else ()
    t_count = sum(1 for item in recent if item.camp.terrain == terrain)
    b_count = sum(1 for item in recent if item.camp.bortle_class == bortle_class)
    return t_count, b_count


def schedule_sliding_diversity(
    candidates: Sequence[FineRankedCamp],
    target_quotas: dict[str, int],
    effective_slate_size: int,
    window_size: int,
    max_same_terrain: int,
    max_same_bortle: int,
) -> tuple[list[DiversifiedCampSlot], dict[str, int]]:
    """Greedily interleave candidates respecting Hamilton quotas and sliding-window caps."""
    if effective_slate_size <= 0 or not candidates:
        return [], {k: 0 for k in target_quotas}

    remaining_pool = list(candidates)
    remaining_pool.sort(key=lambda c: (-c.calibrated_prob, c.bortle_class, c.camp_id))
    remaining_quota = dict(target_quotas)
    placed: list[DiversifiedCampSlot] = []
    actual_counts: dict[str, int] = {k: 0 for k in target_quotas}

    while len(placed) < effective_slate_size and remaining_pool:
        chosen_idx: int | None = None
        chosen_mode = "STRICT_QUOTA_WINDOW"
        chosen_t_cnt = 0
        chosen_b_cnt = 0

        # Pass 1: Enforce both remaining terrain quota and sliding-window caps
        for idx, cand in enumerate(remaining_pool):
            if remaining_quota.get(cand.terrain, 0) <= 0:
                continue
            t_cnt, b_cnt = _window_counts(placed, window_size, cand.terrain, cand.bortle_class)
            if t_cnt < max_same_terrain and b_cnt < max_same_bortle:
                chosen_idx = idx
                chosen_mode = "STRICT_QUOTA_WINDOW"
                chosen_t_cnt, chosen_b_cnt = t_cnt, b_cnt
                break

        # Pass 2: Enforce terrain quota while relaxing sliding-window cap
        if chosen_idx is None:
            for idx, cand in enumerate(remaining_pool):
                if remaining_quota.get(cand.terrain, 0) <= 0:
                    continue
                t_cnt, b_cnt = _window_counts(placed, window_size, cand.terrain, cand.bortle_class)
                chosen_idx = idx
                chosen_mode = "WINDOW_RELAXED"
                chosen_t_cnt, chosen_b_cnt = t_cnt, b_cnt
                break

        # Pass 3: Terrain supply exhausted under strict quota; satisfy window cap first
        if chosen_idx is None:
            for idx, cand in enumerate(remaining_pool):
                t_cnt, b_cnt = _window_counts(placed, window_size, cand.terrain, cand.bortle_class)
                if t_cnt < max_same_terrain and b_cnt < max_same_bortle:
                    chosen_idx = idx
                    chosen_mode = "QUOTA_RELAXED"
                    chosen_t_cnt, chosen_b_cnt = t_cnt, b_cnt
                    break

        # Pass 4: Fallback to highest remaining calibrated candidate
        if chosen_idx is None:
            chosen_idx = 0
            cand = remaining_pool[0]
            chosen_mode = "QUOTA_AND_WINDOW_RELAXED"
            chosen_t_cnt, chosen_b_cnt = _window_counts(
                placed, window_size, cand.terrain, cand.bortle_class
            )

        selected = remaining_pool.pop(chosen_idx)
        if remaining_quota.get(selected.terrain, 0) > 0:
            remaining_quota[selected.terrain] -= 1
        actual_counts[selected.terrain] = actual_counts.get(selected.terrain, 0) + 1
        placed.append(
            DiversifiedCampSlot(
                diversity_rank=len(placed) + 1,
                camp=selected,
                placement_mode=chosen_mode,
                window_terrain_count=chosen_t_cnt,
                window_bortle_count=chosen_b_cnt,
            )
        )

    return placed, actual_counts
