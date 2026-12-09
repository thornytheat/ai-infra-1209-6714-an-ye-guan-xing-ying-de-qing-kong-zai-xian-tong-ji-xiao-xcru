"""Half-open UTC window intersection and exponential half-life decay scoring."""

from __future__ import annotations

import math

from stargaze_camp_rank.astro_ctx_prep import HalfOpenUtcInterval
from stargaze_camp_rank.core import DarkSkyDomainError


def compute_net_clear_overlap(
    obs_window: HalfOpenUtcInterval,
    moonset_start_epoch: int,
    moonset_end_epoch: int,
    clear_start_epoch: int,
    clear_end_epoch: int,
) -> tuple[int, int, int]:
    """Intersect three strict half-open intervals [start, end) and return (start, end, seconds)."""
    net_start = max(obs_window.start_epoch, moonset_start_epoch, clear_start_epoch)
    net_end = min(obs_window.end_epoch, moonset_end_epoch, clear_end_epoch)
    if net_start >= net_end:
        return net_start, net_start, 0
    return net_start, net_end, net_end - net_start


def compute_time_decay_factor(
    obs_start_epoch: int,
    obs_duration_seconds: int,
    net_start_epoch: int,
    overlap_seconds: int,
    half_life_minutes: float,
) -> tuple[float, float]:
    """Compute coverage ratio and half-life time-decay weight safely without zero division."""
    if half_life_minutes <= 0.0 or not math.isfinite(half_life_minutes):
        raise DarkSkyDomainError(
            code="ERR_INVALID_DECAY_HALF_LIFE",
            message=f"half_life_minutes must be positive and finite, got {half_life_minutes}",
            http_status=400,
        )
    if obs_duration_seconds <= 0 or overlap_seconds <= 0:
        return 0.0, 0.0

    coverage_ratio = min(1.0, overlap_seconds / float(obs_duration_seconds))
    lead_delay_minutes = max(0.0, (net_start_epoch - obs_start_epoch) / 60.0)
    decay_multiplier = math.pow(2.0, -lead_delay_minutes / half_life_minutes)
    decay_weight = coverage_ratio * decay_multiplier
    return coverage_ratio, decay_weight


def resolve_empty_pool_status(
    initial_eligible_count: int,
    ood_rejected_count: int,
    window_blocked_count: int,
    final_count: int,
) -> str:
    """Return explicit diagnostic status code when candidate pool produces empty slate."""
    if final_count > 0:
        return "OK"
    if initial_eligible_count == 0 and ood_rejected_count == 0:
        return "EMPTY_POOL"
    if ood_rejected_count > 0 and window_blocked_count == 0:
        return "ALL_OOD_REJECTED"
    if window_blocked_count > 0:
        return "NO_CLEAR_WINDOW"
    return "EMPTY_POOL"
