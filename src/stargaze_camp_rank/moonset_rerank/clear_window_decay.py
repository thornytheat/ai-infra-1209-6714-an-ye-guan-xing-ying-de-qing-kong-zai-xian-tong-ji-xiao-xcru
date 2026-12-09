"""Half-open UTC window intersection and exponential half-life decay scoring."""

from __future__ import annotations

import math
from typing import Sequence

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


def compute_multi_fragment_clear_overlap(
    obs_window: HalfOpenUtcInterval,
    moonset_start_epoch: int,
    moonset_end_epoch: int,
    clear_fragments: Sequence[tuple[int, int]],
) -> tuple[int, int, int]:
    """Intersect the observation/moonless window with *several* disjoint clear fragments.

    Forecast withdrawals can carve a revoked slot out of a previously published clear
    window, leaving multiple half-open fragments.  Overlap seconds are summed across
    fragments (the fragments are disjoint by construction); the returned
    ``(net_start, net_end)`` describes the first overlapping piece for decay timing.
    """
    obs_start = obs_window.start_epoch
    obs_end = obs_window.end_epoch
    moon_start = int(moonset_start_epoch)
    moon_end = int(moonset_end_epoch)

    pieces: list[tuple[int, int]] = []
    for raw_fragment in sorted(clear_fragments, key=lambda item: (int(item[0]), int(item[1]))):
        fragment_start = int(raw_fragment[0])
        fragment_end = int(raw_fragment[1])
        if fragment_end <= fragment_start:
            continue
        net_start = max(obs_start, moon_start, fragment_start)
        net_end = min(obs_end, moon_end, fragment_end)
        if net_start < net_end:
            pieces.append((net_start, net_end))

    if not pieces:
        fragment_starts = [int(item[0]) for item in clear_fragments if int(item[1]) > int(item[0])]
        fragment_ends = [int(item[1]) for item in clear_fragments if int(item[1]) > int(item[0])]
        fallback_start = max(obs_start, moon_start, min(fragment_starts, default=obs_start))
        fallback_end = min(obs_end, moon_end, max(fragment_ends, default=obs_end))
        return fallback_start, fallback_end, 0

    total_seconds = sum(end - start for start, end in pieces)
    return pieces[0][0], pieces[0][1], total_seconds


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
