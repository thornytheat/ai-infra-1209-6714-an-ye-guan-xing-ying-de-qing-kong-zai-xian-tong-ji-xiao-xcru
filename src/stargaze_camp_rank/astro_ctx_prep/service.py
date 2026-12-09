"""Public service entrypoints for astronomical expedition preparation."""

from __future__ import annotations

from typing import Any

from stargaze_camp_rank.astro_ctx_prep.contracts import (
    HalfOpenUtcInterval,
    PreparedExpeditionBundle,
)
from stargaze_camp_rank.astro_ctx_prep.expedition_parser import (
    parse_camp_candidates,
    parse_expedition_context,
    parse_half_open_interval,
    verify_half_open_partition,
)
from stargaze_camp_rank.core import DarkSkyDomainError, canonical_config_hash


def prepare_expedition_bundle(
    expedition_payload: dict[str, Any],
    candidate_records: list[dict[str, Any]],
) -> PreparedExpeditionBundle:
    """Validate expedition parameters and partition candidates into eligible vs quarantined."""
    if not isinstance(candidate_records, list):
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message="candidates must be a JSON array",
            http_status=400,
        )

    expedition = parse_expedition_context(expedition_payload)
    eligible, quarantined = parse_camp_candidates(candidate_records, expedition)

    warnings: list[str] = []
    if expedition.aperture_mm >= 200.0 and expedition.max_bortle_class > 4:
        warnings.append("LARGE_APERTURE_UNDER_HIGH_BORTLE")
    if not eligible:
        warnings.append("NO_ELIGIBLE_CAMPS_AFTER_CONTEXT_PREP")

    bundle_digest = canonical_config_hash(
        {
            "expedition_fingerprint": expedition.raw_fingerprint,
            "eligible_ids": [camp.camp_id for camp in eligible],
            "quarantined_ids": [q.camp_id for q in quarantined],
        }
    )
    return PreparedExpeditionBundle(
        expedition=expedition,
        eligible_camps=tuple(eligible),
        quarantined_camps=tuple(quarantined),
        bundle_digest=bundle_digest,
        warnings=tuple(warnings),
    )


def check_half_open_partition(
    raw_windows: list[tuple[str, str]],
    probe_timestamps: list[str],
) -> dict[str, Any]:
    """Parse raw window pairs and probe timestamps to verify strict half-open partitioning."""
    from stargaze_camp_rank.astro_ctx_prep.expedition_parser import parse_utc_epoch

    intervals: list[HalfOpenUtcInterval] = [
        parse_half_open_interval(start_raw, end_raw, prefix=f"slot_{idx}")
        for idx, (start_raw, end_raw) in enumerate(raw_windows)
    ]
    probe_epochs = [parse_utc_epoch(ts, f"probe_{idx}")[0] for idx, ts in enumerate(probe_timestamps)]
    return verify_half_open_partition(intervals, probe_epochs)
