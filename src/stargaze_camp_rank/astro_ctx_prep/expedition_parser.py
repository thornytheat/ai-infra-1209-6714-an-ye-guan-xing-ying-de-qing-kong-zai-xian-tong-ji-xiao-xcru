"""Parser and validator for stargazing expedition contexts and camp UTC windows."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from stargaze_camp_rank.astro_ctx_prep.contracts import (
    BORTLE_LIMIT_RANGE,
    SUPPORTED_TERRAINS,
    CampTelemetry,
    ExpeditionContext,
    HalfOpenUtcInterval,
    QuarantinedCamp,
)
from stargaze_camp_rank.core import DarkSkyDomainError, canonical_config_hash


def parse_utc_epoch(raw_ts: Any, field_name: str) -> tuple[int, str]:
    """Parse ISO-8601 timestamp with explicit TZ/Z into integer UTC epoch seconds."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message=f"Field '{field_name}' must be a non-empty ISO-8601 timestamp string",
            http_status=400,
            details={"field": field_name},
        )
    text = raw_ts.strip()
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message=f"Invalid ISO-8601 timestamp for '{field_name}': {raw_ts}",
            http_status=400,
            details={"field": field_name, "value": raw_ts},
        ) from exc
    if dt.tzinfo is None:
        raise DarkSkyDomainError(
            code="ERR_MISSING_TIMEZONE",
            message=f"Timestamp '{field_name}' must declare timezone offset or Z suffix",
            http_status=400,
            details={"field": field_name, "value": raw_ts},
        )
    utc_dt = dt.astimezone(timezone.utc)
    return int(utc_dt.timestamp()), utc_dt.isoformat().replace("+00:00", "Z")


def parse_half_open_interval(start_raw: Any, end_raw: Any, prefix: str) -> HalfOpenUtcInterval:
    """Construct strict half-open interval [start, end) and reject degenerate spans."""
    start_epoch, start_iso = parse_utc_epoch(start_raw, f"{prefix}_start_utc")
    end_epoch, end_iso = parse_utc_epoch(end_raw, f"{prefix}_end_utc")
    if start_epoch >= end_epoch:
        raise DarkSkyDomainError(
            code="ERR_INVALID_HALF_OPEN_WINDOW",
            message=f"Half-open window '{prefix}' requires start < end ({start_iso} >= {end_iso})",
            http_status=400,
            details={"prefix": prefix, "start_epoch": start_epoch, "end_epoch": end_epoch},
        )
    return HalfOpenUtcInterval(
        start_epoch=start_epoch,
        end_epoch=end_epoch,
        start_iso=start_iso,
        end_iso=end_iso,
    )


def verify_half_open_partition(
    intervals: list[HalfOpenUtcInterval],
    probe_epochs: list[int],
) -> dict[str, Any]:
    """Verify each probe epoch belongs to at most one half-open interval without overlap."""
    ordered = sorted(intervals, key=lambda iv: (iv.start_epoch, iv.end_epoch))
    overlaps: list[tuple[str, str]] = []
    for idx in range(len(ordered) - 1):
        cur, nxt = ordered[idx], ordered[idx + 1]
        if cur.end_epoch > nxt.start_epoch:
            overlaps.append((cur.start_iso, nxt.start_iso))

    probe_assignments: dict[int, list[int]] = {}
    for epoch in probe_epochs:
        hits = [idx for idx, iv in enumerate(ordered) if iv.contains_epoch(epoch)]
        probe_assignments[epoch] = hits

    total_seconds = sum(iv.duration_seconds() for iv in ordered)
    return {
        "interval_count": len(ordered),
        "overlaps": overlaps,
        "has_overlap": bool(overlaps),
        "total_covered_seconds": total_seconds,
        "probe_assignments": probe_assignments,
    }


def _coerce_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def parse_expedition_context(payload: dict[str, Any]) -> ExpeditionContext:
    """Validate and normalize stargazing expedition request payload."""
    if not isinstance(payload, dict):
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message="Expedition payload must be a JSON object",
            http_status=400,
        )
    expedition_id = str(payload.get("expedition_id", "")).strip()
    if not expedition_id:
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message="expedition_id must be a non-empty string",
            http_status=400,
        )
    observer_name = str(payload.get("observer_name", "anonymous-observer")).strip() or "anonymous-observer"

    raw_bortle = payload.get("max_bortle_class", 4)
    if isinstance(raw_bortle, bool) or not isinstance(raw_bortle, int):
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message="max_bortle_class must be an integer between 1 and 9",
            http_status=400,
        )
    min_b, max_b = BORTLE_LIMIT_RANGE
    if raw_bortle < min_b or raw_bortle > max_b:
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message=f"max_bortle_class {raw_bortle} outside valid range [{min_b}, {max_b}]",
            http_status=400,
        )

    try:
        aperture_mm = _coerce_finite_float(payload.get("aperture_mm", 100.0), "aperture_mm")
    except ValueError as exc:
        raise DarkSkyDomainError("ERR_INVALID_EXPEDITION", str(exc), http_status=400) from exc
    if aperture_mm <= 0.0 or aperture_mm > 2500.0:
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message="aperture_mm must be within (0, 2500] mm",
            http_status=400,
        )

    raw_terrains = payload.get("preferred_terrains", list(SUPPORTED_TERRAINS))
    if not isinstance(raw_terrains, list) or not raw_terrains:
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message="preferred_terrains must be a non-empty list",
            http_status=400,
        )
    normalized_terrains: list[str] = []
    for item in raw_terrains:
        terrain_key = str(item).strip().lower()
        if terrain_key not in SUPPORTED_TERRAINS:
            raise DarkSkyDomainError(
                code="ERR_INVALID_EXPEDITION",
                message=f"Unsupported terrain '{item}', expected one of {SUPPORTED_TERRAINS}",
                http_status=400,
            )
        if terrain_key not in normalized_terrains:
            normalized_terrains.append(terrain_key)

    raw_slate = payload.get("slate_size", 5)
    if isinstance(raw_slate, bool) or not isinstance(raw_slate, int) or raw_slate < 1 or raw_slate > 50:
        raise DarkSkyDomainError(
            code="ERR_INVALID_EXPEDITION",
            message="slate_size must be an integer between 1 and 50",
            http_status=400,
        )

    obs_window = parse_half_open_interval(
        payload.get("obs_start_utc"),
        payload.get("obs_end_utc"),
        prefix="obs",
    )

    canonical_dict = {
        "expedition_id": expedition_id,
        "max_bortle_class": raw_bortle,
        "aperture_mm": round(aperture_mm, 3),
        "preferred_terrains": normalized_terrains,
        "obs_start_epoch": obs_window.start_epoch,
        "obs_end_epoch": obs_window.end_epoch,
        "slate_size": raw_slate,
    }
    return ExpeditionContext(
        expedition_id=expedition_id,
        observer_name=observer_name,
        max_bortle_class=raw_bortle,
        aperture_mm=aperture_mm,
        preferred_terrains=tuple(normalized_terrains),
        obs_window=obs_window,
        slate_size=raw_slate,
        raw_fingerprint=canonical_config_hash(canonical_dict),
    )


def parse_camp_candidates(
    raw_camps: list[dict[str, Any]],
    expedition: ExpeditionContext,
) -> tuple[list[CampTelemetry], list[QuarantinedCamp]]:
    """Parse candidate camps uniformly, isolating malformed or Bortle-violating entries."""
    eligible: list[CampTelemetry] = []
    quarantined: list[QuarantinedCamp] = []
    seen_ids: set[str] = set()

    for idx, entry in enumerate(raw_camps):
        if not isinstance(entry, dict):
            quarantined.append(
                QuarantinedCamp(
                    camp_id=f"IDX-{idx}",
                    name="invalid-record",
                    terrain="unknown",
                    bortle_class=9,
                    reason_code="ERR_MALFORMED_CAMP_RECORD",
                    detail="Candidate entry is not a JSON object",
                )
            )
            continue

        camp_id = str(entry.get("camp_id", f"CAMP-{idx}")).strip() or f"CAMP-{idx}"
        name = str(entry.get("name", camp_id)).strip() or camp_id
        terrain = str(entry.get("terrain", "")).strip().lower()
        raw_bortle = entry.get("bortle_class", 9)

        if camp_id in seen_ids:
            quarantined.append(
                QuarantinedCamp(
                    camp_id=camp_id,
                    name=name,
                    terrain=terrain or "unknown",
                    bortle_class=int(raw_bortle) if isinstance(raw_bortle, int) else 9,
                    reason_code="ERR_DUPLICATE_CAMP_ID",
                    detail=f"Duplicate camp_id '{camp_id}' discarded deterministically",
                )
            )
            continue
        seen_ids.add(camp_id)

        if terrain not in SUPPORTED_TERRAINS:
            quarantined.append(
                QuarantinedCamp(
                    camp_id=camp_id,
                    name=name,
                    terrain=terrain or "unknown",
                    bortle_class=int(raw_bortle) if isinstance(raw_bortle, int) else 9,
                    reason_code="ERR_UNKNOWN_TERRAIN",
                    detail=f"Unsupported terrain '{terrain}'",
                )
            )
            continue

        if isinstance(raw_bortle, bool) or not isinstance(raw_bortle, int) or not (1 <= raw_bortle <= 9):
            quarantined.append(
                QuarantinedCamp(
                    camp_id=camp_id,
                    name=name,
                    terrain=terrain,
                    bortle_class=9,
                    reason_code="ERR_INVALID_BORTLE_CLASS",
                    detail=f"Invalid bortle_class '{raw_bortle}'",
                )
            )
            continue

        try:
            moonset_win = parse_half_open_interval(
                entry.get("moonset_start_utc"),
                entry.get("moonset_end_utc"),
                prefix="moonset",
            )
            clear_win = parse_half_open_interval(
                entry.get("clear_start_utc"),
                entry.get("clear_end_utc"),
                prefix="clear",
            )
        except DarkSkyDomainError as exc:
            quarantined.append(
                QuarantinedCamp(
                    camp_id=camp_id,
                    name=name,
                    terrain=terrain,
                    bortle_class=raw_bortle,
                    reason_code=exc.code,
                    detail=exc.message,
                )
            )
            continue

        try:
            sqm_mag = _coerce_finite_float(entry.get("sqm_mag"), "sqm_mag")
            cloud_cover = _coerce_finite_float(entry.get("cloud_cover_idx"), "cloud_cover_idx")
            seeing = _coerce_finite_float(entry.get("seeing_arcsec"), "seeing_arcsec")
            horizon_deg = _coerce_finite_float(entry.get("horizon_clearance_deg", 75.0), "horizon_clearance_deg")
            wind_mps = _coerce_finite_float(entry.get("wind_gust_mps", 4.0), "wind_gust_mps")
            elevation_m = _coerce_finite_float(entry.get("elevation_m", 500.0), "elevation_m")
        except ValueError as exc:
            quarantined.append(
                QuarantinedCamp(
                    camp_id=camp_id,
                    name=name,
                    terrain=terrain,
                    bortle_class=raw_bortle,
                    reason_code="ERR_NON_FINITE_TELEMETRY",
                    detail=str(exc),
                )
            )
            continue

        if raw_bortle > expedition.max_bortle_class:
            quarantined.append(
                QuarantinedCamp(
                    camp_id=camp_id,
                    name=name,
                    terrain=terrain,
                    bortle_class=raw_bortle,
                    reason_code="ERR_BORTLE_EXCEEDS_LIMIT",
                    detail=(
                        f"Camp Bortle {raw_bortle} exceeds expedition max_bortle_class "
                        f"{expedition.max_bortle_class}"
                    ),
                )
            )
            continue

        eligible.append(
            CampTelemetry(
                camp_id=camp_id,
                name=name,
                terrain=terrain,
                bortle_class=raw_bortle,
                sqm_mag=sqm_mag,
                cloud_cover_idx=cloud_cover,
                seeing_arcsec=seeing,
                horizon_clearance_deg=horizon_deg,
                wind_gust_mps=wind_mps,
                moonset_window=moonset_win,
                clear_window=clear_win,
                elevation_m=elevation_m,
                is_padding=bool(entry.get("is_padding", False)),
            )
        )

    return eligible, quarantined
