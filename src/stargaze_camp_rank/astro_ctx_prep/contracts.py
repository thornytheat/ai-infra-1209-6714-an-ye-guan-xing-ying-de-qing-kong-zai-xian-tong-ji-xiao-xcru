"""Data contracts for expedition context, camp telemetry, and half-open UTC intervals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SUPPORTED_TERRAINS: tuple[str, ...] = ("alpine", "desert", "plateau", "coastal")
BORTLE_LIMIT_RANGE: tuple[int, int] = (1, 9)


@dataclass(frozen=True)
class HalfOpenUtcInterval:
    """Strict half-open UTC interval [start_epoch, end_epoch)."""

    start_epoch: int
    end_epoch: int
    start_iso: str
    end_iso: str

    def duration_seconds(self) -> int:
        return max(0, self.end_epoch - self.start_epoch)

    def duration_minutes(self) -> float:
        return self.duration_seconds() / 60.0

    def contains_epoch(self, epoch: int) -> bool:
        return self.start_epoch <= epoch < self.end_epoch

    def is_adjacent_to(self, other: HalfOpenUtcInterval) -> bool:
        return self.end_epoch == other.start_epoch or other.end_epoch == self.start_epoch

    def intersect(self, other: HalfOpenUtcInterval) -> HalfOpenUtcInterval | None:
        start = max(self.start_epoch, other.start_epoch)
        end = min(self.end_epoch, other.end_epoch)
        if start >= end:
            return None
        start_iso = self.start_iso if start == self.start_epoch else other.start_iso
        end_iso = self.end_iso if end == self.end_epoch else other.end_iso
        return HalfOpenUtcInterval(
            start_epoch=start,
            end_epoch=end,
            start_iso=start_iso,
            end_iso=end_iso,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_epoch": self.start_epoch,
            "end_epoch": self.end_epoch,
            "start_iso": self.start_iso,
            "end_iso": self.end_iso,
            "duration_minutes": round(self.duration_minutes(), 3),
        }


@dataclass(frozen=True)
class ExpeditionContext:
    """Validated stargazer expedition query parameters."""

    expedition_id: str
    observer_name: str
    max_bortle_class: int
    aperture_mm: float
    preferred_terrains: tuple[str, ...]
    obs_window: HalfOpenUtcInterval
    slate_size: int
    raw_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "expedition_id": self.expedition_id,
            "observer_name": self.observer_name,
            "max_bortle_class": self.max_bortle_class,
            "aperture_mm": self.aperture_mm,
            "preferred_terrains": list(self.preferred_terrains),
            "obs_window": self.obs_window.to_dict(),
            "slate_size": self.slate_size,
            "raw_fingerprint": self.raw_fingerprint,
        }


@dataclass(frozen=True)
class CampTelemetry:
    """Normalized dark-sky camp telemetry record ready for scoring."""

    camp_id: str
    name: str
    terrain: str
    bortle_class: int
    sqm_mag: float
    cloud_cover_idx: float
    seeing_arcsec: float
    horizon_clearance_deg: float
    wind_gust_mps: float
    moonset_window: HalfOpenUtcInterval
    clear_window: HalfOpenUtcInterval
    elevation_m: float
    is_padding: bool = False

    def feature_vector(self) -> tuple[float, float, float, float, float]:
        return (
            self.sqm_mag,
            self.cloud_cover_idx,
            self.seeing_arcsec,
            self.horizon_clearance_deg,
            self.wind_gust_mps,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "name": self.name,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "sqm_mag": self.sqm_mag,
            "cloud_cover_idx": self.cloud_cover_idx,
            "seeing_arcsec": self.seeing_arcsec,
            "horizon_clearance_deg": self.horizon_clearance_deg,
            "wind_gust_mps": self.wind_gust_mps,
            "moonset_window": self.moonset_window.to_dict(),
            "clear_window": self.clear_window.to_dict(),
            "elevation_m": self.elevation_m,
            "is_padding": self.is_padding,
        }


@dataclass(frozen=True)
class QuarantinedCamp:
    """Camp candidate filtered or isolated with explicit diagnostic reason code."""

    camp_id: str
    name: str
    terrain: str
    bortle_class: int
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "name": self.name,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class PreparedExpeditionBundle:
    """Output of expedition context & candidate preprocessing."""

    expedition: ExpeditionContext
    eligible_camps: tuple[CampTelemetry, ...]
    quarantined_camps: tuple[QuarantinedCamp, ...]
    bundle_digest: str
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "expedition": self.expedition.to_dict(),
            "eligible_count": len(self.eligible_camps),
            "quarantined_count": len(self.quarantined_camps),
            "eligible_camps": [camp.to_dict() for camp in self.eligible_camps],
            "quarantined_camps": [q.to_dict() for q in self.quarantined_camps],
            "bundle_digest": self.bundle_digest,
            "warnings": list(self.warnings),
        }
