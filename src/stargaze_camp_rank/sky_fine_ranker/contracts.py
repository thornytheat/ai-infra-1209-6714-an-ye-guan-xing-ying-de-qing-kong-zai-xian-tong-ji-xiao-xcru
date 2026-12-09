"""Data contracts for fine-ranked dark-sky camps and OOD rejection records."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class FineRankedCamp:
    """In-distribution camp candidate with calibrated softmax score and free energy."""

    camp_id: str
    name: str
    terrain: str
    bortle_class: int
    raw_logit: float
    calibrated_prob: float
    decimal_prob: Decimal
    free_energy: float
    channel_logits: tuple[float, float, float, float]
    moonset_start_epoch: int
    moonset_end_epoch: int
    clear_start_epoch: int
    clear_end_epoch: int
    moonset_start_iso: str
    moonset_end_iso: str
    clear_start_iso: str
    clear_end_iso: str
    sqm_mag: float
    cloud_cover_idx: float
    seeing_arcsec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "name": self.name,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "raw_logit": round(self.raw_logit, 9),
            "calibrated_prob": round(self.calibrated_prob, 9),
            "decimal_prob": str(self.decimal_prob),
            "free_energy": round(self.free_energy, 9),
            "channel_logits": [round(x, 6) for x in self.channel_logits],
            "sqm_mag": self.sqm_mag,
            "cloud_cover_idx": self.cloud_cover_idx,
            "seeing_arcsec": self.seeing_arcsec,
        }


@dataclass(frozen=True)
class OodRejectedCamp:
    """Camp candidate rejected by Helmholtz free-energy or physical sensor bounds."""

    camp_id: str
    name: str
    terrain: str
    bortle_class: int
    free_energy: float
    threshold: float
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "name": self.name,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "free_energy": round(self.free_energy, 9),
            "threshold": self.threshold,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FineRankingResult:
    """Fine-ranking output containing accepted camps, OOD rejections, and cache status."""

    config_hash: str
    policy_version: int
    ranked_camps: tuple[FineRankedCamp, ...]
    ood_rejected: tuple[OodRejectedCamp, ...]
    decimal_prob_sum: Decimal
    cache_hit: bool
    padding_ignored: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "ranked_count": len(self.ranked_camps),
            "ood_rejected_count": len(self.ood_rejected),
            "decimal_prob_sum": str(self.decimal_prob_sum),
            "cache_hit": self.cache_hit,
            "padding_ignored": self.padding_ignored,
            "ranked_camps": [c.to_dict() for c in self.ranked_camps],
            "ood_rejected": [o.to_dict() for o in self.ood_rejected],
        }
