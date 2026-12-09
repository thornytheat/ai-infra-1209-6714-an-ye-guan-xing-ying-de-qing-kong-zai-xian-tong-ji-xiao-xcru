"""Data contracts for versioned dark-sky ranking policies and optimistic locking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DarkSkyPolicySnapshot:
    """Active or historical dark-sky scoring, diversity, and window policy snapshot."""

    version: int
    policy_id: str
    config_hash: str
    temperature: float
    ood_energy_threshold: float
    welford_eps: float
    feature_weights: dict[str, float]
    terrain_weights: dict[str, float]
    sliding_window: dict[str, int]
    clear_window_decay: dict[str, float]
    calibration_priors: dict[str, dict[str, float]]
    created_at_utc: str
    note: str = ""

    def to_payload_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "temperature": self.temperature,
            "ood_energy_threshold": self.ood_energy_threshold,
            "welford_eps": self.welford_eps,
            "feature_weights": dict(self.feature_weights),
            "terrain_weights": dict(self.terrain_weights),
            "sliding_window": dict(self.sliding_window),
            "clear_window_decay": dict(self.clear_window_decay),
            "calibration_priors": {k: dict(v) for k, v in self.calibration_priors.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.to_payload_dict()
        data.update(
            {
                "version": self.version,
                "config_hash": self.config_hash,
                "created_at_utc": self.created_at_utc,
                "note": self.note,
            }
        )
        return data


@dataclass(frozen=True)
class PolicyPublishRequest:
    """Optimistic-locked policy publish request payload."""

    expected_version: int
    policy_payload: dict[str, Any]
    note: str = ""


@dataclass(frozen=True)
class PolicyRollbackRequest:
    """Optimistic-locked policy rollback request payload."""

    expected_version: int
    target_version: int
    note: str = ""


@dataclass(frozen=True)
class PolicyTransitionResult:
    """Result of policy publish or rollback including cache invalidation report."""

    action: str
    previous_version: int
    active_version: int
    previous_config_hash: str
    active_config_hash: str
    snapshot: DarkSkyPolicySnapshot
    invalidation_event: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "previous_version": self.previous_version,
            "active_version": self.active_version,
            "previous_config_hash": self.previous_config_hash,
            "active_config_hash": self.active_config_hash,
            "snapshot": self.snapshot.to_dict(),
            "invalidation_event": dict(self.invalidation_event),
        }
