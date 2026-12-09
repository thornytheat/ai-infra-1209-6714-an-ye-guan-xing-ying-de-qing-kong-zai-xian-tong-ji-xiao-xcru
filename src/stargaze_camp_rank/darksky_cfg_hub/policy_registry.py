"""SQLite WAL policy validation, optimistic publish/rollback, and hash propagation."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stargaze_camp_rank.core import (
    DarkSkyDomainError,
    DarkSkyWalStore,
    canonical_config_hash,
)
from stargaze_camp_rank.darksky_cfg_hub.contracts import (
    DarkSkyPolicySnapshot,
    PolicyTransitionResult,
)

REQUIRED_FEATURES = (
    "sqm_mag",
    "cloud_cover_idx",
    "seeing_arcsec",
    "horizon_clearance_deg",
    "wind_gust_mps",
)
REQUIRED_TERRAINS = ("alpine", "desert", "plateau", "coastal")


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "configs"


def load_default_policy_dict(config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load baseline policy JSON from configs/darksky_weights.json."""
    cfg_root = Path(config_dir) if config_dir is not None else _default_config_dir()
    weights_file = cfg_root / "darksky_weights.json"
    if not weights_file.exists():
        raise DarkSkyDomainError(
            code="ERR_MISSING_DEFAULT_CONFIG",
            message=f"Default config file not found: {weights_file}",
            http_status=500,
        )
    with weights_file.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_policy_payload(raw_payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize policy parameters before canonical hashing."""
    if not isinstance(raw_payload, dict):
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "Policy payload must be a JSON object", 400)

    policy_id = str(raw_payload.get("policy_id", "")).strip()
    if not policy_id:
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "policy_id must be non-empty", 400)

    temperature = float(raw_payload.get("temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "temperature must be positive finite", 400)

    ood_threshold = float(raw_payload.get("ood_energy_threshold", -1.45))
    if not math.isfinite(ood_threshold):
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "ood_energy_threshold must be finite", 400)

    welford_eps = float(raw_payload.get("welford_eps", 1e-8))
    if not math.isfinite(welford_eps) or welford_eps <= 0.0:
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "welford_eps must be positive finite", 400)

    raw_fw = raw_payload.get("feature_weights")
    if not isinstance(raw_fw, dict):
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "feature_weights must be a JSON object", 400)
    feature_weights: dict[str, float] = {}
    for fname in REQUIRED_FEATURES:
        if fname not in raw_fw:
            raise DarkSkyDomainError("ERR_INVALID_POLICY", f"Missing feature weight '{fname}'", 400)
        val = float(raw_fw[fname])
        if not math.isfinite(val):
            raise DarkSkyDomainError("ERR_INVALID_POLICY", f"Weight '{fname}' must be finite", 400)
        feature_weights[fname] = val

    raw_tw = raw_payload.get("terrain_weights")
    if not isinstance(raw_tw, dict):
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "terrain_weights must be a JSON object", 400)
    terrain_weights: dict[str, float] = {}
    for tname in REQUIRED_TERRAINS:
        val = float(raw_tw.get(tname, 0.0))
        if not math.isfinite(val) or val < 0.0:
            raise DarkSkyDomainError("ERR_INVALID_POLICY", f"Invalid terrain weight for '{tname}'", 400)
        terrain_weights[tname] = val
    if sum(terrain_weights.values()) <= 0.0:
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "terrain_weights sum must be > 0", 400)

    raw_sw = raw_payload.get("sliding_window", {})
    if not isinstance(raw_sw, dict):
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "sliding_window must be a JSON object", 400)
    window_size = int(raw_sw.get("window_size", 3))
    max_same_terrain = int(raw_sw.get("max_same_terrain", 1))
    max_same_bortle = int(raw_sw.get("max_same_bortle", 2))
    if window_size < 1 or max_same_terrain < 1 or max_same_bortle < 1:
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "sliding_window caps must be >= 1", 400)

    raw_decay = raw_payload.get("clear_window_decay", {})
    if not isinstance(raw_decay, dict):
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "clear_window_decay must be a JSON object", 400)
    half_life = float(raw_decay.get("half_life_minutes", 90.0))
    min_overlap = float(raw_decay.get("min_overlap_minutes", 30.0))
    blend_alpha = float(raw_decay.get("decay_blend_alpha", 0.42))
    if not math.isfinite(half_life) or half_life <= 0.0:
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "half_life_minutes must be > 0", 400)
    if not math.isfinite(min_overlap) or min_overlap < 0.0:
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "min_overlap_minutes must be >= 0", 400)
    if not math.isfinite(blend_alpha) or not (0.0 <= blend_alpha <= 1.0):
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "decay_blend_alpha must be in [0, 1]", 400)

    raw_priors = raw_payload.get("calibration_priors")
    if not isinstance(raw_priors, dict):
        raise DarkSkyDomainError("ERR_INVALID_POLICY", "calibration_priors must be a JSON object", 400)
    calibration_priors: dict[str, dict[str, float]] = {}
    for fname in REQUIRED_FEATURES:
        p = raw_priors.get(fname)
        if not isinstance(p, dict):
            raise DarkSkyDomainError("ERR_INVALID_POLICY", f"Missing calibration prior '{fname}'", 400)
        mean_v = float(p.get("mean", 0.0))
        std_v = float(p.get("std", 1.0))
        if not math.isfinite(mean_v) or not math.isfinite(std_v) or std_v < 0.0:
            raise DarkSkyDomainError("ERR_INVALID_POLICY", f"Invalid calibration prior '{fname}'", 400)
        calibration_priors[fname] = {"mean": mean_v, "std": std_v}

    return {
        "policy_id": policy_id,
        "temperature": temperature,
        "ood_energy_threshold": ood_threshold,
        "welford_eps": welford_eps,
        "feature_weights": feature_weights,
        "terrain_weights": terrain_weights,
        "sliding_window": {
            "window_size": window_size,
            "max_same_terrain": max_same_terrain,
            "max_same_bortle": max_same_bortle,
        },
        "clear_window_decay": {
            "half_life_minutes": half_life,
            "min_overlap_minutes": min_overlap,
            "decay_blend_alpha": blend_alpha,
        },
        "calibration_priors": calibration_priors,
    }


def _row_to_snapshot(row: Any) -> DarkSkyPolicySnapshot:
    payload = json.loads(row["payload_json"])
    return DarkSkyPolicySnapshot(
        version=int(row["version"]),
        policy_id=str(row["policy_id"]),
        config_hash=str(row["config_hash"]),
        temperature=float(payload["temperature"]),
        ood_energy_threshold=float(payload["ood_energy_threshold"]),
        welford_eps=float(payload["welford_eps"]),
        feature_weights={k: float(v) for k, v in payload["feature_weights"].items()},
        terrain_weights={k: float(v) for k, v in payload["terrain_weights"].items()},
        sliding_window={k: int(v) for k, v in payload["sliding_window"].items()},
        clear_window_decay={k: float(v) for k, v in payload["clear_window_decay"].items()},
        calibration_priors={
            k: {sk: float(sv) for sk, sv in v.items()}
            for k, v in payload["calibration_priors"].items()
        },
        created_at_utc=str(row["created_at_utc"]),
        note=str(row["note"]),
    )


def ensure_seed_policy(store: DarkSkyWalStore, seed_payload: dict[str, Any]) -> DarkSkyPolicySnapshot:
    """Seed initial v1 policy atomically if store has no active pointer yet."""
    normalized = validate_policy_payload(seed_payload)
    cfg_hash = canonical_config_hash(normalized)
    now_iso = datetime.now(timezone.utc).isoformat()

    with store.immediate_transaction() as conn:
        ptr = conn.execute(
            "SELECT active_version FROM policy_active_pointer WHERE singleton_id = 1;"
        ).fetchone()
        if ptr is None:
            conn.execute(
                """
                INSERT INTO policy_versions
                    (version, policy_id, config_hash, payload_json, parent_version, note, created_at_utc)
                VALUES (?, ?, ?, ?, NULL, ?, ?);
                """,
                (1, normalized["policy_id"], cfg_hash, json.dumps(normalized, sort_keys=True), "seed", now_iso),
            )
            conn.execute(
                """
                INSERT INTO policy_active_pointer
                    (singleton_id, active_version, active_config_hash, updated_at_utc)
                VALUES (1, 1, ?, ?);
                """,
                (cfg_hash, now_iso),
            )
        row = conn.execute(
            """
            SELECT pv.*
            FROM policy_versions pv
            JOIN policy_active_pointer ptr ON pv.version = ptr.active_version
            WHERE ptr.singleton_id = 1;
            """
        ).fetchone()
    snapshot = _row_to_snapshot(row)
    cur_hash, _ = store.invalidation_registry.current_state()
    if cur_hash != snapshot.config_hash:
        store.invalidation_registry.propagate(snapshot.config_hash, snapshot.version, reason="seed_sync")
    return snapshot


def publish_policy_version(
    store: DarkSkyWalStore,
    raw_payload: dict[str, Any],
    expected_version: int,
    note: str = "",
) -> PolicyTransitionResult:
    """Publish a new policy version using BEGIN IMMEDIATE optimistic version locking."""
    normalized = validate_policy_payload(raw_payload)
    new_hash = canonical_config_hash(normalized)
    now_iso = datetime.now(timezone.utc).isoformat()

    with store.immediate_transaction() as conn:
        ptr = conn.execute(
            "SELECT active_version, active_config_hash FROM policy_active_pointer WHERE singleton_id = 1;"
        ).fetchone()
        if ptr is None:
            raise DarkSkyDomainError("ERR_POLICY_NOT_INITIALIZED", "No active policy initialized", 500)
        current_version = int(ptr["active_version"])
        previous_hash = str(ptr["active_config_hash"])
        if current_version != expected_version:
            raise DarkSkyDomainError(
                code="ERR_STALE_POLICY_VERSION",
                message=(
                    f"Optimistic lock conflict: expected version {expected_version}, "
                    f"but active version is {current_version}"
                ),
                http_status=409,
                details={"expected_version": expected_version, "active_version": current_version},
            )
        max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS max_ver FROM policy_versions;").fetchone()
        new_version = int(max_row["max_ver"]) + 1
        conn.execute(
            """
            INSERT INTO policy_versions
                (version, policy_id, config_hash, payload_json, parent_version, note, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                new_version,
                normalized["policy_id"],
                new_hash,
                json.dumps(normalized, sort_keys=True),
                current_version,
                note or f"publish v{new_version}",
                now_iso,
            ),
        )
        conn.execute(
            """
            UPDATE policy_active_pointer
            SET active_version = ?, active_config_hash = ?, updated_at_utc = ?
            WHERE singleton_id = 1;
            """,
            (new_version, new_hash, now_iso),
        )
        row = conn.execute("SELECT * FROM policy_versions WHERE version = ?;", (new_version,)).fetchone()

    snapshot = _row_to_snapshot(row)
    inv_event = store.invalidation_registry.propagate(new_hash, new_version, reason="policy_publish")
    with store.immediate_transaction() as conn:
        conn.execute(
            """
            INSERT INTO cache_invalidation_journal
                (previous_hash, new_hash, previous_version, new_version, reason, invalidated_modules_json, recorded_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                previous_hash,
                new_hash,
                current_version,
                new_version,
                "policy_publish",
                json.dumps(inv_event["invalidated_modules"]),
                inv_event["recorded_at_utc"],
            ),
        )
    return PolicyTransitionResult(
        action="PUBLISH",
        previous_version=current_version,
        active_version=new_version,
        previous_config_hash=previous_hash,
        active_config_hash=new_hash,
        snapshot=snapshot,
        invalidation_event=inv_event,
    )


def rollback_policy_version(
    store: DarkSkyWalStore,
    target_version: int,
    expected_version: int,
    note: str = "",
) -> PolicyTransitionResult:
    """Rollback active pointer to target_version using BEGIN IMMEDIATE optimistic locking."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with store.immediate_transaction() as conn:
        ptr = conn.execute(
            "SELECT active_version, active_config_hash FROM policy_active_pointer WHERE singleton_id = 1;"
        ).fetchone()
        if ptr is None:
            raise DarkSkyDomainError("ERR_POLICY_NOT_INITIALIZED", "No active policy initialized", 500)
        current_version = int(ptr["active_version"])
        previous_hash = str(ptr["active_config_hash"])
        if current_version != expected_version:
            raise DarkSkyDomainError(
                code="ERR_STALE_POLICY_VERSION",
                message=(
                    f"Optimistic lock conflict on rollback: expected version {expected_version}, "
                    f"but active version is {current_version}"
                ),
                http_status=409,
                details={"expected_version": expected_version, "active_version": current_version},
            )
        target_row = conn.execute(
            "SELECT * FROM policy_versions WHERE version = ?;",
            (target_version,),
        ).fetchone()
        if target_row is None:
            raise DarkSkyDomainError(
                code="ERR_POLICY_VERSION_NOT_FOUND",
                message=f"Target policy version {target_version} does not exist",
                http_status=404,
                details={"target_version": target_version},
            )
        target_hash = str(target_row["config_hash"])
        conn.execute(
            """
            UPDATE policy_active_pointer
            SET active_version = ?, active_config_hash = ?, updated_at_utc = ?
            WHERE singleton_id = 1;
            """,
            (target_version, target_hash, now_iso),
        )

    snapshot = _row_to_snapshot(target_row)
    inv_event = store.invalidation_registry.propagate(
        target_hash,
        target_version,
        reason=f"policy_rollback:{note or target_version}",
    )
    with store.immediate_transaction() as conn:
        conn.execute(
            """
            INSERT INTO cache_invalidation_journal
                (previous_hash, new_hash, previous_version, new_version, reason, invalidated_modules_json, recorded_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                previous_hash,
                target_hash,
                current_version,
                target_version,
                "policy_rollback",
                json.dumps(inv_event["invalidated_modules"]),
                inv_event["recorded_at_utc"],
            ),
        )
    return PolicyTransitionResult(
        action="ROLLBACK",
        previous_version=current_version,
        active_version=target_version,
        previous_config_hash=previous_hash,
        active_config_hash=target_hash,
        snapshot=snapshot,
        invalidation_event=inv_event,
    )
