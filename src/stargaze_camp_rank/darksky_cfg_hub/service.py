"""Public service facade for dark-sky policy governance and config-hash propagation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stargaze_camp_rank.core import (
    DarkSkyDomainError,
    DarkSkyWalStore,
    assert_acyclic_pipeline,
)
from stargaze_camp_rank.darksky_cfg_hub.contracts import (
    DarkSkyPolicySnapshot,
    PolicyPublishRequest,
    PolicyRollbackRequest,
    PolicyTransitionResult,
)
from stargaze_camp_rank.darksky_cfg_hub.policy_registry import (
    _row_to_snapshot,
    ensure_seed_policy,
    load_default_policy_dict,
    publish_policy_version,
    rollback_policy_version,
)


def load_default_policy_payload(config_dir: str | Path | None = None) -> dict[str, Any]:
    """Return baseline policy payload from configs directory."""
    return load_default_policy_dict(config_dir=config_dir)


class DarkSkyCfgHubService:
    """Versioned policy governance service backed by SQLite WAL."""

    DEFAULT_STAGE_DAG: dict[str, list[str]] = {
        "astro_ctx_prep": ["bortle_welford", "moonset_rerank"],
        "bortle_welford": ["sky_fine_ranker"],
        "darksky_cfg_hub": ["sky_fine_ranker", "moonset_rerank", "astro_rank_log"],
        "sky_fine_ranker": ["terrain_div_mix"],
        "terrain_div_mix": ["moonset_rerank"],
        "moonset_rerank": ["astro_rank_log"],
        "astro_rank_log": [],
    }

    def __init__(self, store: DarkSkyWalStore, config_dir: str | Path | None = None) -> None:
        self.store = store
        self.config_dir = config_dir
        seed_payload = load_default_policy_dict(config_dir=config_dir)
        ensure_seed_policy(self.store, seed_payload)

    def get_active_policy(self) -> DarkSkyPolicySnapshot:
        with self.store.read_connection() as conn:
            row = conn.execute(
                """
                SELECT pv.*
                FROM policy_versions pv
                JOIN policy_active_pointer ptr ON pv.version = ptr.active_version
                WHERE ptr.singleton_id = 1;
                """
            ).fetchone()
        if row is None:
            raise DarkSkyDomainError("ERR_POLICY_NOT_INITIALIZED", "No active policy found", 500)
        return _row_to_snapshot(row)

    def list_versions(self) -> list[DarkSkyPolicySnapshot]:
        with self.store.read_connection() as conn:
            rows = conn.execute("SELECT * FROM policy_versions ORDER BY version ASC;").fetchall()
        return [_row_to_snapshot(row) for row in rows]

    def publish(self, request: PolicyPublishRequest) -> PolicyTransitionResult:
        return publish_policy_version(
            store=self.store,
            raw_payload=request.policy_payload,
            expected_version=request.expected_version,
            note=request.note,
        )

    def rollback(self, request: PolicyRollbackRequest) -> PolicyTransitionResult:
        return rollback_policy_version(
            store=self.store,
            target_version=request.target_version,
            expected_version=request.expected_version,
            note=request.note,
        )

    def list_invalidation_journal(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT previous_hash, new_hash, previous_version, new_version,
                       reason, invalidated_modules_json, recorded_at_utc
                FROM cache_invalidation_journal
                ORDER BY id DESC
                LIMIT ?;
                """,
                (max(1, limit),),
            ).fetchall()
        return [
            {
                "previous_hash": row["previous_hash"],
                "new_hash": row["new_hash"],
                "previous_version": int(row["previous_version"]),
                "new_version": int(row["new_version"]),
                "reason": row["reason"],
                "invalidated_modules": json.loads(row["invalidated_modules_json"]),
                "recorded_at_utc": row["recorded_at_utc"],
            }
            for row in rows
        ]

    def verify_stage_graph(self, custom_edges: dict[str, list[str]] | None = None) -> list[str]:
        """Verify pipeline DAG has no cycles using iterative Tarjan SCC check."""
        graph = custom_edges if custom_edges is not None else self.DEFAULT_STAGE_DAG
        return assert_acyclic_pipeline(graph)
