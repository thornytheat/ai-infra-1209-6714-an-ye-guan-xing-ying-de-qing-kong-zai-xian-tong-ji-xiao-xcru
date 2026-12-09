"""SQLite WAL slate archive persistence and atomic JSON export helpers."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stargaze_camp_rank.astro_rank_log.contracts import (
    ArchivedSlateRecord,
    CampDecisionRecord,
)
from stargaze_camp_rank.core import (
    DarkSkyDomainError,
    DarkSkyWalStore,
    atomic_write_json,
)


def persist_slate_run(
    store: DarkSkyWalStore,
    expedition_id: str,
    config_hash: str,
    policy_version: int,
    pool_status: str,
    final_slate: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
    metrics: dict[str, Any],
    decisions: list[CampDecisionRecord],
    export_path: str | Path | None = None,
) -> ArchivedSlateRecord:
    """Persist slate run and per-camp decisions in SQLite WAL, then optionally export JSON."""
    if not expedition_id.strip():
        raise DarkSkyDomainError("ERR_INVALID_EXPEDITION", "expedition_id cannot be empty", 400)
    if not config_hash.strip():
        raise DarkSkyDomainError("ERR_MISSING_CONFIG_HASH", "config_hash cannot be empty", 400)

    run_id = f"RUN-{uuid.uuid4().hex[:12].upper()}"
    created_at_utc = datetime.now(timezone.utc).isoformat()

    with store.immediate_transaction() as conn:
        conn.execute(
            """
            INSERT INTO astro_slate_runs
                (run_id, expedition_id, config_hash, policy_version, pool_status,
                 slate_json, excluded_json, metrics_json, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                run_id,
                expedition_id,
                config_hash,
                policy_version,
                pool_status,
                json.dumps(final_slate, ensure_ascii=False, sort_keys=True),
                json.dumps(excluded, ensure_ascii=False, sort_keys=True),
                json.dumps(metrics, ensure_ascii=False, sort_keys=True),
                created_at_utc,
            ),
        )
        for dec in decisions:
            conn.execute(
                """
                INSERT INTO astro_camp_decisions
                    (run_id, camp_id, terrain, bortle_class, disposition,
                     reason_code, final_score, clear_overlap_minutes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    run_id,
                    dec.camp_id,
                    dec.terrain,
                    dec.bortle_class,
                    dec.disposition,
                    dec.reason_code,
                    dec.final_score,
                    dec.clear_overlap_minutes,
                ),
            )

    record = ArchivedSlateRecord(
        run_id=run_id,
        expedition_id=expedition_id,
        config_hash=config_hash,
        policy_version=policy_version,
        pool_status=pool_status,
        is_current_policy=True,
        final_slate=final_slate,
        excluded=excluded,
        metrics=metrics,
        created_at_utc=created_at_utc,
    )
    if export_path is not None:
        export_status = atomic_write_json(export_path, record.to_dict())
        record = ArchivedSlateRecord(
            run_id=record.run_id,
            expedition_id=record.expedition_id,
            config_hash=record.config_hash,
            policy_version=record.policy_version,
            pool_status=record.pool_status,
            is_current_policy=record.is_current_policy,
            final_slate=record.final_slate,
            excluded=record.excluded,
            metrics=record.metrics,
            created_at_utc=record.created_at_utc,
            export_status=export_status,
        )
    return record


def fetch_slate_runs(
    store: DarkSkyWalStore,
    active_config_hash: str,
    limit: int = 20,
    expedition_id: str | None = None,
) -> list[ArchivedSlateRecord]:
    """Query persisted slate runs ordered newest first, marking policy hash currency."""
    bounded_limit = max(1, min(200, int(limit)))
    with store.read_connection() as conn:
        if expedition_id:
            rows = conn.execute(
                """
                SELECT * FROM astro_slate_runs
                WHERE expedition_id = ?
                ORDER BY created_at_utc DESC, rowid DESC
                LIMIT ?;
                """,
                (expedition_id, bounded_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM astro_slate_runs
                ORDER BY created_at_utc DESC, rowid DESC
                LIMIT ?;
                """,
                (bounded_limit,),
            ).fetchall()

    results: list[ArchivedSlateRecord] = []
    for row in rows:
        row_hash = str(row["config_hash"])
        results.append(
            ArchivedSlateRecord(
                run_id=str(row["run_id"]),
                expedition_id=str(row["expedition_id"]),
                config_hash=row_hash,
                policy_version=int(row["policy_version"]),
                pool_status=str(row["pool_status"]),
                is_current_policy=(row_hash == active_config_hash),
                final_slate=json.loads(row["slate_json"]),
                excluded=json.loads(row["excluded_json"]),
                metrics=json.loads(row["metrics_json"]),
                created_at_utc=str(row["created_at_utc"]),
            )
        )
    return results
