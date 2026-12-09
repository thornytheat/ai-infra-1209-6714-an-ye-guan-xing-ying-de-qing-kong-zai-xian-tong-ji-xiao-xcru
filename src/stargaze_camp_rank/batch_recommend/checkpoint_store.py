"""SQLite checkpoint and session governance for split-batch recommendation.

Two durability goals support the rollback / late-correction scenario:

* ``batch_slice_artifacts`` is a **content-addressed** map-stage cache keyed by
  expedition fingerprint + policy config hash + slice digest.  When a concurrent
  rollback restores a policy version whose map artifacts were already computed
  (or a slice is replayed after an interruption), only the cheap global merge has
  to rerun instead of recomputing the whole thousand-camp batch inside the
  observation window.
* ``batch_recommend_sessions`` tracks session progress and the exact policy /
  forecast revision a produced list is bound to, so stale lists can be fenced
  from the live serving path.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Any

from stargaze_camp_rank.core import DarkSkyWalStore

_DDL = """
CREATE TABLE IF NOT EXISTS batch_recommend_sessions (
    session_id TEXT PRIMARY KEY,
    expedition_id TEXT NOT NULL,
    expedition_fingerprint TEXT NOT NULL,
    pinned_policy_version INTEGER NOT NULL,
    pinned_config_hash TEXT NOT NULL,
    forecast_revision_seq INTEGER NOT NULL DEFAULT 0,
    forecast_digest TEXT,
    batch_size INTEGER NOT NULL,
    order_mode TEXT NOT NULL,
    total_camps INTEGER NOT NULL DEFAULT 0,
    slice_count INTEGER NOT NULL DEFAULT 0,
    completed_slice_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    result_json TEXT,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_slice_artifacts (
    artifact_key TEXT PRIMARY KEY,
    session_id TEXT,
    expedition_fingerprint TEXT NOT NULL,
    policy_config_hash TEXT NOT NULL,
    slice_digest TEXT NOT NULL,
    slice_index INTEGER NOT NULL,
    artifact_json TEXT NOT NULL,
    ood_json TEXT NOT NULL DEFAULT '[]',
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS forecast_revision_journal (
    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    expedition_id TEXT,
    revision_seq INTEGER NOT NULL,
    camp_id TEXT NOT NULL,
    action TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class BatchGovernanceStore:
    """Thin persistence layer over the shared ``DarkSkyWalStore`` WAL database."""

    def __init__(self, store: DarkSkyWalStore) -> None:
        self.store = store
        self._lock = threading.RLock()
        with self.store.read_connection() as conn:
            conn.executescript(_DDL)

    # ------------------------------------------------------------------ sessions
    def upsert_session(self, session: dict[str, Any]) -> None:
        now = _now_iso()
        with self.store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO batch_recommend_sessions
                    (session_id, expedition_id, expedition_fingerprint,
                     pinned_policy_version, pinned_config_hash, forecast_revision_seq,
                     forecast_digest, batch_size, order_mode, total_camps, slice_count,
                     completed_slice_count, status, result_json, created_at_utc, updated_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    pinned_policy_version=excluded.pinned_policy_version,
                    pinned_config_hash=excluded.pinned_config_hash,
                    forecast_revision_seq=excluded.forecast_revision_seq,
                    forecast_digest=excluded.forecast_digest,
                    completed_slice_count=excluded.completed_slice_count,
                    status=excluded.status,
                    result_json=excluded.result_json,
                    updated_at_utc=excluded.updated_at_utc;
                """,
                (
                    session["session_id"],
                    session["expedition_id"],
                    session["expedition_fingerprint"],
                    int(session["pinned_policy_version"]),
                    session["pinned_config_hash"],
                    int(session.get("forecast_revision_seq", 0)),
                    session.get("forecast_digest"),
                    int(session["batch_size"]),
                    session["order_mode"],
                    int(session.get("total_camps", 0)),
                    int(session.get("slice_count", 0)),
                    int(session.get("completed_slice_count", 0)),
                    session["status"],
                    json.dumps(session.get("result"), ensure_ascii=False, sort_keys=True)
                    if session.get("result") is not None
                    else None,
                    session.get("created_at_utc", now),
                    now,
                ),
            )

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self.store.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM batch_recommend_sessions WHERE session_id = ?;",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["result"] = json.loads(data.pop("result_json")) if data.get("result_json") else None
        return data

    def latest_session_for_expedition(self, expedition_id: str) -> dict[str, Any] | None:
        with self.store.read_connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM batch_recommend_sessions
                WHERE expedition_id = ? AND status = 'COMPLETED'
                ORDER BY updated_at_utc DESC, rowid DESC LIMIT 1;
                """,
                (expedition_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["result"] = json.loads(data.pop("result_json")) if data.get("result_json") else None
        return data

    # ------------------------------------------------------------- slice artifacts
    @staticmethod
    def artifact_key(expedition_fingerprint: str, policy_config_hash: str, slice_digest: str) -> str:
        return f"{expedition_fingerprint}|{policy_config_hash}|{slice_digest}"

    def put_slice_artifacts(
        self,
        *,
        session_id: str,
        expedition_fingerprint: str,
        policy_config_hash: str,
        slice_digest: str,
        slice_index: int,
        artifacts: list[dict[str, Any]],
        ood_records: list[dict[str, Any]],
    ) -> str:
        key = self.artifact_key(expedition_fingerprint, policy_config_hash, slice_digest)
        with self.store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO batch_slice_artifacts
                    (artifact_key, session_id, expedition_fingerprint, policy_config_hash,
                     slice_digest, slice_index, artifact_json, ood_json, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(artifact_key) DO UPDATE SET
                    session_id=excluded.session_id,
                    slice_index=excluded.slice_index,
                    artifact_json=excluded.artifact_json,
                    ood_json=excluded.ood_json,
                    created_at_utc=excluded.created_at_utc;
                """,
                (
                    key,
                    session_id,
                    expedition_fingerprint,
                    policy_config_hash,
                    slice_digest,
                    int(slice_index),
                    json.dumps(artifacts, ensure_ascii=False, sort_keys=True),
                    json.dumps(ood_records, ensure_ascii=False, sort_keys=True),
                    _now_iso(),
                ),
            )
        return key

    def get_slice_artifacts(
        self,
        *,
        expedition_fingerprint: str,
        policy_config_hash: str,
        slice_digest: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
        key = self.artifact_key(expedition_fingerprint, policy_config_hash, slice_digest)
        with self.store.read_connection() as conn:
            row = conn.execute(
                "SELECT artifact_json, ood_json FROM batch_slice_artifacts WHERE artifact_key = ?;",
                (key,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["artifact_json"]), json.loads(row["ood_json"])

    # ----------------------------------------------------------- forecast journal
    def record_forecast_revisions(
        self,
        expedition_id: str | None,
        revisions: list[dict[str, Any]],
    ) -> int:
        if not revisions:
            return 0
        with self.store.immediate_transaction() as conn:
            for rev in revisions:
                conn.execute(
                    """
                    INSERT INTO forecast_revision_journal
                        (expedition_id, revision_seq, camp_id, action, payload_json, created_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        expedition_id,
                        int(rev.get("seq", 0)),
                        str(rev["camp_id"]),
                        str(rev["action"]),
                        json.dumps(rev, ensure_ascii=False, sort_keys=True),
                        _now_iso(),
                    ),
                )
        return len(revisions)
