"""SQLite WAL storage, optimistic transaction locking, cycle detection, and cache invalidation."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator


class DarkSkyDomainError(Exception):
    """Structured domain error carrying a machine-readable error code and HTTP status."""

    def __init__(
        self,
        code: str,
        message: str,
        http_status: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "message": self.message,
            "http_status": self.http_status,
            "details": self.details,
        }


def canonical_config_hash(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest over canonicalized JSON configuration."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def detect_stage_cycles(edges: dict[str, list[str]]) -> list[list[str]]:
    """Run iterative Tarjan SCC detection to find cycles or self-loops without recursion."""
    nodes = set(edges.keys())
    for targets in edges.values():
        nodes.update(targets)

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    cycles: list[list[str]] = []

    for start in sorted(nodes):
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            node, next_idx = call_stack[-1]
            neighbors = edges.get(node, [])
            if next_idx < len(neighbors):
                call_stack[-1] = (node, next_idx + 1)
                nxt = neighbors[next_idx]
                if nxt not in indices:
                    indices[nxt] = index_counter
                    lowlink[nxt] = index_counter
                    index_counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    call_stack.append((nxt, 0))
                elif nxt in on_stack:
                    lowlink[node] = min(lowlink[node], indices[nxt])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[node])
                if lowlink[node] == indices[node]:
                    component: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.remove(member)
                        component.append(member)
                        if member == node:
                            break
                    component.reverse()
                    has_self_loop = len(component) == 1 and node in edges.get(node, [])
                    if len(component) > 1 or has_self_loop:
                        cycles.append(component)
    return cycles


def assert_acyclic_pipeline(edges: dict[str, list[str]]) -> list[str]:
    """Validate stage dependency graph is acyclic and return deterministic topological order."""
    cycles = detect_stage_cycles(edges)
    if cycles:
        raise DarkSkyDomainError(
            code="ERR_CYCLE_DETECTED",
            message=f"Dependency cycle detected across stages: {cycles[0]}",
            http_status=400,
            details={"cycles": cycles},
        )
    indegree: dict[str, int] = {}
    for src, targets in edges.items():
        indegree.setdefault(src, 0)
        for dst in targets:
            indegree[dst] = indegree.get(dst, 0) + 1
    ready = sorted(node for node, deg in indegree.items() if deg == 0)
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in edges.get(cur, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
                ready.sort()
    return order


class ConfigInvalidationRegistry:
    """Thread-safe registry propagating config_hash changes to downstream module caches."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_hash: str = ""
        self._active_version: int = 0
        self._listeners: dict[str, Callable[[str, int, str], int]] = {}
        self._events: list[dict[str, Any]] = []

    def register(self, module_name: str, callback: Callable[[str, int, str], int]) -> None:
        with self._lock:
            self._listeners[module_name] = callback

    def current_state(self) -> tuple[str, int]:
        with self._lock:
            return self._active_hash, self._active_version

    def propagate(self, new_hash: str, new_version: int, reason: str) -> dict[str, Any]:
        with self._lock:
            previous_hash = self._active_hash
            previous_version = self._active_version
            evicted_by_module: dict[str, int] = {}
            for module_name in sorted(self._listeners.keys()):
                evicted_count = self._listeners[module_name](new_hash, new_version, reason)
                evicted_by_module[module_name] = int(evicted_count)
            self._active_hash = new_hash
            self._active_version = new_version
            event = {
                "previous_hash": previous_hash,
                "new_hash": new_hash,
                "previous_version": previous_version,
                "new_version": new_version,
                "reason": reason,
                "invalidated_modules": list(evicted_by_module.keys()),
                "evicted_counts": evicted_by_module,
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            self._events.append(event)
            return event

    def recent_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            if limit <= 0:
                return []
            return list(self._events[-limit:])


def atomic_write_json(target_path: str | Path, data: Any) -> dict[str, Any]:
    """Atomically write JSON to target_path via temp file + os.replace with fallback status."""
    path = Path(target_path)
    payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    tmp_path: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, str(path))
        return {
            "status": "EXPORTED",
            "path": str(path),
            "bytes_written": len(payload.encode("utf-8")),
            "error_code": None,
        }
    except OSError as exc:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        return {
            "status": "FALLBACK_READONLY_PATH",
            "path": str(path),
            "bytes_written": 0,
            "error_code": "ERR_ARCHIVE_EXPORT_FALLBACK",
            "reason": f"{type(exc).__name__}: {exc}",
        }


class DarkSkyWalStore:
    """SQLite WAL backing store with BEGIN IMMEDIATE optimistic locking and fallback mode."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        env_path = os.environ.get("SCR_DB_PATH", "/tmp/stargaze_camp_rank.sqlite3")
        self.db_path = Path(db_path) if db_path is not None else Path(env_path)
        self._lock = threading.RLock()
        self.degraded_mode = False
        self.fallback_reason: str | None = None
        self._memory_conn: sqlite3.Connection | None = None
        self.invalidation_registry = ConfigInvalidationRegistry()
        self._ensure_schema()

    def _open_connection(self) -> sqlite3.Connection:
        if self.degraded_mode:
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._memory_conn.row_factory = sqlite3.Row
            return self._memory_conn

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _ensure_schema(self) -> None:
        with self._lock:
            try:
                conn = self._open_connection()
                close_after = not self.degraded_mode
            except (OSError, sqlite3.Error) as exc:
                self.degraded_mode = True
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                conn = self._open_connection()
                close_after = False
            try:
                self._create_tables(conn)
            finally:
                if close_after:
                    conn.close()

    @staticmethod
    def _create_tables(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS policy_versions (
                version INTEGER PRIMARY KEY,
                policy_id TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                parent_version INTEGER,
                note TEXT NOT NULL DEFAULT '',
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS policy_active_pointer (
                singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
                active_version INTEGER NOT NULL,
                active_config_hash TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS astro_slate_runs (
                run_id TEXT PRIMARY KEY,
                expedition_id TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                policy_version INTEGER NOT NULL,
                pool_status TEXT NOT NULL,
                slate_json TEXT NOT NULL,
                excluded_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS astro_camp_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                camp_id TEXT NOT NULL,
                terrain TEXT NOT NULL,
                bortle_class INTEGER NOT NULL,
                disposition TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                final_score REAL NOT NULL,
                clear_overlap_minutes REAL NOT NULL,
                FOREIGN KEY(run_id) REFERENCES astro_slate_runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS cache_invalidation_journal (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                previous_hash TEXT NOT NULL,
                new_hash TEXT NOT NULL,
                previous_version INTEGER NOT NULL,
                new_version INTEGER NOT NULL,
                reason TEXT NOT NULL,
                invalidated_modules_json TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL
            );
            """
        )

    @contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire serialized BEGIN IMMEDIATE transaction on SQLite WAL or fallback connection."""
        with self._lock:
            try:
                conn = self._open_connection()
                close_after = not self.degraded_mode
            except (OSError, sqlite3.Error) as exc:
                self.degraded_mode = True
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                conn = self._open_connection()
                self._create_tables(conn)
                close_after = False
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise
            finally:
                if close_after:
                    conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._open_connection()
            close_after = not self.degraded_mode
            try:
                yield conn
            finally:
                if close_after:
                    conn.close()
