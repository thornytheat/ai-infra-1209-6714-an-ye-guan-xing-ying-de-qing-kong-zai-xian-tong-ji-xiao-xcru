"""Standard-library ThreadingHTTPServer API for stargaze_camp_rank."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from stargaze_camp_rank.cli import StargazeRankRuntime
from stargaze_camp_rank.core import DarkSkyDomainError

ROUTES_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active policy hash"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/astro/rank", "summary": "Run dark-sky fine ranking, diversity mix, and moonset rerank"},
    {"method": "POST", "path": "/api/astro/batch/rank", "summary": "Split-batch consensus ranking equivalent to the whole batch"},
    {"method": "POST", "path": "/api/astro/forecast/revise", "summary": "Record late clear-sky corrections or withdrawn slots"},
    {"method": "POST", "path": "/api/astro/policy/publish", "summary": "Publish new ranking policy version with optimistic lock"},
    {"method": "POST", "path": "/api/astro/policy/rollback", "summary": "Rollback active ranking policy version with optimistic lock"},
    {"method": "GET", "path": "/api/astro/logs", "summary": "Query archived stargazing ranking slates"},
]


def _make_handler(runtime: StargazeRankRuntime) -> type[BaseHTTPRequestHandler]:
    class StargazeHttpHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                content_len = int(raw_len)
            except ValueError as exc:
                raise DarkSkyDomainError("ERR_INVALID_CONTENT_LENGTH", "Invalid Content-Length", 400) from exc
            if content_len <= 0:
                raise DarkSkyDomainError("ERR_EMPTY_REQUEST_BODY", "Request body must not be empty", 400)
            raw_bytes = self.rfile.read(content_len)
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DarkSkyDomainError("ERR_MALFORMED_JSON", f"Malformed JSON payload: {exc}", 400) from exc
            if not isinstance(parsed, dict):
                raise DarkSkyDomainError("ERR_INVALID_JSON_ROOT", "JSON root must be an object", 400)
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path == "/healthz":
                    active = runtime.cfg_hub.get_active_policy()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "service": "stargaze-camp-rank",
                            "active_policy_version": active.version,
                            "active_config_hash": active.config_hash,
                            "degraded_persistence": runtime.store.degraded_mode,
                            "fallback_reason": runtime.store.fallback_reason,
                            "stage_order": runtime.stage_order,
                        },
                    )
                elif path == "/routes":
                    self._send_json(HTTPStatus.OK, {"routes": ROUTES_CATALOG})
                elif path == "/api/astro/logs":
                    raw_limit = qs.get("limit", ["20"])[0]
                    try:
                        limit = int(raw_limit)
                    except ValueError as exc:
                        raise DarkSkyDomainError("ERR_INVALID_QUERY", "limit must be an integer", 400) from exc
                    exp_id = qs.get("expedition_id", [None])[0]
                    self._send_json(HTTPStatus.OK, runtime.query_logs(limit=limit, expedition_id=exp_id))
                else:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error_code": "ERR_ROUTE_NOT_FOUND", "message": f"Unknown GET route: {path}"},
                    )
            except DarkSkyDomainError as exc:
                self._send_json(exc.http_status, exc.to_dict())

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/astro/rank":
                    expedition = body.get("expedition")
                    candidates = body.get("candidates")
                    if not isinstance(expedition, dict) or not isinstance(candidates, list):
                        raise DarkSkyDomainError(
                            code="ERR_INVALID_EXPEDITION",
                            message="Payload must contain object 'expedition' and array 'candidates'",
                            http_status=400,
                        )
                    result = runtime.execute_ranking_pipeline(
                        expedition_payload=expedition,
                        candidates_payload=candidates,
                        use_batch_welford=bool(body.get("use_batch_welford", False)),
                        export_path=body.get("export_path"),
                        forecast_revisions=body.get("forecast_revisions"),
                    )
                    self._send_json(HTTPStatus.OK, result)
                elif path == "/api/astro/batch/rank":
                    expedition = body.get("expedition")
                    candidates = body.get("candidates")
                    if not isinstance(expedition, dict) or not isinstance(candidates, list):
                        raise DarkSkyDomainError(
                            code="ERR_INVALID_EXPEDITION",
                            message="Payload must contain object 'expedition' and array 'candidates'",
                            http_status=400,
                        )
                    result = runtime.execute_batched_ranking_pipeline(
                        expedition_payload=expedition,
                        candidates_payload=candidates,
                        batch_size=int(body.get("batch_size", 64)),
                        batch_order=str(body.get("batch_order", "input")),
                        shuffle_seed=int(body.get("shuffle_seed", 20261209)),
                        forecast_revisions=body.get("forecast_revisions"),
                        session_id=body.get("session_id"),
                        use_batch_welford=bool(body.get("use_batch_welford", False)),
                        export_path=body.get("export_path"),
                        require_current_policy=bool(body.get("require_current_policy", False)),
                        durable=bool(body.get("durable_checkpoints", False)),
                    )
                    status_code = HTTPStatus.OK
                    currency = result.get("batch_recommendation", {}).get("currency", {})
                    if body.get("require_current_policy") and not currency.get("is_current", True):
                        status_code = HTTPStatus.CONFLICT
                    self._send_json(status_code, result)
                elif path == "/api/astro/forecast/revise":
                    expedition_id = str(body.get("expedition_id", "")).strip()
                    revisions = body.get("revisions")
                    if not expedition_id:
                        raise DarkSkyDomainError(
                            code="ERR_INVALID_EXPEDITION",
                            message="forecast revise requires non-empty 'expedition_id'",
                            http_status=400,
                        )
                    if not isinstance(revisions, list) or not revisions:
                        raise DarkSkyDomainError(
                            code="ERR_INVALID_FORECAST_REVISION",
                            message="'revisions' must be a non-empty array",
                            http_status=400,
                        )
                    book_state = runtime.apply_forecast_revisions(expedition_id, revisions)
                    self._send_json(
                        HTTPStatus.OK,
                        {"expedition_id": expedition_id, "forecast": book_state},
                    )
                elif path == "/api/astro/policy/publish":
                    expected_ver = body.get("expected_version")
                    policy_payload = body.get("policy_payload")
                    if isinstance(expected_ver, bool) or not isinstance(expected_ver, int):
                        raise DarkSkyDomainError(
                            code="ERR_INVALID_POLICY",
                            message="expected_version must be an integer",
                            http_status=400,
                        )
                    if not isinstance(policy_payload, dict):
                        raise DarkSkyDomainError(
                            code="ERR_INVALID_POLICY",
                            message="policy_payload must be a JSON object",
                            http_status=400,
                        )
                    res = runtime.publish_policy(
                        expected_version=expected_ver,
                        policy_payload=policy_payload,
                        note=str(body.get("note", "")),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/astro/policy/rollback":
                    expected_ver = body.get("expected_version")
                    target_ver = body.get("target_version")
                    if (
                        isinstance(expected_ver, bool)
                        or isinstance(target_ver, bool)
                        or not isinstance(expected_ver, int)
                        or not isinstance(target_ver, int)
                    ):
                        raise DarkSkyDomainError(
                            code="ERR_INVALID_POLICY",
                            message="expected_version and target_version must be integers",
                            http_status=400,
                        )
                    res = runtime.rollback_policy(
                        expected_version=expected_ver,
                        target_version=target_ver,
                        note=str(body.get("note", "")),
                    )
                    self._send_json(HTTPStatus.OK, res)
                else:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error_code": "ERR_ROUTE_NOT_FOUND", "message": f"Unknown POST route: {path}"},
                    )
            except DarkSkyDomainError as exc:
                self._send_json(exc.http_status, exc.to_dict())

    return StargazeHttpHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
) -> tuple[ThreadingHTTPServer, StargazeRankRuntime]:
    runtime = StargazeRankRuntime(db_path=db_path)
    handler = _make_handler(runtime)
    server = ThreadingHTTPServer((host, port), handler)
    return server, runtime


def main() -> int:
    parser = argparse.ArgumentParser(description="Stargaze Camp Rank HTTP API server")
    parser.add_argument("--host", default=os.environ.get("SCR_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SCR_PORT", "8000")))
    parser.add_argument("--db-path", default=os.environ.get("SCR_DB_PATH"))
    args = parser.parse_args()

    server, _ = create_server(host=args.host, port=args.port, db_path=args.db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
