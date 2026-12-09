"""End-to-end integration tests for CLI, HTTP server, sample data, and cross-module propagation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from stargaze_camp_rank.cli import StargazeRankRuntime
from stargaze_camp_rank.server import create_server


class TestEndToEnd(unittest.TestCase):
    @staticmethod
    def _project_root() -> Path:
        return Path(__file__).resolve().parents[1]

    def _http_json(
        self,
        url: str,
        method: str = "GET",
        payload: dict | None = None,
    ) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_cli_demo_and_degraded_subcommands(self) -> None:
        root = self._project_root()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cli.sqlite3"
            demo_proc = subprocess.run(
                [sys.executable, "-m", "stargaze_camp_rank.cli", "--db-path", str(db_path), "demo"],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=True,
            )
            demo_out = json.loads(demo_proc.stdout)
            self.assertEqual(demo_out["pool_status"], "OK")
            self.assertTrue(demo_out["terrain_diversity"]["quota_sum_conserved"])
            self.assertEqual(len(demo_out["moonset_rerank"]["final_slate"]), 7)

            deg_proc = subprocess.run(
                [sys.executable, "-m", "stargaze_camp_rank.cli", "--db-path", str(db_path), "degraded"],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=True,
            )
            deg_out = json.loads(deg_proc.stdout)
            deg_run = deg_out["degraded_telemetry_run"]
            ood_ids = [o["camp_id"] for o in deg_run["fine_ranking"]["ood_rejected"]]
            quar_ids = [q["camp_id"] for q in deg_run["quarantined_camps"]]
            blocked_ids = [b["camp_id"] for b in deg_run["moonset_rerank"]["window_blocked"]]
            self.assertIn("CAMP-OOD-SENSOR-DRIFT", ood_ids)
            self.assertIn("CAMP-BAD-WIN", quar_ids)
            self.assertIn("CAMP-OOD-GLARE", quar_ids)
            self.assertIn("CAMP-NO-OVERLAP", blocked_ids)
            self.assertEqual(deg_out["empty_pool_run"]["pool_status"], "EMPTY_POOL")

    def test_http_server_healthz_routes_and_rank_roundtrip(self) -> None:
        sample_dir = self._project_root() / "sample_data"
        expeditions = json.loads((sample_dir / "expedition_requests.json").read_text(encoding="utf-8"))
        camps = json.loads((sample_dir / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            server, _ = create_server("127.0.0.1", 0, db_path=str(Path(tmp) / "http.sqlite3"))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                status_h, health = self._http_json(f"http://127.0.0.1:{port}/healthz")
                self.assertEqual(status_h, 200)
                self.assertEqual(health["status"], "ok")

                status_r, routes = self._http_json(f"http://127.0.0.1:{port}/routes")
                self.assertEqual(status_r, 200)
                route_paths = [r["path"] for r in routes["routes"]]
                self.assertIn("/api/astro/rank", route_paths)

                status_rank, ranked = self._http_json(
                    f"http://127.0.0.1:{port}/api/astro/rank",
                    method="POST",
                    payload={"expedition": expeditions["nominal_expedition"], "candidates": camps},
                )
                self.assertEqual(status_rank, 200)
                self.assertEqual(ranked["pool_status"], "OK")
                self.assertEqual(len(ranked["moonset_rerank"]["final_slate"]), 7)

                status_logs, logs_res = self._http_json(f"http://127.0.0.1:{port}/api/astro/logs?limit=5")
                self.assertEqual(status_logs, 200)
                self.assertEqual(logs_res["total_returned"], 1)
            finally:
                server.shutdown()
                server.server_close()

    def test_http_server_rejects_malformed_requests_with_400(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server, _ = create_server("127.0.0.1", 0, db_path=str(Path(tmp) / "err.sqlite3"))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                status, err = self._http_json(
                    f"http://127.0.0.1:{port}/api/astro/rank",
                    method="POST",
                    payload={"expedition": {"expedition_id": ""}, "candidates": []},
                )
                self.assertEqual(status, 400)
                self.assertEqual(err["error_code"], "ERR_INVALID_EXPEDITION")

                raw_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/astro/rank",
                    data=b"{broken-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(raw_req, timeout=5)
                self.assertEqual(http_err.exception.code, 400)
                body = json.loads(http_err.exception.read().decode("utf-8"))
                self.assertEqual(body["error_code"], "ERR_MALFORMED_JSON")
            finally:
                server.shutdown()
                server.server_close()

    def test_http_policy_publish_rollback_and_stale_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server, runtime = create_server("127.0.0.1", 0, db_path=str(Path(tmp) / "pol.sqlite3"))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                v1 = runtime.cfg_hub.get_active_policy()
                payload_v2 = v1.to_payload_dict()
                payload_v2["clear_window_decay"]["half_life_minutes"] = 45.0

                st_pub, pub_res = self._http_json(
                    f"http://127.0.0.1:{port}/api/astro/policy/publish",
                    method="POST",
                    payload={"expected_version": 1, "policy_payload": payload_v2, "note": "v2"},
                )
                self.assertEqual(st_pub, 200)
                self.assertEqual(pub_res["active_version"], 2)

                st_stale, stale_err = self._http_json(
                    f"http://127.0.0.1:{port}/api/astro/policy/publish",
                    method="POST",
                    payload={"expected_version": 1, "policy_payload": payload_v2, "note": "stale"},
                )
                self.assertEqual(st_stale, 409)
                self.assertEqual(stale_err["error_code"], "ERR_STALE_POLICY_VERSION")

                st_rb, rb_res = self._http_json(
                    f"http://127.0.0.1:{port}/api/astro/policy/rollback",
                    method="POST",
                    payload={"expected_version": 2, "target_version": 1, "note": "revert"},
                )
                self.assertEqual(st_rb, 200)
                self.assertEqual(rb_res["active_version"], 1)
                self.assertEqual(rb_res["active_config_hash"], v1.config_hash)
            finally:
                server.shutdown()
                server.server_close()

    def test_policy_hash_invalidation_across_modules(self) -> None:
        sample_dir = self._project_root() / "sample_data"
        expeditions = json.loads((sample_dir / "expedition_requests.json").read_text(encoding="utf-8"))
        camps = json.loads((sample_dir / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "prop.sqlite3")
            first = runtime.execute_ranking_pipeline(expeditions["nominal_expedition"], camps)

            # Warm caches in all 3 downstream modules
            second = runtime.execute_ranking_pipeline(expeditions["nominal_expedition"], camps)
            _ = runtime.query_logs(limit=10)
            logs_warm = runtime.query_logs(limit=10)
            self.assertTrue(second["fine_ranking"]["cache_hit"])
            self.assertTrue(second["moonset_rerank"]["cache_hit"])
            self.assertTrue(logs_warm["cache_hit"])

            # Publish updated policy in darksky_cfg_hub -> must invalidate all 3 downstream caches
            v1 = runtime.cfg_hub.get_active_policy()
            new_payload = v1.to_payload_dict()
            new_payload["temperature"] = 2.1
            new_payload["clear_window_decay"]["decay_blend_alpha"] = 0.65
            pub = runtime.publish_policy(expected_version=1, policy_payload=new_payload, note="propagate")

            invalidated = set(pub["invalidation_event"]["invalidated_modules"])
            self.assertEqual(invalidated, {"astro_rank_log", "moonset_rerank", "sky_fine_ranker"})
            self.assertEqual(runtime.fine_ranker.cache_size(), 0)
            self.assertEqual(runtime.moonset_reranker.cache_size(), 0)
            self.assertEqual(runtime.rank_logger.cache_size(), 0)

            third = runtime.execute_ranking_pipeline(expeditions["nominal_expedition"], camps)
            self.assertFalse(third["fine_ranking"]["cache_hit"])
            self.assertFalse(third["moonset_rerank"]["cache_hit"])
            self.assertNotEqual(first["config_hash"], third["config_hash"])

    def test_strict_darksky_expedition_filters_by_bortle_1(self) -> None:
        sample_dir = self._project_root() / "sample_data"
        expeditions = json.loads((sample_dir / "expedition_requests.json").read_text(encoding="utf-8"))
        camps = json.loads((sample_dir / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "bortle1.sqlite3")
            out = runtime.execute_ranking_pipeline(expeditions["strict_darksky_expedition"], camps)
            self.assertEqual(out["pool_status"], "OK")
            for item in out["moonset_rerank"]["final_slate"]:
                self.assertEqual(item["bortle_class"], 1)
