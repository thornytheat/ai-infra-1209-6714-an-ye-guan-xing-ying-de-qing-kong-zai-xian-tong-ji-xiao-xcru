"""Unit tests for SQLite WAL optimistic-locked policy hub and DAG cycle checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from stargaze_camp_rank.core import DarkSkyDomainError, DarkSkyWalStore
from stargaze_camp_rank.darksky_cfg_hub import (
    DarkSkyCfgHubService,
    PolicyPublishRequest,
    PolicyRollbackRequest,
)


class TestDarkskyCfgHub(unittest.TestCase):
    def test_seeds_v1_policy_and_publishes_v2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "cfg.sqlite3")
            hub = DarkSkyCfgHubService(store)
            v1 = hub.get_active_policy()
            self.assertEqual(v1.version, 1)

            payload_v2 = v1.to_payload_dict()
            payload_v2["temperature"] = 1.65
            res = hub.publish(PolicyPublishRequest(expected_version=1, policy_payload=payload_v2, note="tune temp"))
            self.assertEqual(res.active_version, 2)
            self.assertNotEqual(res.previous_config_hash, res.active_config_hash)
            self.assertEqual(len(hub.list_versions()), 2)

    def test_optimistic_lock_rejects_stale_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "lock.sqlite3")
            hub = DarkSkyCfgHubService(store)
            v1 = hub.get_active_policy()

            p2 = v1.to_payload_dict()
            p2["temperature"] = 1.8
            hub.publish(PolicyPublishRequest(expected_version=1, policy_payload=p2, note="v2"))

            # Stale publish with expected_version=1 must fail with ERR_STALE_POLICY_VERSION
            p_stale = v1.to_payload_dict()
            p_stale["temperature"] = 0.9
            with self.assertRaises(DarkSkyDomainError) as ctx:
                hub.publish(PolicyPublishRequest(expected_version=1, policy_payload=p_stale, note="stale"))
            self.assertEqual(ctx.exception.code, "ERR_STALE_POLICY_VERSION")
            self.assertEqual(ctx.exception.http_status, 409)
            self.assertEqual(hub.get_active_policy().version, 2)

            # Stale rollback with expected_version=1 must also be rejected
            with self.assertRaises(DarkSkyDomainError) as ctx_rb:
                hub.rollback(PolicyRollbackRequest(expected_version=1, target_version=1, note="stale rb"))
            self.assertEqual(ctx_rb.exception.code, "ERR_STALE_POLICY_VERSION")

    def test_rollback_restores_hash_and_writes_invalidation_journal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "rb.sqlite3")
            hub = DarkSkyCfgHubService(store)
            v1 = hub.get_active_policy()

            p2 = v1.to_payload_dict()
            p2["clear_window_decay"]["half_life_minutes"] = 60.0
            hub.publish(PolicyPublishRequest(expected_version=1, policy_payload=p2, note="v2"))

            rb = hub.rollback(PolicyRollbackRequest(expected_version=2, target_version=1, note="revert"))
            self.assertEqual(rb.active_version, 1)
            self.assertEqual(rb.active_config_hash, v1.config_hash)
            journal = hub.list_invalidation_journal(limit=10)
            self.assertGreaterEqual(len(journal), 2)
            self.assertEqual(journal[0]["reason"], "policy_rollback")

    def test_iterative_tarjan_detects_cycles_and_self_loops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "dag.sqlite3")
            hub = DarkSkyCfgHubService(store)

            order = hub.verify_stage_graph()
            self.assertEqual(order[0], "astro_ctx_prep")

            cyclic = {
                "sky_fine_ranker": ["terrain_div_mix"],
                "terrain_div_mix": ["moonset_rerank"],
                "moonset_rerank": ["sky_fine_ranker"],
            }
            with self.assertRaises(DarkSkyDomainError) as ctx:
                hub.verify_stage_graph(cyclic)
            self.assertEqual(ctx.exception.code, "ERR_CYCLE_DETECTED")

            self_loop = {"astro_ctx_prep": ["astro_ctx_prep"]}
            with self.assertRaises(DarkSkyDomainError) as ctx_self:
                hub.verify_stage_graph(self_loop)
            self.assertEqual(ctx_self.exception.code, "ERR_CYCLE_DETECTED")

    def test_rejects_invalid_policy_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "invalid.sqlite3")
            hub = DarkSkyCfgHubService(store)
            bad = hub.get_active_policy().to_payload_dict()
            bad["temperature"] = -0.5
            with self.assertRaises(DarkSkyDomainError) as ctx:
                hub.publish(PolicyPublishRequest(expected_version=1, policy_payload=bad))
            self.assertEqual(ctx.exception.code, "ERR_INVALID_POLICY")

    def test_unwritable_parent_file_triggers_graceful_fallback_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker_file = Path(tmp) / "regular_blocker_file"
            blocker_file.write_text("not-a-directory", encoding="utf-8")
            unwritable_db = blocker_file / "nested.sqlite3"

            store = DarkSkyWalStore(unwritable_db)
            self.assertTrue(store.degraded_mode)
            self.assertIsNotNone(store.fallback_reason)
            hub = DarkSkyCfgHubService(store)
            self.assertEqual(hub.get_active_policy().version, 1)
