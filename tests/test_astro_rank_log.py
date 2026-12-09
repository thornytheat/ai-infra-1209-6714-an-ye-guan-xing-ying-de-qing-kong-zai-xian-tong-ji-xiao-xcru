"""Unit tests for config-hash-bound slate archive and atomic JSON export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from stargaze_camp_rank.astro_rank_log import AstroRankLogService
from stargaze_camp_rank.core import DarkSkyWalStore
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyCfgHubService, PolicyPublishRequest
from stargaze_camp_rank.moonset_rerank import MoonsetRerankResult, RerankedCampEntry, WindowBlockedCamp


class TestAstroRankLog(unittest.TestCase):
    @staticmethod
    def _sample_rerank_result(config_hash: str, version: int) -> MoonsetRerankResult:
        entry = RerankedCampEntry(
            final_rank=1,
            camp_id="CAMP-ALP-01",
            name="巴郎山垭口暗夜平台",
            terrain="alpine",
            bortle_class=2,
            calibrated_prob=0.65,
            clear_overlap_minutes=360.0,
            coverage_ratio=0.80,
            decay_weight=0.72,
            final_score=0.6794,
            net_window_start_epoch=1796563800,
            net_window_end_epoch=1796585400,
            placement_mode="STRICT_QUOTA_WINDOW",
        )
        blocked = WindowBlockedCamp(
            camp_id="CAMP-NO-OVERLAP",
            name="无重叠营地",
            terrain="coastal",
            bortle_class=3,
            overlap_minutes=0.0,
            min_required_minutes=30.0,
            reason_code="NO_CLEAR_WINDOW",
        )
        return MoonsetRerankResult(
            config_hash=config_hash,
            policy_version=version,
            pool_status="OK",
            final_slate=(entry,),
            window_blocked=(blocked,),
            mean_final_score=0.6794,
            mean_overlap_minutes=360.0,
            cache_hit=False,
        )

    def test_archive_persists_slate_and_queries_by_expedition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "log.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            logger = AstroRankLogService(store)

            rerank = self._sample_rerank_result(policy.config_hash, policy.version)
            rec = logger.archive_rerank_outcome(
                expedition_id="EXP-LOG-1",
                policy=policy,
                rerank_result=rerank,
                quarantined_items=[],
                ood_items=[],
                diversity_metrics={"quota_sum_conserved": True},
            )
            self.assertTrue(rec.run_id.startswith("RUN-"))
            self.assertTrue(rec.is_current_policy)

            res = logger.query_logs(policy=policy, limit=10, expedition_id="EXP-LOG-1")
            self.assertEqual(res.total_returned, 1)
            self.assertEqual(res.records[0].expedition_id, "EXP-LOG-1")
            self.assertTrue(res.records[0].is_current_policy)

    def test_policy_change_invalidates_log_cache_and_marks_historical_runs_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "stale_log.sqlite3")
            hub = DarkSkyCfgHubService(store)
            logger = AstroRankLogService(store)
            p1 = hub.get_active_policy()

            logger.archive_rerank_outcome(
                expedition_id="EXP-HIST",
                policy=p1,
                rerank_result=self._sample_rerank_result(p1.config_hash, p1.version),
                quarantined_items=[],
                ood_items=[],
                diversity_metrics={},
            )
            q1 = logger.query_logs(policy=p1, limit=10)
            q2 = logger.query_logs(policy=p1, limit=10)
            self.assertFalse(q1.cache_hit)
            self.assertTrue(q2.cache_hit)
            self.assertEqual(logger.cache_size(), 1)

            new_payload = p1.to_payload_dict()
            new_payload["temperature"] = 1.9
            hub.publish(PolicyPublishRequest(expected_version=1, policy_payload=new_payload, note="v2"))
            self.assertEqual(logger.cache_size(), 0)

            p2 = hub.get_active_policy()
            q3 = logger.query_logs(policy=p2, limit=10)
            self.assertFalse(q3.cache_hit)
            self.assertFalse(q3.records[0].is_current_policy)

    def test_atomic_json_export_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "exp.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            logger = AstroRankLogService(store)
            export_file = Path(tmp) / "exports" / "slate_export.json"

            rec = logger.archive_rerank_outcome(
                expedition_id="EXP-EXPORT",
                policy=policy,
                rerank_result=self._sample_rerank_result(policy.config_hash, policy.version),
                quarantined_items=[],
                ood_items=[],
                diversity_metrics={},
                export_path=export_file,
            )
            self.assertIsNotNone(rec.export_status)
            self.assertEqual(rec.export_status["status"], "EXPORTED")
            self.assertTrue(export_file.exists())
            loaded = json.loads(export_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["run_id"], rec.run_id)
            self.assertEqual(loaded["config_hash"], policy.config_hash)

    def test_unwritable_export_path_returns_fallback_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "ro.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            logger = AstroRankLogService(store)

            # Use a regular file as parent directory so OSError/NotADirectoryError triggers even as root
            blocker_file = Path(tmp) / "file_not_dir"
            blocker_file.write_text("blocker", encoding="utf-8")
            bad_export = blocker_file / "nested_export.json"

            rec = logger.archive_rerank_outcome(
                expedition_id="EXP-RO",
                policy=policy,
                rerank_result=self._sample_rerank_result(policy.config_hash, policy.version),
                quarantined_items=[],
                ood_items=[],
                diversity_metrics={},
                export_path=bad_export,
            )
            self.assertEqual(rec.export_status["status"], "FALLBACK_READONLY_PATH")
            self.assertEqual(rec.export_status["error_code"], "ERR_ARCHIVE_EXPORT_FALLBACK")

    def test_decision_rows_persisted_for_all_dispositions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "decisions.sqlite3"
            store = DarkSkyWalStore(db_path)
            policy = DarkSkyCfgHubService(store).get_active_policy()
            logger = AstroRankLogService(store)

            rec = logger.archive_rerank_outcome(
                expedition_id="EXP-DEC",
                policy=policy,
                rerank_result=self._sample_rerank_result(policy.config_hash, policy.version),
                quarantined_items=[{"camp_id": "Q1", "terrain": "desert", "bortle_class": 8, "reason_code": "ERR_BORTLE_EXCEEDS_LIMIT"}],
                ood_items=[{"camp_id": "O1", "terrain": "plateau", "bortle_class": 3, "reason_code": "OOD_REJECTED"}],
                diversity_metrics={},
            )
            with store.read_connection() as conn:
                rows = conn.execute(
                    "SELECT disposition FROM astro_camp_decisions WHERE run_id = ? ORDER BY disposition;",
                    (rec.run_id,),
                ).fetchall()
            dispositions = sorted(r["disposition"] for r in rows)
            self.assertEqual(dispositions, ["OOD_REJECTED", "QUARANTINED", "RANKED", "WINDOW_BLOCKED"])

    def test_query_limit_bounds_returned_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "limit.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            logger = AstroRankLogService(store)
            for idx in range(4):
                logger.archive_rerank_outcome(
                    expedition_id=f"EXP-{idx}",
                    policy=policy,
                    rerank_result=self._sample_rerank_result(policy.config_hash, policy.version),
                    quarantined_items=[],
                    ood_items=[],
                    diversity_metrics={},
                )
            res = logger.query_logs(policy=policy, limit=2)
            self.assertEqual(res.total_returned, 2)
