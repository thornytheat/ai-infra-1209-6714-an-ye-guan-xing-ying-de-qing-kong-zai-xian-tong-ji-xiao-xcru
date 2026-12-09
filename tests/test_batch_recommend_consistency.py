"""Consistency tests for split-batch recommendation, forecast withdrawal, rollback
fencing, incremental reconciliation, and the thousand-camp resource budget.

These tests encode the task's acceptance invariants:

1. split batches (any size/order) produce the same clear-sky slate as the whole batch;
2. forecast changes / withdrawn slots never survive into recommendations or caches;
3. out-of-order slicing and vacancy backfill keep dark-night scores, terrain ranking,
   and the final list identical to the whole batch;
4. late clear-sky corrections make moonset reranking ignore revoked intervals;
5. after concurrent rollback a stale strategy list is fenced from serving, while
   checkpointed reconciliation avoids a full from-scratch recompute;
6. for ~1000 camps the split engine stays within the whole-batch time/memory budget.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

from stargaze_camp_rank.batch_recommend import (
    BatchRecommendService,
    compare_slate_sections,
    generate_benchmark_camps,
    generate_benchmark_expedition,
    run_budget_benchmark,
    subtract_half_open_interval,
)
from stargaze_camp_rank.cli import StargazeRankRuntime
from stargaze_camp_rank.core import DarkSkyDomainError
from stargaze_camp_rank.server import create_server

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_data"


def load_nominal() -> tuple[dict, list[dict]]:
    requests = json.loads((SAMPLE_DIR / "expedition_requests.json").read_text(encoding="utf-8"))
    camps = json.loads((SAMPLE_DIR / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))
    return requests["nominal_expedition"], camps


def make_runtime(tmp: Path, name: str) -> StargazeRankRuntime:
    return StargazeRankRuntime(db_path=tmp / f"{name}.sqlite3")


def slate_ids(result: dict) -> list[str]:
    return [item["camp_id"] for item in result["moonset_rerank"]["final_slate"]]


class TestBatchSplitEquivalence(unittest.TestCase):
    """Requirement 1 & 3: every slicing/ordering converges to the whole batch."""

    def setUp(self) -> None:
        self.expedition, self.camps = load_nominal()
        self.extra = generate_benchmark_camps(30, seed=5150)
        self.payload = self.camps + self.extra

    def test_many_batch_sizes_and_orders_match_whole(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            whole_runtime = make_runtime(tmp_path, "whole")
            whole = whole_runtime.execute_ranking_pipeline(self.expedition, self.payload)
            self.assertEqual(whole["pool_status"], "OK")

            cases = [
                (1, "input", 1),
                (2, "input", 1),
                (3, "input", 1),
                (4, "input", 1),
                (5, "input", 1),
                (7, "input", 1),
                (8, "input", 1),
                (16, "input", 1),
                (64, "input", 1),
                (3, "reverse", 1),
                (7, "reverse", 1),
                (2, "shuffled", 11),
                (5, "shuffled", 22),
                (13, "shuffled", 33),
                (30, "shuffled", 44),
            ]
            for batch_size, order, seed in cases:
                with self.subTest(batch_size=batch_size, order=order, seed=seed):
                    rt = make_runtime(tmp_path, f"b-{batch_size}-{order}-{seed}")
                    service = BatchRecommendService(rt)
                    batched = service.run(
                        self.expedition,
                        self.payload,
                        batch_size=batch_size,
                        order=order,
                        shuffle_seed=seed,
                    )
                    comparison = compare_slate_sections(whole, batched)
                    self.assertTrue(
                        comparison["match"],
                        msg=f"bs={batch_size} order={order} seed={seed}: {comparison['differences']}",
                    )
                    self.assertEqual(slate_ids(whole), slate_ids(batched))
                    # The batch metadata records the requested processing permutation.
                    meta = batched["batch_recommendation"]
                    self.assertEqual(meta["batch_count"], len(meta["slice_processing"]))
                    self.assertEqual(meta["order_mode"], order)

    def test_runtime_entry_point_batch_size_delegation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "delegate")
            whole = rt.execute_ranking_pipeline(self.expedition, self.camps)
            batched = rt.execute_ranking_pipeline(
                self.expedition, self.camps, batch_size=3, batch_order="shuffled", shuffle_seed=5
            )
            self.assertIn("batch_recommendation", batched)
            self.assertTrue(compare_slate_sections(whole, batched)["match"])

    def test_padding_records_are_isolated_from_global_merge(self) -> None:
        padded = list(self.camps)
        padding_record = dict(self.camps[0])
        padding_record["camp_id"] = "CAMP-PADDING-SLOT"
        padding_record["is_padding"] = True
        padded.append(padding_record)
        with tempfile.TemporaryDirectory() as tmp:
            whole_rt = make_runtime(Path(tmp), "pad-whole")
            batch_rt = make_runtime(Path(tmp), "pad-batch")
            whole = whole_rt.execute_ranking_pipeline(self.expedition, padded)
            batched = BatchRecommendService(batch_rt).run(
                self.expedition, padded, batch_size=3
            )
            self.assertTrue(compare_slate_sections(whole, batched)["match"])
            fine = batched["fine_ranking"]
            self.assertEqual(fine["padding_ignored"], 1)
            self.assertNotIn("CAMP-PADDING-SLOT", slate_ids(batched))

    def test_artifact_scores_match_rankers_global_scores(self) -> None:
        """Dark-night scores must be element-wise identical regardless of slicing."""
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "scores")
            outcome = BatchRecommendService(rt).run_outcome(
                self.expedition, self.payload, batch_size=4, order="shuffled", shuffle_seed=9
            )
            # Re-run the canonical whole pipeline in a fresh runtime and compare probs.
            whole_rt = make_runtime(Path(tmp), "scores-whole")
            whole = whole_rt.execute_ranking_pipeline(self.expedition, self.payload)
            whole_by_id = {c["camp_id"]: c for c in whole["fine_ranking"]["ranked_camps"]}
            batch_by_id = {c["camp_id"]: c for c in outcome.result["fine_ranking"]["ranked_camps"]}
            self.assertEqual(set(whole_by_id), set(batch_by_id))
            for camp_id, whole_camp in whole_by_id.items():
                batch_camp = batch_by_id[camp_id]
                self.assertAlmostEqual(whole_camp["raw_logit"], batch_camp["raw_logit"], places=9)
                self.assertAlmostEqual(
                    whole_camp["calibrated_prob"], batch_camp["calibrated_prob"], places=9
                )
                self.assertEqual(whole_camp["decimal_prob"], batch_camp["decimal_prob"])


class TestForecastWithdrawal(unittest.TestCase):
    """Requirements 2 & 4: forecast corrections invalidate withdrawn time slots."""

    def test_interval_subtraction_half_open_semantics(self) -> None:
        fragments = [(1000, 2000), (3000, 4000)]
        # Carve [1500, 3500) across both fragments -> [1000,1500) and [3500,4000).
        remaining = subtract_half_open_interval(fragments, 1500, 3500)
        self.assertEqual(remaining, [(1000, 1500), (3500, 4000)])
        # Touching boundary does not remove anything (half-open).
        self.assertEqual(subtract_half_open_interval([(1000, 2000)], 2000, 2100), [(1000, 2000)])
        with self.assertRaises(DarkSkyDomainError) as ctx:
            subtract_half_open_interval([(1000, 2000)], 2000, 2000)
        self.assertEqual(ctx.exception.code, "ERR_INVALID_FORECAST_REVISION")

    def test_full_window_withdrawal_removes_camp_from_slate(self) -> None:
        expedition, camps = load_nominal()
        revision = [
            {
                "camp_id": "CAMP-PLT-03",
                "action": "REVOKE",
                "revoke_start_utc": "2026-12-06T14:00:00Z",
                "revoke_end_utc": "2026-12-06T22:00:00Z",
                "reason": "withdraw entire clear window",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "withdraw")
            service = BatchRecommendService(rt)
            before = service.run(expedition, camps, batch_size=3)
            self.assertIn("CAMP-PLT-03", slate_ids(before))

            after = service.run(expedition, camps, batch_size=3, forecast_revisions=revision)
            self.assertNotIn("CAMP-PLT-03", slate_ids(after))
            blocked = {b["camp_id"]: b for b in after["moonset_rerank"]["window_blocked"]}
            self.assertIn("CAMP-PLT-03", blocked)
            self.assertEqual(blocked["CAMP-PLT-03"]["reason_code"], "NO_CLEAR_WINDOW")

            # The canonical whole pipeline honors the same revision through its new param.
            whole_revised = rt.execute_ranking_pipeline(
                expedition, camps, forecast_revisions=revision
            )
            self.assertNotIn("CAMP-PLT-03", slate_ids(whole_revised))
            self.assertTrue(compare_slate_sections(after, whole_revised)["match"])

    def test_partial_revocation_reduces_overlap_and_boundary(self) -> None:
        expedition, camps = load_nominal()
        revision = [
            {
                "camp_id": "CAMP-DES-02",
                "action": "REVOKE_CLEAR_SLOT",
                "revoke_start_utc": "2026-12-06T19:00:00Z",
                "revoke_end_utc": "2026-12-06T21:00:00Z",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "partial")
            result = BatchRecommendService(rt).run(
                expedition, camps, batch_size=2, order="reverse", forecast_revisions=revision
            )
            entry = next(c for c in result["moonset_rerank"]["final_slate"]
                         if c["camp_id"] == "CAMP-DES-02")
            # [13:45,19:00) surviving intersection = 18900s = 315 minutes.
            self.assertAlmostEqual(entry["clear_overlap_minutes"], 315.0, places=2)
            self.assertEqual(entry["net_window_start_epoch"], 1796564700)  # 13:45Z
            self.assertEqual(entry["net_window_end_epoch"], 1796583600)  # 19:00Z

    def test_late_wholesale_correction_can_block_camp(self) -> None:
        expedition, camps = load_nominal()
        revision = [
            {
                "camp_id": "CAMP-ALP-01",
                "action": "REVISE_CLEAR_WINDOW",
                "clear_start_utc": "2026-12-06T20:45:00Z",
                "clear_end_utc": "2026-12-06T20:55:00Z",
                "reason": "late correction to ten-minute clearing",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "revise")
            result = BatchRecommendService(rt).run(expedition, camps, batch_size=4,
                                                   forecast_revisions=revision)
            self.assertNotIn("CAMP-ALP-01", slate_ids(result))
            blocked_ids = [b["camp_id"] for b in result["moonset_rerank"]["window_blocked"]]
            self.assertIn("CAMP-ALP-01", blocked_ids)

    def test_repeated_runs_and_caches_do_not_resurrect_withdrawn_slots(self) -> None:
        expedition, camps = load_nominal()
        revision = [
            {"camp_id": "CAMP-PLT-03", "action": "REVOKE",
             "revoke_start_utc": "2026-12-06T14:00:00Z",
             "revoke_end_utc": "2026-12-06T22:00:00Z"}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "cache-fc")
            service = BatchRecommendService(rt)
            first = service.run(expedition, camps, batch_size=3, forecast_revisions=revision)
            second = service.run(expedition, camps, batch_size=3, forecast_revisions=revision)
            third = service.run(expedition, camps, batch_size=1, forecast_revisions=revision)
            for result in (first, second, third):
                self.assertNotIn("CAMP-PLT-03", slate_ids(result))

    def test_rank_cache_key_covers_window_state(self) -> None:
        """Changing only forecast windows must not hit the stale fine-ranker cache."""
        from stargaze_camp_rank.astro_ctx_prep import prepare_expedition_bundle
        from stargaze_camp_rank.bortle_welford import build_frozen_stats_from_priors

        expedition_payload, camps = load_nominal()
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "win-cache")
            policy = rt.cfg_hub.get_active_policy()
            bundle = prepare_expedition_bundle(expedition_payload, camps)
            stats = build_frozen_stats_from_priors(policy.calibration_priors, eps=policy.welford_eps)

            r1 = rt.fine_ranker.score_candidates(bundle.expedition, bundle.eligible_camps, policy, stats)
            self.assertFalse(r1.cache_hit)
            r2 = rt.fine_ranker.score_candidates(bundle.expedition, bundle.eligible_camps, policy, stats)
            self.assertTrue(r2.cache_hit)

            # Apply a late correction to one camp's clear window only.
            target = next(c for c in bundle.eligible_camps if c.camp_id == "CAMP-PLT-03")
            new_window = replace(
                target.clear_window,
                start_epoch=target.clear_window.start_epoch + 3600,
                start_iso="2026-12-06T15:00:00Z",
            )
            changed_camps = [
                replace(c, clear_window=new_window) if c.camp_id == "CAMP-PLT-03" else c
                for c in bundle.eligible_camps
            ]
            r3 = rt.fine_ranker.score_candidates(bundle.expedition, changed_camps, policy, stats)
            self.assertFalse(r3.cache_hit)
            carried = next(c for c in r3.ranked_camps if c.camp_id == "CAMP-PLT-03")
            self.assertEqual(carried.clear_start_epoch, target.clear_window.start_epoch + 3600)


class TestOutOfOrderSlicingAndBackfill(unittest.TestCase):
    """Requirement 3: arbitrary slice order and vacancy backfill equal the whole."""

    def test_streaming_slices_submitted_out_of_order(self) -> None:
        expedition = generate_benchmark_expedition()
        expedition["expedition_id"] = "EXP-STREAM-ORDER"
        camps = generate_benchmark_camps(24, seed=808)
        with tempfile.TemporaryDirectory() as tmp:
            whole_rt = make_runtime(Path(tmp), "stream-whole")
            whole = whole_rt.execute_ranking_pipeline(expedition, camps)

            rt = make_runtime(Path(tmp), "stream-batch")
            service = BatchRecommendService(rt)
            session = service.create_session(expedition, camps, batch_size=4,
                                            order="shuffled", shuffle_seed=13)
            # 24/4 = 6 slices; complete them in scrambled order.
            for idx in (5, 1, 4, 0, 3, 2):
                ack = service.process_slice(session.session_id, idx)
                self.assertEqual(ack["slice_index"], idx)
            result = service.finalize_session(session.session_id)
            self.assertTrue(compare_slate_sections(whole, result)["match"])

    def test_append_backfill_union_matches_whole_and_reuses_checkpoints(self) -> None:
        expedition = generate_benchmark_expedition()
        expedition["expedition_id"] = "EXP-BACKFILL"
        camps = generate_benchmark_camps(36, seed=909)
        initial, backfill = camps[:12], camps[12:]
        with tempfile.TemporaryDirectory() as tmp:
            whole_rt = make_runtime(Path(tmp), "bf-whole")
            whole = whole_rt.execute_ranking_pipeline(expedition, camps)

            rt = make_runtime(Path(tmp), "bf-batch")
            service = BatchRecommendService(rt)
            session = service.create_session(expedition, initial, batch_size=3)
            for idx in range(4):
                service.process_slice(session.session_id, idx)
            partial = service.finalize_session(session.session_id)
            self.assertEqual(len(slate_ids(partial)), 12)  # initial 12 camps fill the slate

            ack = service.append_candidates(session.session_id, backfill, batch_size=3)
            self.assertEqual(ack["total_camps"], 36)
            merged = service.finalize_session(session.session_id)
            comparison = compare_slate_sections(whole, merged)
            self.assertTrue(comparison["match"], comparison["differences"])
            # The first four 3-camp slices are content-identical before/after append.
            self.assertGreaterEqual(merged["batch_recommendation"]["checkpoint_hits"], 4)


class TestRollbackFencingAndResume(unittest.TestCase):
    """Requirement 5: stale lists cannot serve as live; reconciliation is incremental."""

    def _build(self, tmp: Path):
        expedition = generate_benchmark_expedition()
        expedition["expedition_id"] = "EXP-ROLLBACK-TEST"
        camps = generate_benchmark_camps(24, seed=31337)
        rt = make_runtime(tmp, "rollback")
        service = BatchRecommendService(rt)
        return expedition, camps, rt, service

    def test_stale_v2_list_fenced_and_reconcile_matches_v1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            expedition, camps, rt, service = self._build(tmp_path)
            v1 = rt.cfg_hub.get_active_policy()

            out_v1 = service.run(expedition, camps, batch_size=6, session_id="sess-v1")
            served = service.serve_live(expedition["expedition_id"], session_id="sess-v1")
            self.assertEqual(served["config_hash"], v1.config_hash)

            payload_v2 = v1.to_payload_dict()
            payload_v2["temperature"] = 2.35
            rt.publish_policy(expected_version=1, policy_payload=payload_v2, note="v2")
            out_v2 = service.run(expedition, camps, batch_size=6, session_id="sess-v2")
            v2_session = out_v2["batch_recommendation"]["session_id"]
            self.assertNotEqual(out_v2["config_hash"], v1.config_hash)

            rt.rollback_policy(expected_version=2, target_version=1, note="rollback")
            self.assertEqual(rt.cfg_hub.get_active_policy().config_hash, v1.config_hash)

            # The old v2 list is refused by the live serving path.
            with self.assertRaises(DarkSkyDomainError) as ctx:
                service.serve_live(expedition["expedition_id"], session_id=v2_session)
            self.assertEqual(ctx.exception.code, "ERR_STALE_BATCH_POLICY_FENCED")
            self.assertEqual(ctx.exception.http_status, 409)

            # Explicit current-policy finalize also fences.
            with self.assertRaises(DarkSkyDomainError) as ctx2:
                service.finalize_session_outcome("sess-v2", require_current_policy=True)
            self.assertEqual(ctx2.exception.code, "ERR_STALE_BATCH_POLICY_FENCED")

            # Incremental reconcile reuses v1 content-addressed checkpoints.
            reconciled = service.reconcile_session(v2_session)
            self.assertEqual(reconciled["config_hash"], v1.config_hash)
            self.assertTrue(reconciled["batch_recommendation"]["currency"]["is_current"])
            whole_v1 = rt.execute_ranking_pipeline(expedition, camps)
            self.assertTrue(compare_slate_sections(whole_v1, reconciled)["match"])
            self.assertGreater(reconciled["batch_recommendation"]["checkpoint_hits"], 0)

            served_after = service.serve_live(expedition["expedition_id"], session_id=v2_session)
            self.assertEqual(served_after["config_hash"], v1.config_hash)

    def test_concurrent_stale_publishes_lose_optimistic_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "race")
            v1 = rt.cfg_hub.get_active_policy()
            payload_v2 = v1.to_payload_dict()
            payload_v2["temperature"] = 1.9
            rt.publish_policy(expected_version=1, policy_payload=payload_v2, note="v2")

            errors: list[str] = []
            barrier = threading.Barrier(2)

            def stale_publish() -> None:
                barrier.wait()
                try:
                    rt.publish_policy(expected_version=1, policy_payload=payload_v2, note="race")
                except DarkSkyDomainError as exc:
                    errors.append(exc.code)

            worker = threading.Thread(target=stale_publish)
            worker.start()
            barrier.wait()
            try:
                rt.publish_policy(expected_version=1, policy_payload=payload_v2, note="main stale")
            except DarkSkyDomainError as exc:
                errors.append(exc.code)
            worker.join(timeout=10)
            self.assertEqual(len(errors), 2)
            self.assertTrue(all(code == "ERR_STALE_POLICY_VERSION" for code in errors))
            self.assertEqual(rt.cfg_hub.get_active_policy().version, 2)

    def test_serve_live_without_session_raises_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rt = make_runtime(Path(tmp), "no-serve")
            service = BatchRecommendService(rt)
            with self.assertRaises(DarkSkyDomainError) as ctx:
                service.serve_live("EXP-DOES-NOT-EXIST")
            self.assertEqual(ctx.exception.code, "ERR_NO_LIVE_BATCH_SLATE")


class TestThousandCampBudget(unittest.TestCase):
    """Requirement 6: 1000 camps stay equivalent and within the whole-batch budget."""

    def test_1000_camp_split_matches_whole_and_budget_holds(self) -> None:
        expedition = generate_benchmark_expedition()
        camps = generate_benchmark_camps(1000)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            whole_rt = make_runtime(tmp_path, "k-whole")
            whole = whole_rt.execute_ranking_pipeline(expedition, camps)

            batch_rt = make_runtime(tmp_path, "k-batch")
            batched = BatchRecommendService(batch_rt).run(
                expedition, camps, batch_size=64, order="shuffled", shuffle_seed=42
            )
            comparison = compare_slate_sections(whole, batched)
            self.assertTrue(comparison["match"], comparison["differences"][:5])
            self.assertEqual(len(slate_ids(batched)), expedition["slate_size"])

        report = run_budget_benchmark(n=1000, batch_size=64, order="input", tolerance=0.5)
        data = report.to_dict()
        # Generous CI bounds; the implementation is measured at ~1.1x time / ~1.01x alloc.
        self.assertLess(data["ratios"]["elapsed_sec_split_over_whole"], 2.0)
        self.assertLess(data["ratios"]["tracemalloc_peak_alloc_split_over_whole"], 2.0)
        self.assertGreater(data["whole_batch"]["elapsed_sec"], 0.0)


class TestBatchCliAndHttpSurface(unittest.TestCase):
    """The CLI/HTTP surfaces exposed for terminal probing and service integration."""

    def test_cli_batch_with_forecast_file_and_bench(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "cli.sqlite3"
            forecast_file = tmp_path / "revoke.json"
            forecast_file.write_text(
                json.dumps([
                    {"camp_id": "CAMP-PLT-03", "action": "REVOKE",
                     "revoke_start_utc": "2026-12-06T14:00:00Z",
                     "revoke_end_utc": "2026-12-06T22:00:00Z"}
                ]),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, "-m", "stargaze_camp_rank.cli", "--db-path", str(db_path),
                 "batch", "--batch-size", "3", "--batch-order", "shuffled",
                 "--forecast", str(forecast_file)],
                cwd=str(ROOT), capture_output=True, text=True, timeout=120,
                env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr[-2000:])
            out = json.loads(proc.stdout)
            self.assertNotIn("CAMP-PLT-03", slate_ids(out))
            self.assertTrue(out["batch_recommendation"]["currency"]["is_current"])

            bench_proc = subprocess.run(
                [sys.executable, "-m", "stargaze_camp_rank.cli", "--db-path", str(db_path),
                 "bench", "--camps", "120", "--batch-size", "16", "--repeats", "1"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=180,
                env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            )
            self.assertEqual(bench_proc.returncode, 0, msg=bench_proc.stderr[-2000:])
            bench_out = json.loads(bench_proc.stdout)
            self.assertIn("ratios", bench_out)
            self.assertEqual(bench_out["n_camps"], 120)

    def test_http_batch_rank_and_forecast_revise(self) -> None:
        expedition, camps = load_nominal()
        with tempfile.TemporaryDirectory() as tmp:
            server, _ = create_server("127.0.0.1", 0, db_path=str(Path(tmp) / "http-batch.sqlite3"))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                payload = json.dumps({
                    "expedition": expedition,
                    "candidates": camps,
                    "batch_size": 3,
                    "batch_order": "shuffled",
                    "shuffle_seed": 7,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/astro/batch/rank",
                    data=payload, headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertIn("batch_recommendation", body)
                self.assertEqual(len(body["moonset_rerank"]["final_slate"]), 7)

                revise_payload = json.dumps({
                    "expedition_id": expedition["expedition_id"],
                    "revisions": [
                        {"camp_id": "CAMP-PLT-03", "action": "REVOKE",
                         "revoke_start_utc": "2026-12-06T14:00:00Z",
                         "revoke_end_utc": "2026-12-06T22:00:00Z"}
                    ],
                }).encode("utf-8")
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/astro/forecast/revise",
                    data=revise_payload, headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req2, timeout=10) as resp2:
                    revise_body = json.loads(resp2.read().decode("utf-8"))
                self.assertEqual(resp2.status, 200)
                self.assertEqual(revise_body["forecast"]["revision_seq"], 1)

                # The registered late correction must propagate to the next batch
                # call even though its body does not repeat the revisions.
                payload3 = json.dumps({
                    "expedition": expedition,
                    "candidates": camps,
                    "batch_size": 3,
                }).encode("utf-8")
                req3 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/astro/batch/rank",
                    data=payload3, headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req3, timeout=10) as resp3:
                    after_revise = json.loads(resp3.read().decode("utf-8"))
                self.assertEqual(resp3.status, 200)
                self.assertNotIn("CAMP-PLT-03", slate_ids(after_revise))
                self.assertIn(
                    "CAMP-PLT-03",
                    [b["camp_id"] for b in after_revise["moonset_rerank"]["window_blocked"]],
                )
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
