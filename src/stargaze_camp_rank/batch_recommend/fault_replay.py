"""Deterministic adversarial replay covering the six split-batch invariants.

Runs the exact failure modes from the task brief end-to-end and returns a structured
report.  Used by the ``fault-replay`` / ``fuzz`` CLI subcommand and by the local
consistency test suite.
"""

from __future__ import annotations

import json
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from stargaze_camp_rank.batch_recommend.benchmark import (
    generate_benchmark_camps,
    generate_benchmark_expedition,
    run_budget_benchmark,
)
from stargaze_camp_rank.batch_recommend.compose import compare_slate_sections
from stargaze_camp_rank.batch_recommend.orchestrator import BatchRecommendService
from stargaze_camp_rank.core import DarkSkyDomainError


def _sample_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "sample_data"


def _load_samples() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sdir = _sample_dir()
    requests = json.loads((sdir / "expedition_requests.json").read_text(encoding="utf-8"))
    camps = json.loads((sdir / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))
    return requests["nominal_expedition"], camps


def _runtime(tmp: Path, name: str):
    # Lazy import to avoid a cli <-> batch_recommend import cycle.
    from stargaze_camp_rank.cli import StargazeRankRuntime

    return StargazeRankRuntime(db_path=tmp / f"{name}.sqlite3")


def _check(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        detail = fn()
        return {"name": name, "ok": bool(detail.get("ok", True)), "detail": detail}
    except Exception as exc:  # noqa: BLE001 - replay must report every fault class
        return {
            "name": name,
            "ok": False,
            "detail": {"error": f"{type(exc).__name__}: {exc}"},
        }


def _check_split_equivalence() -> dict[str, Any]:
    expedition, camps = _load_samples()
    extra = generate_benchmark_camps(40, seed=4242)
    payload = camps + extra
    with tempfile.TemporaryDirectory(prefix="replay-equiv-") as tmp:
        whole_rt = _runtime(Path(tmp), "whole")
        whole = whole_rt.execute_ranking_pipeline(expedition, payload)

        failures: list[str] = []
        cases = [
            (1, "input", 1),
            (2, "input", 1),
            (3, "input", 1),
            (5, "input", 1),
            (8, "input", 1),
            (13, "reverse", 1),
            (7, "shuffled", 101),
            (4, "shuffled", 202),
            (32, "shuffled", 303),
        ]
        for batch_size, order, seed in cases:
            batch_rt = _runtime(Path(tmp), f"batch-{batch_size}-{order}-{seed}")
            service = BatchRecommendService(batch_rt)
            batched = service.run(
                expedition,
                payload,
                batch_size=batch_size,
                order=order,
                shuffle_seed=seed,
            )
            comparison = compare_slate_sections(whole, batched)
            if not comparison["match"]:
                failures.append(
                    f"batch_size={batch_size} order={order} seed={seed}: "
                    f"{comparison['differences'][:3]}"
                )
        return {
            "ok": not failures,
            "cases": len(cases),
            "final_slate": [c["camp_id"] for c in whole["moonset_rerank"]["final_slate"]],
            "failures": failures,
        }


def _check_forecast_withdrawal() -> dict[str, Any]:
    expedition, camps = _load_samples()
    with tempfile.TemporaryDirectory(prefix="replay-forecast-") as tmp:
        runtime = _runtime(Path(tmp), "forecast")
        service = BatchRecommendService(runtime)

        baseline = service.run(expedition, camps, batch_size=3, order="shuffled", shuffle_seed=7)
        baseline_ids = [c["camp_id"] for c in baseline["moonset_rerank"]["final_slate"]]
        assert "CAMP-PLT-03" in baseline_ids  # strong plateau camp is normally ranked

        # 1) Late correction withdraws the ENTIRE clear window of CAMP-PLT-03.
        full_revoke = [
            {
                "camp_id": "CAMP-PLT-03",
                "action": "REVOKE_CLEAR_SLOT",
                "revoke_start_utc": "2026-12-06T14:00:00Z",
                "revoke_end_utc": "2026-12-06T22:00:00Z",
                "reason": "late convective correction: whole clear window withdrawn",
            }
        ]
        withdrawn_full = service.run(
            expedition, camps, batch_size=3, order="input", forecast_revisions=full_revoke
        )
        final_ids = [c["camp_id"] for c in withdrawn_full["moonset_rerank"]["final_slate"]]
        blocked_ids = [b["camp_id"] for b in withdrawn_full["moonset_rerank"]["window_blocked"]]
        full_ok = "CAMP-PLT-03" not in final_ids and "CAMP-PLT-03" in blocked_ids

        # 2) Partial revocation carves [19:00,21:00) out of CAMP-DES-02's clear window.
        partial_revoke = [
            {
                "camp_id": "CAMP-DES-02",
                "action": "REVOKE_CLEAR_SLOT",
                "revoke_start_utc": "2026-12-06T19:00:00Z",
                "revoke_end_utc": "2026-12-06T21:00:00Z",
                "reason": "late cloud band withdraws evening slot",
            }
        ]
        partial = service.run(
            expedition, camps, batch_size=2, order="reverse", forecast_revisions=partial_revoke
        )
        des02 = next(
            (c for c in partial["moonset_rerank"]["final_slate"] if c["camp_id"] == "CAMP-DES-02"),
            None,
        )
        # Original net overlap [13:45, 21:00) = 26100s; after carving [19:00,21:00)
        # the surviving piece is [13:45,19:00) = 18900s = 315.0 minutes.
        partial_ok = (
            des02 is not None
            and abs(des02["clear_overlap_minutes"] - 315.0) < 0.01
            and des02["net_window_end_epoch"] == 1796583600  # 2026-12-06T19:00:00Z
        )

        # 3) A wholesale late REVISE shortens CAMP-ALP-01's window to a tiny sliver,
        #    pushing it below the 30-minute minimum overlap.
        revise = [
            {
                "camp_id": "CAMP-ALP-01",
                "action": "REVISE_CLEAR_WINDOW",
                "clear_start_utc": "2026-12-06T20:45:00Z",
                "clear_end_utc": "2026-12-06T20:55:00Z",
                "reason": "late forecast correction to 10-minute clearing",
            }
        ]
        revised = service.run(expedition, camps, batch_size=4, forecast_revisions=revise)
        revised_ids = [c["camp_id"] for c in revised["moonset_rerank"]["final_slate"]]
        revised_blocked = [b["camp_id"] for b in revised["moonset_rerank"]["window_blocked"]]
        revise_ok = "CAMP-ALP-01" not in revised_ids and "CAMP-ALP-01" in revised_blocked

        # 4) The same runtime/caches must not resurrect withdrawn windows on a repeat.
        repeat = service.run(
            expedition, camps, batch_size=3, order="input", forecast_revisions=full_revoke
        )
        repeat_ids = [c["camp_id"] for c in repeat["moonset_rerank"]["final_slate"]]
        cache_ok = "CAMP-PLT-03" not in repeat_ids

        return {
            "ok": full_ok and partial_ok and revise_ok and cache_ok,
            "baseline_contains_plt03": "CAMP-PLT-03" in baseline_ids,
            "full_withdrawal_removed": full_ok,
            "partial_revocation_minutes": des02["clear_overlap_minutes"] if des02 else None,
            "partial_revocation_boundary_ok": partial_ok,
            "late_revise_blocks_short_window": revise_ok,
            "repeat_run_still_excludes_withdrawn": cache_ok,
        }


def _check_out_of_order_backfill() -> dict[str, Any]:
    expedition = generate_benchmark_expedition()
    expedition = dict(expedition)
    expedition["expedition_id"] = "EXP-REPLAY-BACKFILL"
    camps = generate_benchmark_camps(36, seed=777)
    initial = camps[:12]
    backfill = camps[12:]
    with tempfile.TemporaryDirectory(prefix="replay-backfill-") as tmp:
        whole_rt = _runtime(Path(tmp), "whole")
        whole = whole_rt.execute_ranking_pipeline(expedition, camps)

        rt = _runtime(Path(tmp), "batch")
        service = BatchRecommendService(rt)
        session = service.create_session(
            expedition, initial, batch_size=3, order="shuffled", shuffle_seed=99
        )
        # 12 camps / batch_size 3 -> 4 slices; workers report in scrambled order.
        for slice_index in (3, 0, 2, 1):
            service.process_slice(session.session_id, slice_index)
        partial = service.finalize_session(session.session_id)
        partial_ids = [c["camp_id"] for c in partial["moonset_rerank"]["final_slate"]]

        # Fill the vacancies: append the remaining 24 camps and reconcile the union.
        service.append_candidates(session.session_id, backfill, batch_size=3)
        merged = service.finalize_session(session.session_id)
        comparison = compare_slate_sections(whole, merged)
        return {
            "ok": comparison["match"],
            "initial_partial_slate_size": len(partial_ids),
            "initial_partial_ids": partial_ids,
            "merged_slate": [c["camp_id"] for c in merged["moonset_rerank"]["final_slate"]],
            "comparison": comparison,
        }


def _check_rollback_fence_and_reconcile() -> dict[str, Any]:
    expedition = generate_benchmark_expedition()
    expedition = dict(expedition)
    expedition["expedition_id"] = "EXP-REPLAY-ROLLBACK"
    camps = generate_benchmark_camps(24, seed=31337)
    with tempfile.TemporaryDirectory(prefix="replay-rollback-") as tmp:
        rt = _runtime(Path(tmp), "rollback")
        service = BatchRecommendService(rt)

        v1 = rt.cfg_hub.get_active_policy()
        out_v1 = service.run(expedition, camps, batch_size=6, session_id="sess-v1")
        served_v1 = service.serve_live(expedition["expedition_id"], session_id="sess-v1")
        serve_v1_ok = served_v1["config_hash"] == v1.config_hash

        payload_v2 = v1.to_payload_dict()
        payload_v2["temperature"] = 2.35
        payload_v2["clear_window_decay"]["half_life_minutes"] = 37.5
        pub = rt.publish_policy(expected_version=1, policy_payload=payload_v2, note="replay v2")
        assert pub["active_version"] == 2

        out_v2 = service.run(expedition, camps, batch_size=6, session_id="sess-v2")
        v2_hash = out_v2["config_hash"]
        v2_session = out_v2["batch_recommendation"]["session_id"]
        assert v2_hash != v1.config_hash

        # Concurrent stale publish must lose the optimistic-lock race.
        conflict_errors: list[str] = []
        barrier = threading.Barrier(2)

        def stale_publish() -> None:
            barrier.wait()
            try:
                rt.publish_policy(expected_version=1, policy_payload=payload_v2, note="stale race")
            except DarkSkyDomainError as exc:
                conflict_errors.append(exc.code)

        worker = threading.Thread(target=stale_publish)
        worker.start()
        barrier.wait()
        # The main thread also attempts a stale expected_version=1 publish; v2 is active.
        try:
            rt.publish_policy(expected_version=1, policy_payload=payload_v2, note="main stale")
        except DarkSkyDomainError as exc:
            conflict_errors.append(exc.code)
        worker.join()
        race_ok = all(code == "ERR_STALE_POLICY_VERSION" for code in conflict_errors) and conflict_errors

        # Roll the live pointer back to v1 while the v2 list is still around.
        rb = rt.rollback_policy(expected_version=2, target_version=1, note="replay rollback")
        assert rb["active_version"] == 1
        active_after = rt.cfg_hub.get_active_policy()
        rollback_ok = active_after.config_hash == v1.config_hash

        # The old v2 strategy list must NOT be servable as the live network slate.
        fence_error = None
        try:
            service.serve_live(expedition["expedition_id"], session_id=v2_session)
        except DarkSkyDomainError as exc:
            fence_error = exc.code
        fence_ok = fence_error == "ERR_STALE_BATCH_POLICY_FENCED"

        # Incremental reconciliation reuses v1 content-addressed slice checkpoints
        # and reproduces the whole-batch v1 slate without recomputing from scratch.
        reconciled = service.reconcile_session(v2_session)
        recon_currency = reconciled["batch_recommendation"]["currency"]
        recon_meta = reconciled["batch_recommendation"]
        whole_v1 = rt.execute_ranking_pipeline(expedition, camps)
        comparison = compare_slate_sections(whole_v1, reconciled)
        reconcile_ok = (
            reconciled["config_hash"] == v1.config_hash
            and recon_currency["is_current"] is True
            and comparison["match"]
            and recon_meta["checkpoint_hits"] > 0
        )

        served_after = service.serve_live(expedition["expedition_id"], session_id=v2_session)
        serve_after_ok = served_after["config_hash"] == v1.config_hash

        return {
            "ok": serve_v1_ok and race_ok and rollback_ok and fence_ok and reconcile_ok and serve_after_ok,
            "serve_v1_current": serve_v1_ok,
            "optimistic_lock_race_rejected": race_ok,
            "rollback_restores_v1_hash": rollback_ok,
            "stale_v2_list_fenced": fence_ok,
            "reconcile_reuses_checkpoints": recon_meta["checkpoint_hits"],
            "reconcile_matches_whole_v1": comparison["match"],
            "reconcile_differences": comparison["differences"][:3],
            "serve_after_reconcile_current": serve_after_ok,
        }


def _check_budget_1000() -> dict[str, Any]:
    report = run_budget_benchmark(n=1000, batch_size=64, order="input", tolerance=0.25)
    data = report.to_dict()
    return {
        "ok": report.time_ratio <= 1.5 and report.peak_alloc_ratio <= 2.0,
        "report": data,
    }


def run_fault_replay(include_budget: bool = True) -> dict[str, Any]:
    """Execute the full adversarial replay and return the aggregate report."""
    checks = [
        _check("split_equivalence_all_orders_and_sizes", _check_split_equivalence),
        _check("forecast_withdrawal_and_late_correction", _check_forecast_withdrawal),
        _check("out_of_order_slices_and_vacancy_backfill", _check_out_of_order_backfill),
        _check("concurrent_rollback_fence_and_incremental_reconcile", _check_rollback_fence_and_reconcile),
    ]
    if include_budget:
        checks.append(_check("thousand_camp_time_memory_budget", _check_budget_1000))
    return {
        "scenario": "stargaze_batch_fault_replay",
        "ok": all(item["ok"] for item in checks),
        "check_count": len(checks),
        "passed": sum(1 for item in checks if item["ok"]),
        "checks": checks,
    }


def main() -> int:
    report = run_fault_replay()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
