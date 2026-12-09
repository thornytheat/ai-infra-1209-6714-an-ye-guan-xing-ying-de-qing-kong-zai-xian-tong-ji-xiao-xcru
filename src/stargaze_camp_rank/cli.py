"""CLI subcommands and unified pipeline runtime for stargaze_camp_rank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from stargaze_camp_rank.astro_ctx_prep import prepare_expedition_bundle
from stargaze_camp_rank.astro_rank_log import AstroRankLogService
from stargaze_camp_rank.batch_recommend import (
    BatchRecommendService,
    ClearForecastBook,
    run_budget_benchmark,
    run_fault_replay,
    run_isolated_budget_benchmark,
)
from stargaze_camp_rank.bortle_welford import (
    build_frozen_stats_from_priors,
    fit_welford_stats,
)
from stargaze_camp_rank.core import DarkSkyDomainError, DarkSkyWalStore
from stargaze_camp_rank.darksky_cfg_hub import (
    DarkSkyCfgHubService,
    PolicyPublishRequest,
    PolicyRollbackRequest,
    load_default_policy_payload,
)
from stargaze_camp_rank.moonset_rerank import MoonsetRerankService
from stargaze_camp_rank.sky_fine_ranker import SkyFineRankerService
from stargaze_camp_rank.terrain_div_mix import mix_terrain_slate


def default_sample_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_data"


def default_config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "configs"


class StargazeRankRuntime:
    """Coordinator composing all seven domain subpackages over shared WAL state."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        config_dir: str | Path | None = None,
    ) -> None:
        self.store = DarkSkyWalStore(db_path=db_path)
        self.cfg_hub = DarkSkyCfgHubService(
            self.store,
            config_dir=config_dir if config_dir is not None else default_config_dir(),
        )
        self.fine_ranker = SkyFineRankerService(self.store)
        self.moonset_reranker = MoonsetRerankService(self.store)
        self.rank_logger = AstroRankLogService(self.store)
        self.stage_order = self.cfg_hub.verify_stage_graph()
        # Process-wide forecast revision books keyed by expedition_id.  A late
        # correction posted to /api/astro/forecast/revise is then honored by every
        # subsequent rank/batch call for that expedition even when the request body
        # does not repeat the revisions.
        self.forecast_books: dict[str, ClearForecastBook] = {}

    def apply_forecast_revisions(
        self,
        expedition_id: str,
        revisions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Record late forecast corrections/withdrawals into the runtime registry."""
        book = self.forecast_books.get(expedition_id) or ClearForecastBook(
            expedition_id=expedition_id
        )
        book.add_many(revisions)
        self.forecast_books[expedition_id] = book
        return book.to_dict()

    def _resolve_forecast_book(
        self,
        expedition_id: str,
        forecast_revisions: list[dict[str, Any]] | None,
        forecast_book: ClearForecastBook | None,
    ) -> ClearForecastBook | None:
        if forecast_book is not None:
            return forecast_book
        if forecast_revisions:
            return ClearForecastBook(expedition_id=expedition_id, revisions=forecast_revisions)
        registered = self.forecast_books.get(expedition_id)
        if registered is not None and registered.revision_seq > 0:
            return registered
        return None

    def execute_ranking_pipeline(
        self,
        expedition_payload: dict[str, Any],
        candidates_payload: list[dict[str, Any]],
        use_batch_welford: bool = False,
        export_path: str | Path | None = None,
        forecast_revisions: list[dict[str, Any]] | None = None,
        forecast_book: ClearForecastBook | None = None,
        batch_size: int | None = None,
        batch_order: str = "input",
        shuffle_seed: int = 20261209,
    ) -> dict[str, Any]:
        """Run full 7-stage stargazing camp ranking, diversity mixing, and archiving.

        When ``batch_size`` is provided (>1), delegate to the order-independent split-batch
        consensus engine so callers using the original entry point get identical
        whole-batch semantics for sliced processing.
        """
        if batch_size is not None and batch_size > 1:
            return self.execute_batched_ranking_pipeline(
                expedition_payload=expedition_payload,
                candidates_payload=candidates_payload,
                batch_size=batch_size,
                batch_order=batch_order,
                shuffle_seed=shuffle_seed,
                forecast_revisions=forecast_revisions,
                forecast_book=forecast_book,
                use_batch_welford=use_batch_welford,
                export_path=export_path,
            )

        policy = self.cfg_hub.get_active_policy()
        bundle = prepare_expedition_bundle(expedition_payload, candidates_payload)

        if use_batch_welford and bundle.eligible_camps:
            frozen_stats = fit_welford_stats(bundle.eligible_camps, eps=policy.welford_eps)
        else:
            frozen_stats = build_frozen_stats_from_priors(
                policy.calibration_priors,
                eps=policy.welford_eps,
            )

        fine_result = self.fine_ranker.score_candidates(
            expedition=bundle.expedition,
            camps=bundle.eligible_camps,
            policy=policy,
            frozen_stats=frozen_stats,
        )
        diversity_result = mix_terrain_slate(
            ranked_camps=fine_result.ranked_camps,
            slate_size=bundle.expedition.slate_size,
            terrain_weights=policy.terrain_weights,
            window_size=policy.sliding_window["window_size"],
            max_same_terrain=policy.sliding_window["max_same_terrain"],
            max_same_bortle=policy.sliding_window["max_same_bortle"],
            preferred_terrains=bundle.expedition.preferred_terrains,
        )

        expedition_id = str(expedition_payload.get("expedition_id", ""))
        active_book = self._resolve_forecast_book(
            expedition_id, forecast_revisions, forecast_book
        )
        if active_book is not None and active_book.revision_seq > 0:
            # Forecast corrections/withdrawals replace the single clear interval with
            # the effective half-open fragments (withdrawn slots subtracted).
            fragments_by_camp = active_book.fragments_by_camp(diversity_result.slots)
            rerank_result = self.moonset_reranker.rerank_with_clear_fragments(
                expedition=bundle.expedition,
                diversity_result=diversity_result,
                policy=policy,
                fragments_by_camp=fragments_by_camp,
                ood_rejected_count=len(fine_result.ood_rejected),
            )
        else:
            rerank_result = self.moonset_reranker.rerank(
                expedition=bundle.expedition,
                diversity_result=diversity_result,
                policy=policy,
                ood_rejected_count=len(fine_result.ood_rejected),
            )

        quarantined_dicts = [q.to_dict() for q in bundle.quarantined_camps]
        ood_dicts = [o.to_dict() for o in fine_result.ood_rejected]
        archived = self.rank_logger.archive_rerank_outcome(
            expedition_id=bundle.expedition.expedition_id,
            policy=policy,
            rerank_result=rerank_result,
            quarantined_items=quarantined_dicts,
            ood_items=ood_dicts,
            diversity_metrics={
                "target_quotas": diversity_result.target_quotas,
                "actual_counts": diversity_result.actual_counts,
                "quota_sum_conserved": diversity_result.quota_sum_conserved,
                "relaxed_slots": diversity_result.relaxed_slots,
            },
            export_path=export_path,
        )

        return {
            "run_id": archived.run_id,
            "expedition": bundle.expedition.to_dict(),
            "policy_version": policy.version,
            "config_hash": policy.config_hash,
            "pool_status": rerank_result.pool_status,
            "warnings": list(bundle.warnings),
            "welford_stats": frozen_stats.to_dict(),
            "fine_ranking": fine_result.to_dict(),
            "terrain_diversity": diversity_result.to_dict(),
            "moonset_rerank": rerank_result.to_dict(),
            "quarantined_camps": quarantined_dicts,
            "archive_record": archived.to_dict(),
        }

    def execute_batched_ranking_pipeline(
        self,
        expedition_payload: dict[str, Any],
        candidates_payload: list[dict[str, Any]],
        *,
        batch_size: int = 64,
        batch_order: str = "input",
        shuffle_seed: int = 20261209,
        forecast_revisions: list[dict[str, Any]] | None = None,
        forecast_book: ClearForecastBook | None = None,
        session_id: str | None = None,
        resume: bool = True,
        use_batch_welford: bool = False,
        export_path: str | Path | None = None,
        require_current_policy: bool = False,
        durable: bool = False,
    ) -> dict[str, Any]:
        """Split camps into batches and converge to the whole-batch-equivalent slate.

        Slice processing order and later vacancy backfill cannot change the dark-night
        scores, terrain quota/ranking, or final moonset slate because all cross-camp
        normalization, quota allocation, and window reranking happen in one global merge.
        """
        expedition_id = str(expedition_payload.get("expedition_id", ""))
        effective_forecast = self._resolve_forecast_book(
            expedition_id, forecast_revisions, forecast_book
        )
        service = BatchRecommendService(self, durable=durable)
        return service.run(
            expedition_payload,
            candidates_payload,
            batch_size=batch_size,
            order=batch_order,
            shuffle_seed=shuffle_seed,
            forecast_revisions=effective_forecast,
            session_id=session_id,
            use_batch_welford=use_batch_welford,
            export_path=export_path,
            require_current_policy=require_current_policy,
        )

    def publish_policy(
        self,
        expected_version: int,
        policy_payload: dict[str, Any],
        note: str = "",
    ) -> dict[str, Any]:
        req = PolicyPublishRequest(
            expected_version=expected_version,
            policy_payload=policy_payload,
            note=note,
        )
        return self.cfg_hub.publish(req).to_dict()

    def rollback_policy(
        self,
        expected_version: int,
        target_version: int,
        note: str = "",
    ) -> dict[str, Any]:
        req = PolicyRollbackRequest(
            expected_version=expected_version,
            target_version=target_version,
            note=note,
        )
        return self.cfg_hub.rollback(req).to_dict()

    def query_logs(self, limit: int = 20, expedition_id: str | None = None) -> dict[str, Any]:
        policy = self.cfg_hub.get_active_policy()
        return self.rank_logger.query_logs(policy=policy, limit=limit, expedition_id=expedition_id).to_dict()


# Compatibility aliases for the split-batch entry point.
StargazeRankRuntime.run_batched_ranking_pipeline = (
    StargazeRankRuntime.execute_batched_ranking_pipeline
)
StargazeRankRuntime.recommend_batched = StargazeRankRuntime.execute_batched_ranking_pipeline
StargazeRankRuntime.batch_recommend = StargazeRankRuntime.execute_batched_ranking_pipeline


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_demo_scenario(runtime: StargazeRankRuntime, sample_dir: Path | None = None) -> dict[str, Any]:
    sdir = sample_dir or default_sample_dir()
    requests = _load_json(sdir / "expedition_requests.json")
    candidates = _load_json(sdir / "camp_telemetry_nominal.json")
    return runtime.execute_ranking_pipeline(
        expedition_payload=requests["nominal_expedition"],
        candidates_payload=candidates,
    )


def run_degraded_scenario(runtime: StargazeRankRuntime, sample_dir: Path | None = None) -> dict[str, Any]:
    sdir = sample_dir or default_sample_dir()
    requests = _load_json(sdir / "expedition_requests.json")
    degraded_candidates = _load_json(sdir / "camp_telemetry_degraded.json")
    mixed_outcome = runtime.execute_ranking_pipeline(
        expedition_payload=requests["nominal_expedition"],
        candidates_payload=degraded_candidates,
        use_batch_welford=True,
    )
    empty_outcome = runtime.execute_ranking_pipeline(
        expedition_payload=requests["empty_pool_expedition"],
        candidates_payload=[],
    )
    return {
        "scenario": "degraded_telemetry_and_empty_pool",
        "degraded_telemetry_run": mixed_outcome,
        "empty_pool_run": empty_outcome,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stargaze-camp-rank",
        description="Dark-sky stargazing camp fine-ranking and moonset reranking CLI",
    )
    parser.add_argument("--db-path", default=None, help="SQLite WAL database path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run nominal stargazing camp ranking demo")
    sub.add_parser("degraded", help="Run degraded telemetry and empty-pool demonstration")

    rank_p = sub.add_parser("rank", aliases=["run"], help="Rank candidate camps from JSON files")
    rank_p.add_argument("--expedition", default=None, help="Path to expedition JSON payload")
    rank_p.add_argument("--candidates", default=None, help="Path to camp telemetry array JSON")
    rank_p.add_argument("--export", default=None, help="Optional atomic JSON export path")
    rank_p.add_argument("--batch-welford", action="store_true", help="Fit Welford stats on batch")
    rank_p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="When set (>1), run the order-independent split-batch consensus engine",
    )
    rank_p.add_argument(
        "--batch-order",
        choices=["input", "reverse", "shuffled"],
        default="input",
        help="Slice processing order for split-batch mode",
    )
    rank_p.add_argument("--shuffle-seed", type=int, default=20261209, help="Seed for shuffled slice order")
    rank_p.add_argument(
        "--forecast", "--forecast-file",
        default=None,
        help="Path to forecast revision JSON (array or {'revisions': [...]} )",
    )

    batch_p = sub.add_parser(
        "batch",
        aliases=["batch-recommend", "split-batch", "recommend-batch", "batch-rank"],
        help="Split camps into batches and converge to the whole-batch-equivalent slate",
    )
    batch_p.add_argument("--expedition", default=None, help="Path to expedition JSON payload")
    batch_p.add_argument("--candidates", default=None, help="Path to camp telemetry array JSON")
    batch_p.add_argument("--export", default=None, help="Optional atomic JSON export path")
    batch_p.add_argument("--batch-size", "--size", type=int, default=64, help="Camps per slice (default 64)")
    batch_p.add_argument(
        "--batch-order", "--order",
        choices=["input", "reverse", "shuffled"],
        default="input",
        help="Slice processing order (merge is always order-independent)",
    )
    batch_p.add_argument("--shuffle-seed", type=int, default=20261209, help="Deterministic shuffle seed")
    batch_p.add_argument("--forecast", "--forecast-file", default=None, help="Path to forecast revisions JSON")
    batch_p.add_argument("--session-id", default=None, help="Optional batch session id")
    batch_p.add_argument("--batch-welford", action="store_true", help="Fit global Welford stats over the union")
    batch_p.add_argument(
        "--durable-checkpoints",
        action="store_true",
        help="Persist per-slice map artifacts and session state to SQLite for cross-call resume",
    )
    batch_p.add_argument(
        "--require-current-policy",
        action="store_true",
        help="Exit with 409-style error when the pinned policy is no longer active",
    )

    bench_p = sub.add_parser(
        "bench",
        help="Benchmark whole vs split batch time and peak memory (default 1000 camps)",
    )
    bench_p.add_argument("--camps", type=int, default=1000, help="Number of synthetic camps (default 1000)")
    bench_p.add_argument("--batch-size", type=int, default=64, help="Split-batch slice size")
    bench_p.add_argument("--order", choices=["input", "reverse", "shuffled"], default="input")
    bench_p.add_argument("--seed", type=int, default=20261209)
    bench_p.add_argument("--tolerance", type=float, default=0.0, help="Allowed ratio overage")
    bench_p.add_argument("--repeats", type=int, default=3, help="Subprocess repetitions (best time / max RSS)")
    bench_p.add_argument(
        "--in-process",
        action="store_true",
        help="Use in-process tracemalloc measurement instead of fresh subprocess RSS",
    )
    bench_p.add_argument(
        "--strict-budget",
        action="store_true",
        help="Exit non-zero if split-batch exceeds the measured whole-batch budget",
    )

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay out-of-order batches, forecast withdrawals, rollback fencing, and budget",
    )

    pub_p = sub.add_parser("publish", help="Publish a new ranking policy version")
    pub_p.add_argument("--expected-version", type=int, required=True)
    pub_p.add_argument("--policy-file", default=None, help="Path to policy JSON file")
    pub_p.add_argument("--temperature", type=float, default=None, help="Override temperature")
    pub_p.add_argument("--half-life-minutes", type=float, default=None, help="Override decay half-life")
    pub_p.add_argument("--note", default="cli publish")

    rb_p = sub.add_parser("rollback", help="Rollback active policy to a historical version")
    rb_p.add_argument("--expected-version", type=int, required=True)
    rb_p.add_argument("--target-version", type=int, required=True)
    rb_p.add_argument("--note", default="cli rollback")

    log_p = sub.add_parser("logs", help="Query archived ranking runs")
    log_p.add_argument("--limit", type=int, default=20)
    log_p.add_argument("--expedition-id", default=None)
    return parser


def _load_forecast_revisions(path: str | Path | None) -> list[dict[str, Any]] | None:
    if not path:
        return None
    data = _load_json(path)
    if isinstance(data, dict) and isinstance(data.get("revisions"), list):
        data = data["revisions"]
    if not isinstance(data, list):
        raise DarkSkyDomainError(
            code="ERR_INVALID_FORECAST_FILE",
            message="Forecast file must be a JSON array or an object with a 'revisions' array",
            http_status=400,
        )
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Normalize user-facing command aliases to canonical dispatch names.
    command_aliases = {
        "run": "rank",
        "fuzz": "fault-replay",
        "batch-recommend": "batch",
        "split-batch": "batch",
        "recommend-batch": "batch",
        "batch-rank": "batch",
    }
    args.command = command_aliases.get(args.command, args.command)
    runtime = StargazeRankRuntime(db_path=args.db_path)

    try:
        if args.command == "demo":
            result = run_demo_scenario(runtime)
        elif args.command == "degraded":
            result = run_degraded_scenario(runtime)
        elif args.command in ("rank", "run"):
            sdir = default_sample_dir()
            exp = (
                _load_json(args.expedition)
                if args.expedition
                else _load_json(sdir / "expedition_requests.json")["nominal_expedition"]
            )
            cands = (
                _load_json(args.candidates)
                if args.candidates
                else _load_json(sdir / "camp_telemetry_nominal.json")
            )
            forecast_revisions = _load_forecast_revisions(getattr(args, "forecast", None))
            if args.batch_size:
                result = runtime.execute_batched_ranking_pipeline(
                    exp,
                    cands,
                    batch_size=args.batch_size,
                    batch_order=args.batch_order,
                    shuffle_seed=args.shuffle_seed,
                    forecast_revisions=forecast_revisions,
                    use_batch_welford=bool(args.batch_welford),
                    export_path=args.export,
                )
            else:
                result = runtime.execute_ranking_pipeline(
                    expedition_payload=exp,
                    candidates_payload=cands,
                    use_batch_welford=bool(args.batch_welford),
                    export_path=args.export,
                    forecast_revisions=forecast_revisions,
                )
        elif args.command == "batch":
            sdir = default_sample_dir()
            exp = (
                _load_json(args.expedition)
                if args.expedition
                else _load_json(sdir / "expedition_requests.json")["nominal_expedition"]
            )
            cands = (
                _load_json(args.candidates)
                if args.candidates
                else _load_json(sdir / "camp_telemetry_nominal.json")
            )
            forecast_revisions = _load_forecast_revisions(args.forecast)
            result = runtime.execute_batched_ranking_pipeline(
                exp,
                cands,
                batch_size=args.batch_size,
                batch_order=args.batch_order,
                shuffle_seed=args.shuffle_seed,
                forecast_revisions=forecast_revisions,
                session_id=args.session_id,
                use_batch_welford=bool(args.batch_welford),
                export_path=args.export,
                require_current_policy=bool(args.require_current_policy),
                durable=bool(getattr(args, "durable_checkpoints", False)),
            )
        elif args.command == "bench":
            if getattr(args, "in_process", False):
                report = run_budget_benchmark(
                    n=args.camps,
                    batch_size=args.batch_size,
                    order=args.order,
                    seed=args.seed,
                    tolerance=args.tolerance,
                )
                result = report.to_dict()
                within_budget = report.within_budget
            else:
                result = run_isolated_budget_benchmark(
                    n=args.camps,
                    batch_size=args.batch_size,
                    order=args.order,
                    seed=args.seed,
                    repeats=args.repeats,
                    tolerance=args.tolerance,
                )
                within_budget = bool(result["budget"]["within_budget"])
            if args.strict_budget and not within_budget:
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 2
        elif args.command in ("fault-replay", "fuzz"):
            result = run_fault_replay()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("ok") else 2
        elif args.command == "publish":
            payload = (
                _load_json(args.policy_file)
                if args.policy_file
                else load_default_policy_payload(default_config_dir())
            )
            if args.temperature is not None:
                payload["temperature"] = args.temperature
            if args.half_life_minutes is not None:
                payload.setdefault("clear_window_decay", {})["half_life_minutes"] = args.half_life_minutes
            result = runtime.publish_policy(
                expected_version=args.expected_version,
                policy_payload=payload,
                note=args.note,
            )
        elif args.command == "rollback":
            result = runtime.rollback_policy(
                expected_version=args.expected_version,
                target_version=args.target_version,
                note=args.note,
            )
        elif args.command == "logs":
            result = runtime.query_logs(limit=args.limit, expedition_id=args.expedition_id)
        else:
            raise DarkSkyDomainError("ERR_UNKNOWN_COMMAND", f"Unknown command {args.command}", 400)
    except DarkSkyDomainError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
