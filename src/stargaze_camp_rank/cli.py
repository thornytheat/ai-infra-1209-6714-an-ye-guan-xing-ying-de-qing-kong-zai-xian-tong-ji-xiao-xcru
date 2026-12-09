"""CLI subcommands and unified pipeline runtime for stargaze_camp_rank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from stargaze_camp_rank.astro_ctx_prep import prepare_expedition_bundle
from stargaze_camp_rank.astro_rank_log import AstroRankLogService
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

    def execute_ranking_pipeline(
        self,
        expedition_payload: dict[str, Any],
        candidates_payload: list[dict[str, Any]],
        use_batch_welford: bool = False,
        export_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run full 7-stage stargazing camp ranking, diversity mixing, and archiving."""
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

    rank_p = sub.add_parser("rank", help="Rank candidate camps from JSON files")
    rank_p.add_argument("--expedition", default=None, help="Path to expedition JSON payload")
    rank_p.add_argument("--candidates", default=None, help="Path to camp telemetry array JSON")
    rank_p.add_argument("--export", default=None, help="Optional atomic JSON export path")
    rank_p.add_argument("--batch-welford", action="store_true", help="Fit Welford stats on batch")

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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    runtime = StargazeRankRuntime(db_path=args.db_path)

    try:
        if args.command == "demo":
            result = run_demo_scenario(runtime)
        elif args.command == "degraded":
            result = run_degraded_scenario(runtime)
        elif args.command == "rank":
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
            result = runtime.execute_ranking_pipeline(
                expedition_payload=exp,
                candidates_payload=cands,
                use_batch_welford=bool(args.batch_welford),
                export_path=args.export,
            )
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
