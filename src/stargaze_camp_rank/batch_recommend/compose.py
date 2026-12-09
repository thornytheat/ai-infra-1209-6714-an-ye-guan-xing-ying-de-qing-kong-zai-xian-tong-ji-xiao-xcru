"""Global merge stage: assemble slice artifacts into the whole-batch-equivalent slate.

This is the only place where cross-camp normalization probabilities are computed,
terrain quotas are allocated over the full union, and the moonset decay rerank runs.
Because every input is ordered by the global eligible sequence, the produced
``fine_ranking`` / ``terrain_diversity`` / ``moonset_rerank`` sections are
bit-for-bit the same as a single whole-batch ``execute_ranking_pipeline`` call.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Sequence

from stargaze_camp_rank.astro_ctx_prep.contracts import PreparedExpeditionBundle
from stargaze_camp_rank.batch_recommend.contracts import CampScoreArtifact, PolicyCurrency
from stargaze_camp_rank.batch_recommend.forecast_book import ClearForecastBook
from stargaze_camp_rank.core import canonical_config_hash
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyPolicySnapshot
from stargaze_camp_rank.sky_fine_ranker.contracts import (
    FineRankedCamp,
    FineRankingResult,
    OodRejectedCamp,
)
from stargaze_camp_rank.sky_fine_ranker.free_energy_scorer import (
    shifted_logsumexp_softmax,
)
from stargaze_camp_rank.terrain_div_mix import mix_terrain_slate


def _iso_epoch(epoch: int) -> str:
    from datetime import datetime, timezone

    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def rebuild_fine_ranking(
    artifacts: Sequence[CampScoreArtifact],
    ood_records: Sequence[tuple[int, OodRejectedCamp]],
    policy: DarkSkyPolicySnapshot,
    padding_ignored: int,
) -> FineRankingResult:
    """Run the global Softmax over all accepted logits and rebuild the ranker result."""
    accepted = sorted((art for art in artifacts if art.accepted and art.raw_logit is not None),
                      key=lambda art: art.seq)
    logits = [float(art.raw_logit) for art in accepted]  # type: ignore[arg-type]
    _, probs, decimal_probs = shifted_logsumexp_softmax(logits, temperature=policy.temperature)

    ranked_list: list[FineRankedCamp] = []
    for art, prob, decimal_prob in zip(accepted, probs, decimal_probs):
        ranked_list.append(
            FineRankedCamp(
                camp_id=art.camp_id,
                name=art.name,
                terrain=art.terrain,
                bortle_class=art.bortle_class,
                raw_logit=float(art.raw_logit),  # type: ignore[arg-type]
                calibrated_prob=prob,
                decimal_prob=decimal_prob,
                free_energy=art.free_energy,
                channel_logits=art.channel_logits,
                moonset_start_epoch=art.moonset_start_epoch,
                moonset_end_epoch=art.moonset_end_epoch,
                clear_start_epoch=art.clear_start_epoch,
                clear_end_epoch=art.clear_end_epoch,
                moonset_start_iso=art.moonset_start_iso or _iso_epoch(art.moonset_start_epoch),
                moonset_end_iso=art.moonset_end_iso or _iso_epoch(art.moonset_end_epoch),
                clear_start_iso=art.clear_start_iso or _iso_epoch(art.clear_start_epoch),
                clear_end_iso=art.clear_end_iso or _iso_epoch(art.clear_end_epoch),
                sqm_mag=art.sqm_mag,
                cloud_cover_idx=art.cloud_cover_idx,
                seeing_arcsec=art.seeing_arcsec,
            )
        )

    ranked_list.sort(key=lambda item: (-item.calibrated_prob, item.bortle_class, item.camp_id))
    prob_sum = sum((item.decimal_prob for item in ranked_list), Decimal("0"))

    ordered_ood = tuple(
        ood for _, ood in sorted(ood_records, key=lambda pair: pair[0])
    )
    return FineRankingResult(
        config_hash=policy.config_hash,
        policy_version=policy.version,
        ranked_camps=tuple(ranked_list),
        ood_rejected=ordered_ood,
        decimal_prob_sum=prob_sum,
        cache_hit=False,
        padding_ignored=padding_ignored,
    )


def compose_batch_result(
    *,
    runtime: Any,
    bundle: PreparedExpeditionBundle,
    artifacts: Sequence[CampScoreArtifact],
    ood_records: Sequence[tuple[int, OodRejectedCamp]],
    policy: DarkSkyPolicySnapshot,
    frozen_stats: Any,
    forecast_book: ClearForecastBook | None,
    currency: PolicyCurrency,
    batch_meta: dict[str, Any],
    archive: bool = True,
    export_path: str | None = None,
) -> dict[str, Any]:
    """Run global mix + rerank + archive and assemble the runtime-shaped response."""
    expedition = bundle.expedition
    padding_ignored = sum(1 for camp in bundle.eligible_camps if camp.is_padding)

    fine_result = rebuild_fine_ranking(
        artifacts=artifacts,
        ood_records=ood_records,
        policy=policy,
        padding_ignored=padding_ignored,
    )

    diversity_result = mix_terrain_slate(
        ranked_camps=fine_result.ranked_camps,
        slate_size=expedition.slate_size,
        terrain_weights=policy.terrain_weights,
        window_size=policy.sliding_window["window_size"],
        max_same_terrain=policy.sliding_window["max_same_terrain"],
        max_same_bortle=policy.sliding_window["max_same_bortle"],
        preferred_terrains=expedition.preferred_terrains,
    )

    ood_count = len(fine_result.ood_rejected)
    if forecast_book is not None and forecast_book.revision_seq > 0:
        fragments_by_camp = forecast_book.fragments_by_camp(diversity_result.slots)
        rerank_result = runtime.moonset_reranker.rerank_with_clear_fragments(
            expedition=expedition,
            diversity_result=diversity_result,
            policy=policy,
            fragments_by_camp=fragments_by_camp,
            ood_rejected_count=ood_count,
        )
    else:
        rerank_result = runtime.moonset_reranker.rerank(
            expedition=expedition,
            diversity_result=diversity_result,
            policy=policy,
            ood_rejected_count=ood_count,
        )

    quarantined_dicts = [q.to_dict() for q in bundle.quarantined_camps]
    ood_dicts = [o.to_dict() for o in fine_result.ood_rejected]

    archived = None
    if archive:
        archived = runtime.rank_logger.archive_rerank_outcome(
            expedition_id=expedition.expedition_id,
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

    meta = dict(batch_meta)
    meta["currency"] = currency.to_dict()
    meta["merge_digest"] = canonical_config_hash(
        {
            "artifact_ids": [a.camp_id for a in sorted(artifacts, key=lambda a: a.seq)],
            "logits": [a.raw_logit for a in sorted(artifacts, key=lambda a: a.seq) if a.accepted],
            "policy_config_hash": policy.config_hash,
            "forecast_digest": forecast_book.digest() if forecast_book is not None else None,
        }
    )

    return {
        "run_id": archived.run_id if archived is not None else None,
        "expedition": expedition.to_dict(),
        "policy_version": policy.version,
        "config_hash": policy.config_hash,
        "pool_status": rerank_result.pool_status,
        "warnings": list(bundle.warnings),
        "welford_stats": frozen_stats.to_dict(),
        "fine_ranking": fine_result.to_dict(),
        "terrain_diversity": diversity_result.to_dict(),
        "moonset_rerank": rerank_result.to_dict(),
        "quarantined_camps": quarantined_dicts,
        "archive_record": archived.to_dict() if archived is not None else None,
        "batch_recommendation": meta,
    }


def compare_slate_sections(whole: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
    """Deep-compare the three consistency-critical sections of two pipeline outputs."""
    differences: list[str] = []

    whole_fine = whole.get("fine_ranking", {})
    batch_fine = batch.get("fine_ranking", {})
    whole_fine_ids = [c["camp_id"] for c in whole_fine.get("ranked_camps", [])]
    batch_fine_ids = [c["camp_id"] for c in batch_fine.get("ranked_camps", [])]
    if whole_fine_ids != batch_fine_ids:
        differences.append(
            f"fine_ranking order mismatch: whole={whole_fine_ids} batch={batch_fine_ids}"
        )
    else:
        for w, b in zip(whole_fine.get("ranked_camps", []), batch_fine.get("ranked_camps", [])):
            for key in ("raw_logit", "calibrated_prob", "decimal_prob", "free_energy"):
                wv, bv = w.get(key), b.get(key)
                if key == "decimal_prob":
                    if str(wv) != str(bv):
                        differences.append(f"fine {w['camp_id']}.{key}: {wv} != {bv}")
                elif abs(float(wv) - float(bv)) > 1e-9:
                    differences.append(f"fine {w['camp_id']}.{key}: {wv} != {bv}")

    whole_div = whole.get("terrain_diversity", {})
    batch_div = batch.get("terrain_diversity", {})
    if whole_div.get("target_quotas") != batch_div.get("target_quotas"):
        differences.append(
            f"target_quotas mismatch: {whole_div.get('target_quotas')} != {batch_div.get('target_quotas')}"
        )
    whole_div_ids = [s["camp_id"] for s in whole_div.get("slots", [])]
    batch_div_ids = [s["camp_id"] for s in batch_div.get("slots", [])]
    if whole_div_ids != batch_div_ids:
        differences.append(f"terrain slot order mismatch: {whole_div_ids} != {batch_div_ids}")

    whole_final = whole.get("moonset_rerank", {}).get("final_slate", [])
    batch_final = batch.get("moonset_rerank", {}).get("final_slate", [])
    whole_final_ids = [c["camp_id"] for c in whole_final]
    batch_final_ids = [c["camp_id"] for c in batch_final]
    if whole_final_ids != batch_final_ids:
        differences.append(
            f"final slate mismatch: whole={whole_final_ids} batch={batch_final_ids}"
        )
    else:
        for w, b in zip(whole_final, batch_final):
            for key in ("final_score", "clear_overlap_minutes", "coverage_ratio", "decay_weight",
                        "net_window_start_epoch", "net_window_end_epoch", "placement_mode"):
                if w.get(key) != b.get(key):
                    differences.append(f"final {w['camp_id']}.{key}: {w.get(key)} != {b.get(key)}")

    return {"match": not differences, "differences": differences}
