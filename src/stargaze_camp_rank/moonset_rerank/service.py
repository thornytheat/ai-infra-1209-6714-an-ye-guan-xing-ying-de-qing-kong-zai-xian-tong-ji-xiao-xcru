"""Public service facade for moonset clear-window time-decay reranking."""

from __future__ import annotations

import threading

from stargaze_camp_rank.astro_ctx_prep import ExpeditionContext
from stargaze_camp_rank.core import DarkSkyWalStore, canonical_config_hash
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyPolicySnapshot
from stargaze_camp_rank.moonset_rerank.clear_window_decay import (
    compute_net_clear_overlap,
    compute_time_decay_factor,
    resolve_empty_pool_status,
)
from stargaze_camp_rank.moonset_rerank.contracts import (
    MoonsetRerankResult,
    RerankedCampEntry,
    WindowBlockedCamp,
)
from stargaze_camp_rank.terrain_div_mix import TerrainDiversityResult


class MoonsetRerankService:
    """Time-decay reranker over moonless clear-sky windows with config-hash cache."""

    def __init__(self, store: DarkSkyWalStore | None = None) -> None:
        self._lock = threading.RLock()
        self._cache: dict[tuple[str, str, str], MoonsetRerankResult] = {}
        self._active_hash: str = ""
        if store is not None:
            store.invalidation_registry.register("moonset_rerank", self.invalidate_cache)

    def invalidate_cache(self, new_hash: str, new_version: int, reason: str) -> int:
        with self._lock:
            evicted = len(self._cache)
            self._cache.clear()
            self._active_hash = new_hash
            return evicted

    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache)

    def rerank(
        self,
        expedition: ExpeditionContext,
        diversity_result: TerrainDiversityResult,
        policy: DarkSkyPolicySnapshot,
        ood_rejected_count: int = 0,
    ) -> MoonsetRerankResult:
        """Apply half-open clear-window overlap and decay weighting safely."""
        slot_key = canonical_config_hash(
            {
                "camp_ids": [s.camp.camp_id for s in diversity_result.slots],
                "probs": [round(s.camp.calibrated_prob, 9) for s in diversity_result.slots],
                "ood_rejected_count": ood_rejected_count,
            }
        )
        cache_key = (policy.config_hash, expedition.raw_fingerprint, slot_key)

        with self._lock:
            if self._active_hash and self._active_hash != policy.config_hash:
                self._cache.clear()
            self._active_hash = policy.config_hash
            cached = self._cache.get(cache_key)
            if cached is not None:
                return MoonsetRerankResult(
                    config_hash=cached.config_hash,
                    policy_version=cached.policy_version,
                    pool_status=cached.pool_status,
                    final_slate=cached.final_slate,
                    window_blocked=cached.window_blocked,
                    mean_final_score=cached.mean_final_score,
                    mean_overlap_minutes=cached.mean_overlap_minutes,
                    cache_hit=True,
                )

        decay_cfg = policy.clear_window_decay
        half_life = float(decay_cfg["half_life_minutes"])
        min_overlap = float(decay_cfg["min_overlap_minutes"])
        alpha = float(decay_cfg["decay_blend_alpha"])
        obs_dur = expedition.obs_window.duration_seconds()

        scored_entries: list[RerankedCampEntry] = []
        blocked: list[WindowBlockedCamp] = []

        for slot in diversity_result.slots:
            camp = slot.camp
            net_start, net_end, overlap_sec = compute_net_clear_overlap(
                obs_window=expedition.obs_window,
                moonset_start_epoch=camp.moonset_start_epoch,
                moonset_end_epoch=camp.moonset_end_epoch,
                clear_start_epoch=camp.clear_start_epoch,
                clear_end_epoch=camp.clear_end_epoch,
            )
            overlap_minutes = overlap_sec / 60.0
            if overlap_minutes < min_overlap or overlap_sec == 0:
                blocked.append(
                    WindowBlockedCamp(
                        camp_id=camp.camp_id,
                        name=camp.name,
                        terrain=camp.terrain,
                        bortle_class=camp.bortle_class,
                        overlap_minutes=overlap_minutes,
                        min_required_minutes=min_overlap,
                        reason_code="NO_CLEAR_WINDOW",
                    )
                )
                continue

            coverage_ratio, decay_weight = compute_time_decay_factor(
                obs_start_epoch=expedition.obs_window.start_epoch,
                obs_duration_seconds=obs_dur,
                net_start_epoch=net_start,
                overlap_seconds=overlap_sec,
                half_life_minutes=half_life,
            )
            final_score = (1.0 - alpha) * camp.calibrated_prob + alpha * decay_weight
            scored_entries.append(
                RerankedCampEntry(
                    final_rank=0,
                    camp_id=camp.camp_id,
                    name=camp.name,
                    terrain=camp.terrain,
                    bortle_class=camp.bortle_class,
                    calibrated_prob=camp.calibrated_prob,
                    clear_overlap_minutes=overlap_minutes,
                    coverage_ratio=coverage_ratio,
                    decay_weight=decay_weight,
                    final_score=final_score,
                    net_window_start_epoch=net_start,
                    net_window_end_epoch=net_end,
                    placement_mode=slot.placement_mode,
                )
            )

        scored_entries.sort(
            key=lambda item: (-item.final_score, -item.clear_overlap_minutes, item.camp_id)
        )
        final_slate = tuple(
            RerankedCampEntry(
                final_rank=idx + 1,
                camp_id=entry.camp_id,
                name=entry.name,
                terrain=entry.terrain,
                bortle_class=entry.bortle_class,
                calibrated_prob=entry.calibrated_prob,
                clear_overlap_minutes=entry.clear_overlap_minutes,
                coverage_ratio=entry.coverage_ratio,
                decay_weight=entry.decay_weight,
                final_score=entry.final_score,
                net_window_start_epoch=entry.net_window_start_epoch,
                net_window_end_epoch=entry.net_window_end_epoch,
                placement_mode=entry.placement_mode,
            )
            for idx, entry in enumerate(scored_entries)
        )

        pool_status = resolve_empty_pool_status(
            initial_eligible_count=len(diversity_result.slots),
            ood_rejected_count=ood_rejected_count,
            window_blocked_count=len(blocked),
            final_count=len(final_slate),
        )
        mean_score = (
            sum(item.final_score for item in final_slate) / len(final_slate)
            if final_slate
            else 0.0
        )
        mean_overlap = (
            sum(item.clear_overlap_minutes for item in final_slate) / len(final_slate)
            if final_slate
            else 0.0
        )

        result = MoonsetRerankResult(
            config_hash=policy.config_hash,
            policy_version=policy.version,
            pool_status=pool_status,
            final_slate=final_slate,
            window_blocked=tuple(blocked),
            mean_final_score=mean_score,
            mean_overlap_minutes=mean_overlap,
            cache_hit=False,
        )
        with self._lock:
            self._cache[cache_key] = result
        return result
