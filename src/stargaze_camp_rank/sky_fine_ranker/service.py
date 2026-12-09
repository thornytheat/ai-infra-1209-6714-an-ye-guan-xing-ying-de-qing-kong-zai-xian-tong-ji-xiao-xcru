"""Public service facade for fine-ranking with config-hash cache invalidation."""

from __future__ import annotations

import threading
from decimal import Decimal
from typing import Sequence

from stargaze_camp_rank.astro_ctx_prep import CampTelemetry, ExpeditionContext
from stargaze_camp_rank.bortle_welford import (
    FrozenScalerStats,
    build_frozen_stats_from_priors,
    normalize_camp_batch,
)
from stargaze_camp_rank.core import DarkSkyWalStore, canonical_config_hash
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyPolicySnapshot
from stargaze_camp_rank.sky_fine_ranker.contracts import (
    FineRankedCamp,
    FineRankingResult,
    OodRejectedCamp,
)
from stargaze_camp_rank.sky_fine_ranker.free_energy_scorer import (
    compute_camp_channel_logits,
    compute_camp_raw_logit,
    helmholtz_free_energy,
    shifted_logsumexp_softmax,
)


class SkyFineRankerService:
    """Batch-invariant dark-sky fine-ranker with config_hash-bound cache."""

    def __init__(self, store: DarkSkyWalStore | None = None) -> None:
        self._lock = threading.RLock()
        self._cache: dict[tuple[str, str, str], FineRankingResult] = {}
        self._active_hash: str = ""
        if store is not None:
            store.invalidation_registry.register("sky_fine_ranker", self.invalidate_cache)

    def invalidate_cache(self, new_hash: str, new_version: int, reason: str) -> int:
        with self._lock:
            evicted = len(self._cache)
            self._cache.clear()
            self._active_hash = new_hash
            return evicted

    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache)

    def score_candidates(
        self,
        expedition: ExpeditionContext,
        camps: Sequence[CampTelemetry],
        policy: DarkSkyPolicySnapshot,
        frozen_stats: FrozenScalerStats | None = None,
    ) -> FineRankingResult:
        """Score valid camps with frozen Welford normalization, OOD gate, and shifted Softmax."""
        valid_camps = [c for c in camps if not c.is_padding]
        padding_ignored = len(camps) - len(valid_camps)
        # The key must cover the full window state too: a late forecast correction
        # that only changes clear/moonset intervals must not reuse a cached slate
        # carrying the withdrawn slots (forecast withdrawal propagation).
        batch_key = canonical_config_hash(
            {
                "camp_ids": [c.camp_id for c in valid_camps],
                "vals": [c.feature_vector() for c in valid_camps],
                "windows": [
                    [
                        c.moonset_window.start_epoch,
                        c.moonset_window.end_epoch,
                        c.clear_window.start_epoch,
                        c.clear_window.end_epoch,
                    ]
                    for c in valid_camps
                ],
                "key_schema": "fine_batch_v2_windows",
            }
        )
        cache_key = (policy.config_hash, expedition.raw_fingerprint, batch_key)

        with self._lock:
            if self._active_hash and self._active_hash != policy.config_hash:
                self._cache.clear()
            self._active_hash = policy.config_hash
            cached = self._cache.get(cache_key)
            if cached is not None:
                return FineRankingResult(
                    config_hash=cached.config_hash,
                    policy_version=cached.policy_version,
                    ranked_camps=cached.ranked_camps,
                    ood_rejected=cached.ood_rejected,
                    decimal_prob_sum=cached.decimal_prob_sum,
                    cache_hit=True,
                    padding_ignored=padding_ignored,
                )

        active_stats = frozen_stats or build_frozen_stats_from_priors(
            policy.calibration_priors,
            eps=policy.welford_eps,
        )
        batch_report = normalize_camp_batch(camps, frozen_stats=active_stats, eps=policy.welford_eps)

        accepted_entries: list[tuple[CampTelemetry, float, float, tuple[float, float, float, float]]] = []
        ood_rejected: list[OodRejectedCamp] = []

        for camp, norm in zip(camps, batch_report.normalized_camps):
            if camp.is_padding:
                continue
            channels = compute_camp_channel_logits(norm, expedition)
            energy = helmholtz_free_energy(channels, temperature=policy.temperature)
            physical_violation = (
                camp.sqm_mag < 16.5
                or camp.sqm_mag > 22.5
                or camp.cloud_cover_idx > 0.85
                or camp.seeing_arcsec > 5.5
            )
            if energy > policy.ood_energy_threshold or physical_violation:
                ood_rejected.append(
                    OodRejectedCamp(
                        camp_id=camp.camp_id,
                        name=camp.name,
                        terrain=camp.terrain,
                        bortle_class=camp.bortle_class,
                        free_energy=energy,
                        threshold=policy.ood_energy_threshold,
                        reason_code="OOD_REJECTED",
                        detail=(
                            f"Free energy {energy:.4f} > threshold {policy.ood_energy_threshold:.4f} "
                            f"or sensor bounds violated (sqm={camp.sqm_mag}, cloud={camp.cloud_cover_idx})"
                        ),
                    )
                )
                continue
            logit = compute_camp_raw_logit(camp, norm, expedition, policy)
            accepted_entries.append((camp, logit, energy, channels))

        if not accepted_entries:
            result = FineRankingResult(
                config_hash=policy.config_hash,
                policy_version=policy.version,
                ranked_camps=(),
                ood_rejected=tuple(ood_rejected),
                decimal_prob_sum=Decimal("0"),
                cache_hit=False,
                padding_ignored=padding_ignored,
            )
            with self._lock:
                self._cache[cache_key] = result
            return result

        logits = [item[1] for item in accepted_entries]
        _, probs, decimal_probs = shifted_logsumexp_softmax(logits, temperature=policy.temperature)

        ranked_list: list[FineRankedCamp] = []
        for (camp, logit, energy, channels), prob, d_prob in zip(
            accepted_entries,
            probs,
            decimal_probs,
        ):
            ranked_list.append(
                FineRankedCamp(
                    camp_id=camp.camp_id,
                    name=camp.name,
                    terrain=camp.terrain,
                    bortle_class=camp.bortle_class,
                    raw_logit=logit,
                    calibrated_prob=prob,
                    decimal_prob=d_prob,
                    free_energy=energy,
                    channel_logits=channels,
                    moonset_start_epoch=camp.moonset_window.start_epoch,
                    moonset_end_epoch=camp.moonset_window.end_epoch,
                    clear_start_epoch=camp.clear_window.start_epoch,
                    clear_end_epoch=camp.clear_window.end_epoch,
                    moonset_start_iso=camp.moonset_window.start_iso,
                    moonset_end_iso=camp.moonset_window.end_iso,
                    clear_start_iso=camp.clear_window.start_iso,
                    clear_end_iso=camp.clear_window.end_iso,
                    sqm_mag=camp.sqm_mag,
                    cloud_cover_idx=camp.cloud_cover_idx,
                    seeing_arcsec=camp.seeing_arcsec,
                )
            )

        ranked_list.sort(key=lambda item: (-item.calibrated_prob, item.bortle_class, item.camp_id))
        prob_sum = sum((item.decimal_prob for item in ranked_list), Decimal("0"))
        result = FineRankingResult(
            config_hash=policy.config_hash,
            policy_version=policy.version,
            ranked_camps=tuple(ranked_list),
            ood_rejected=tuple(ood_rejected),
            decimal_prob_sum=prob_sum,
            cache_hit=False,
            padding_ignored=padding_ignored,
        )
        with self._lock:
            self._cache[cache_key] = result
        return result
