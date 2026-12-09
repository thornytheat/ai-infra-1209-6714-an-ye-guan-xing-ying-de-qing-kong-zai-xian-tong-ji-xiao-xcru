"""Map stage: per-camp dark-night scoring that is invariant to slicing.

Each camp is normalized against the *frozen* policy statistics (never re-fit per
slice), scored through the same channel-logit / Helmholtz / raw-logit primitives as
``SkyFineRankerService.score_candidates``.  No global Softmax happens here: the
cross-camp probability normalization is performed once in the merge stage over the
complete union, which is the key to split-batch / whole-batch equality.
"""

from __future__ import annotations

from typing import Sequence

from stargaze_camp_rank.astro_ctx_prep import CampTelemetry, ExpeditionContext
from stargaze_camp_rank.batch_recommend.contracts import CampScoreArtifact
from stargaze_camp_rank.bortle_welford import FrozenScalerStats, normalize_camp_batch
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyPolicySnapshot
from stargaze_camp_rank.sky_fine_ranker.free_energy_scorer import (
    compute_camp_channel_logits,
    compute_camp_raw_logit,
    helmholtz_free_energy,
)
from stargaze_camp_rank.sky_fine_ranker.contracts import OodRejectedCamp


def score_camp_slice(
    camps: Sequence[CampTelemetry],
    expedition: ExpeditionContext,
    policy: DarkSkyPolicySnapshot,
    frozen_stats: FrozenScalerStats,
    start_seq: int = 0,
) -> tuple[list[CampScoreArtifact], list[tuple[int, OodRejectedCamp]]]:
    """Score one contiguous slice; ``start_seq`` is the camp's global eligible index."""
    batch_report = normalize_camp_batch(
        camps,
        frozen_stats=frozen_stats,
        eps=policy.welford_eps,
    )

    artifacts: list[CampScoreArtifact] = []
    ood_records: list[tuple[int, OodRejectedCamp]] = []

    for offset, (camp, norm) in enumerate(zip(camps, batch_report.normalized_camps)):
        seq = start_seq + offset
        if camp.is_padding:
            # Padding slots never enter statistics, logits, or the consensus pool.
            continue

        channels = compute_camp_channel_logits(norm, expedition)
        energy = helmholtz_free_energy(channels, temperature=policy.temperature)
        physical_violation = (
            camp.sqm_mag < 16.5
            or camp.sqm_mag > 22.5
            or camp.cloud_cover_idx > 0.85
            or camp.seeing_arcsec > 5.5
        )
        base_fields = dict(
            seq=seq,
            camp_id=camp.camp_id,
            name=camp.name,
            terrain=camp.terrain,
            bortle_class=camp.bortle_class,
            free_energy=energy,
            channel_logits=channels,
            sqm_mag=camp.sqm_mag,
            cloud_cover_idx=camp.cloud_cover_idx,
            seeing_arcsec=camp.seeing_arcsec,
            moonset_start_epoch=camp.moonset_window.start_epoch,
            moonset_end_epoch=camp.moonset_window.end_epoch,
            clear_start_epoch=camp.clear_window.start_epoch,
            clear_end_epoch=camp.clear_window.end_epoch,
            moonset_start_iso=camp.moonset_window.start_iso,
            moonset_end_iso=camp.moonset_window.end_iso,
            clear_start_iso=camp.clear_window.start_iso,
            clear_end_iso=camp.clear_window.end_iso,
        )

        if energy > policy.ood_energy_threshold or physical_violation:
            reason = "OOD_REJECTED"
            detail = (
                f"Free energy {energy:.4f} > threshold {policy.ood_energy_threshold:.4f} "
                f"or sensor bounds violated (sqm={camp.sqm_mag}, cloud={camp.cloud_cover_idx})"
            )
            ood_records.append(
                (
                    seq,
                    OodRejectedCamp(
                        camp_id=camp.camp_id,
                        name=camp.name,
                        terrain=camp.terrain,
                        bortle_class=camp.bortle_class,
                        free_energy=energy,
                        threshold=policy.ood_energy_threshold,
                        reason_code=reason,
                        detail=detail,
                    ),
                )
            )
            artifacts.append(
                CampScoreArtifact(
                    **base_fields,
                    accepted=False,
                    raw_logit=None,
                    ood_reason=reason,
                    ood_detail=detail,
                )
            )
            continue

        logit = compute_camp_raw_logit(camp, norm, expedition, policy)
        artifacts.append(
            CampScoreArtifact(
                **base_fields,
                accepted=True,
                raw_logit=float(logit),
                ood_reason=None,
                ood_detail=None,
            )
        )

    return artifacts, ood_records
