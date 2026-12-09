"""Unit tests for moonset & clear-sky window time-decay reranking."""

from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from stargaze_camp_rank.astro_ctx_prep import ExpeditionContext, HalfOpenUtcInterval
from stargaze_camp_rank.core import DarkSkyDomainError, DarkSkyWalStore
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyCfgHubService, PolicyPublishRequest
from stargaze_camp_rank.moonset_rerank import (
    MoonsetRerankService,
    compute_net_clear_overlap,
    compute_time_decay_factor,
)
from stargaze_camp_rank.sky_fine_ranker import FineRankedCamp
from stargaze_camp_rank.terrain_div_mix import DiversifiedCampSlot, TerrainDiversityResult


class TestMoonsetRerank(unittest.TestCase):
    @staticmethod
    def _expedition(start_epoch: int = 100000, end_epoch: int = 114400) -> ExpeditionContext:
        # Default 4-hour observation window (240 minutes)
        win = HalfOpenUtcInterval(start_epoch, end_epoch, "2026-12-06T14:00:00Z", "2026-12-06T18:00:00Z")
        return ExpeditionContext(
            expedition_id="EXP-MOON-01",
            observer_name="test",
            max_bortle_class=4,
            aperture_mm=130.0,
            preferred_terrains=("alpine", "desert"),
            obs_window=win,
            slate_size=4,
            raw_fingerprint="fp-moon",
        )

    @staticmethod
    def _slot(
        rank: int,
        camp_id: str,
        prob: float,
        moon_start: int,
        moon_end: int,
        clear_start: int,
        clear_end: int,
    ) -> DiversifiedCampSlot:
        fc = FineRankedCamp(
            camp_id=camp_id,
            name=camp_id,
            terrain="alpine",
            bortle_class=2,
            raw_logit=prob * 4.0,
            calibrated_prob=prob,
            decimal_prob=Decimal(str(prob)),
            free_energy=-3.0,
            channel_logits=(2.0, 1.8, 1.5, 1.2),
            moonset_start_epoch=moon_start,
            moonset_end_epoch=moon_end,
            clear_start_epoch=clear_start,
            clear_end_epoch=clear_end,
            moonset_start_iso="2026-12-06T14:00:00Z",
            moonset_end_iso="2026-12-06T18:00:00Z",
            clear_start_iso="2026-12-06T14:00:00Z",
            clear_end_iso="2026-12-06T18:00:00Z",
            sqm_mag=21.9,
            cloud_cover_idx=0.08,
            seeing_arcsec=1.1,
        )
        return DiversifiedCampSlot(
            diversity_rank=rank,
            camp=fc,
            placement_mode="STRICT_QUOTA_WINDOW",
            window_terrain_count=0,
            window_bortle_count=0,
        )

    def test_half_open_three_way_intersection_and_touching_boundary(self) -> None:
        obs = HalfOpenUtcInterval(100000, 114400, "start", "end")
        # Moonset [100000, 107200) and clear [107200, 114400) touch at 107200 -> 0s overlap
        _, _, sec_touch = compute_net_clear_overlap(obs, 100000, 107200, 107200, 114400)
        self.assertEqual(sec_touch, 0)

        # Partial overlap [103600, 110800) -> 7200 seconds (120 min)
        ns, ne, sec_overlap = compute_net_clear_overlap(obs, 101800, 110800, 103600, 114400)
        self.assertEqual((ns, ne, sec_overlap), (103600, 110800, 7200))

    def test_decay_rerank_promotes_earlier_full_clear_camp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "moon.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            reranker = MoonsetRerankService(store)
            exp = self._expedition(100000, 114400)

            # Camp A has slightly higher fine prob (0.52) but late, short 45-min window
            slot_a = self._slot(1, "CAMP-LATE", 0.52, 111700, 114400, 111700, 114400)
            # Camp B has slightly lower fine prob (0.48) but full 240-min clear window from start
            slot_b = self._slot(2, "CAMP-FULL", 0.48, 100000, 114400, 100000, 114400)
            div = TerrainDiversityResult(
                target_slate_size=2,
                effective_slate_size=2,
                target_quotas={"alpine": 2},
                actual_counts={"alpine": 2},
                quota_sum_conserved=True,
                relaxed_slots=0,
                slots=(slot_a, slot_b),
            )
            res = reranker.rerank(exp, div, policy)
            self.assertEqual(res.pool_status, "OK")
            self.assertEqual([c.camp_id for c in res.final_slate], ["CAMP-FULL", "CAMP-LATE"])
            self.assertGreater(res.final_slate[0].decay_weight, res.final_slate[1].decay_weight)

    def test_blocks_insufficient_overlap_and_reports_no_clear_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "blocked.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            reranker = MoonsetRerankService(store)
            exp = self._expedition(100000, 114400)
            # Only 10 minutes overlap < 30 min policy threshold
            slot = self._slot(1, "CAMP-SHORT", 0.90, 100000, 100600, 100000, 114400)
            div = TerrainDiversityResult(2, 1, {"alpine": 1}, {"alpine": 1}, True, 0, (slot,))
            res = reranker.rerank(exp, div, policy)
            self.assertEqual(res.pool_status, "NO_CLEAR_WINDOW")
            self.assertEqual(len(res.final_slate), 0)
            self.assertEqual(len(res.window_blocked), 1)
            self.assertEqual(res.mean_final_score, 0.0)

    def test_empty_pool_and_all_ood_safe_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "empty.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            reranker = MoonsetRerankService(store)
            exp = self._expedition()
            empty_div = TerrainDiversityResult(4, 0, {}, {}, True, 0, ())

            res_empty = reranker.rerank(exp, empty_div, policy, ood_rejected_count=0)
            self.assertEqual(res_empty.pool_status, "EMPTY_POOL")
            self.assertEqual(res_empty.mean_overlap_minutes, 0.0)

            res_ood = reranker.rerank(exp, empty_div, policy, ood_rejected_count=3)
            self.assertEqual(res_ood.pool_status, "ALL_OOD_REJECTED")

    def test_cache_invalidation_on_policy_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "mcache.sqlite3")
            hub = DarkSkyCfgHubService(store)
            reranker = MoonsetRerankService(store)
            exp = self._expedition(100000, 114400)
            slot = self._slot(1, "CAMP-1", 0.8, 100000, 114400, 100000, 114400)
            div = TerrainDiversityResult(1, 1, {"alpine": 1}, {"alpine": 1}, True, 0, (slot,))

            p1 = hub.get_active_policy()
            r1 = reranker.rerank(exp, div, p1)
            r2 = reranker.rerank(exp, div, p1)
            self.assertFalse(r1.cache_hit)
            self.assertTrue(r2.cache_hit)

            new_payload = p1.to_payload_dict()
            new_payload["clear_window_decay"]["half_life_minutes"] = 45.0
            hub.publish(PolicyPublishRequest(expected_version=1, policy_payload=new_payload, note="half-life 45"))
            self.assertEqual(reranker.cache_size(), 0)

    def test_invalid_half_life_raises_domain_error(self) -> None:
        with self.assertRaises(DarkSkyDomainError) as ctx:
            compute_time_decay_factor(100, 3600, 100, 1800, half_life_minutes=0.0)
        self.assertEqual(ctx.exception.code, "ERR_INVALID_DECAY_HALF_LIFE")
