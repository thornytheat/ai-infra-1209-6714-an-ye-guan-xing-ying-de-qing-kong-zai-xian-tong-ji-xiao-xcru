"""Unit tests for Hamilton quota conservation and sliding-window landform mixing."""

from __future__ import annotations

import unittest
from decimal import Decimal

from stargaze_camp_rank.core import DarkSkyDomainError
from stargaze_camp_rank.sky_fine_ranker import FineRankedCamp
from stargaze_camp_rank.terrain_div_mix import allocate_hamilton_quotas, mix_terrain_slate


class TestTerrainDivMix(unittest.TestCase):
    @staticmethod
    def _fine_camp(camp_id: str, terrain: str, bortle: int, prob: float) -> FineRankedCamp:
        return FineRankedCamp(
            camp_id=camp_id,
            name=camp_id,
            terrain=terrain,
            bortle_class=bortle,
            raw_logit=prob * 5.0,
            calibrated_prob=prob,
            decimal_prob=Decimal(str(prob)),
            free_energy=-3.2,
            channel_logits=(2.5, 2.0, 1.8, 1.4),
            moonset_start_epoch=1796562000,
            moonset_end_epoch=1796590800,
            clear_start_epoch=1796563800,
            clear_end_epoch=1796587200,
            moonset_start_iso="2026-12-06T13:00:00Z",
            moonset_end_iso="2026-12-06T21:00:00Z",
            clear_start_iso="2026-12-06T13:30:00Z",
            clear_end_iso="2026-12-06T20:00:00Z",
            sqm_mag=21.9,
            cloud_cover_idx=0.08,
            seeing_arcsec=1.1,
        )

    def test_hamilton_quota_conservation(self) -> None:
        # Equal 1/3 weights with total=10 would give 3+3+3=9 under naive floor or 3+3+3 under naive round
        weights_thirds = {"alpine": 1.0, "desert": 1.0, "plateau": 1.0}
        naive_rounded = sum(round(10 * (w / 3.0)) for w in weights_thirds.values())
        self.assertNotEqual(naive_rounded, 10)

        quotas_10 = allocate_hamilton_quotas(10, weights_thirds)
        self.assertEqual(sum(quotas_10.values()), 10)
        self.assertEqual(sorted(quotas_10.values()), [3, 3, 4])

        # Also check prime slate_size=7 across 4 unequal terrain weights
        quotas_7 = allocate_hamilton_quotas(
            7,
            {"alpine": 0.35, "desert": 0.25, "plateau": 0.25, "coastal": 0.15},
        )
        self.assertEqual(sum(quotas_7.values()), 7)

    def test_sliding_window_prevents_consecutive_same_terrain(self) -> None:
        camps = [
            self._fine_camp("ALP-1", "alpine", 1, 0.32),
            self._fine_camp("ALP-2", "alpine", 1, 0.30),
            self._fine_camp("ALP-3", "alpine", 2, 0.28),
            self._fine_camp("DES-1", "desert", 2, 0.05),
            self._fine_camp("PLT-1", "plateau", 2, 0.03),
            self._fine_camp("CST-1", "coastal", 3, 0.02),
        ]
        res = mix_terrain_slate(
            ranked_camps=camps,
            slate_size=4,
            terrain_weights={"alpine": 0.25, "desert": 0.25, "plateau": 0.25, "coastal": 0.25},
            window_size=3,
            max_same_terrain=1,
            max_same_bortle=2,
        )
        self.assertTrue(res.quota_sum_conserved)
        terrains = [s.camp.terrain for s in res.slots]
        self.assertEqual(len(terrains), 4)
        self.assertEqual(len(set(terrains)), 4)

    def test_supply_exhaustion_relaxes_quota_gracefully(self) -> None:
        camps = [
            self._fine_camp("ALP-1", "alpine", 2, 0.45),
            self._fine_camp("ALP-2", "alpine", 2, 0.35),
            self._fine_camp("ALP-3", "alpine", 3, 0.20),
        ]
        res = mix_terrain_slate(
            ranked_camps=camps,
            slate_size=3,
            terrain_weights={"alpine": 0.25, "desert": 0.25, "plateau": 0.25, "coastal": 0.25},
            window_size=3,
            max_same_terrain=1,
            max_same_bortle=2,
        )
        self.assertEqual(len(res.slots), 3)
        self.assertGreater(res.relaxed_slots, 0)
        self.assertEqual(sum(res.actual_counts.values()), 3)

    def test_empty_ranked_pool_returns_zero_slots(self) -> None:
        res = mix_terrain_slate(
            ranked_camps=[],
            slate_size=5,
            terrain_weights={"alpine": 0.5, "desert": 0.5},
        )
        self.assertEqual(res.effective_slate_size, 0)
        self.assertEqual(len(res.slots), 0)
        self.assertTrue(res.quota_sum_conserved)

    def test_preferred_terrains_boost_changes_allocation(self) -> None:
        camps = [
            self._fine_camp("ALP-1", "alpine", 2, 0.20),
            self._fine_camp("DES-1", "desert", 2, 0.20),
            self._fine_camp("DES-2", "desert", 2, 0.20),
            self._fine_camp("PLT-1", "plateau", 2, 0.20),
            self._fine_camp("CST-1", "coastal", 3, 0.20),
        ]
        res = mix_terrain_slate(
            ranked_camps=camps,
            slate_size=5,
            terrain_weights={"alpine": 0.25, "desert": 0.25, "plateau": 0.25, "coastal": 0.25},
            preferred_terrains=["desert"],
        )
        self.assertEqual(res.target_quotas["desert"], 2)
        self.assertEqual(sum(res.target_quotas.values()), 5)

    def test_rejects_negative_slots_or_zero_weight_sum(self) -> None:
        with self.assertRaises(DarkSkyDomainError):
            allocate_hamilton_quotas(-1, {"alpine": 1.0})
        with self.assertRaises(DarkSkyDomainError):
            allocate_hamilton_quotas(3, {"alpine": 0.0, "desert": 0.0})
