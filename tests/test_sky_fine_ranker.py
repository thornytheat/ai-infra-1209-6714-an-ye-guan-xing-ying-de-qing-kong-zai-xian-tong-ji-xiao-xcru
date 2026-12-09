"""Unit tests for shifted LogSumExp fine-ranking, OOD rejection, and batch invariance."""

from __future__ import annotations

import math
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from stargaze_camp_rank.astro_ctx_prep import CampTelemetry, ExpeditionContext, HalfOpenUtcInterval
from stargaze_camp_rank.core import DarkSkyWalStore
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyCfgHubService, PolicyPublishRequest
from stargaze_camp_rank.sky_fine_ranker import (
    SkyFineRankerService,
    compute_expected_calibration_error,
    decimal_logsumexp_reference,
    helmholtz_free_energy,
    shifted_logsumexp_softmax,
)


class TestSkyFineRanker(unittest.TestCase):
    @staticmethod
    def _expedition() -> ExpeditionContext:
        win = HalfOpenUtcInterval(1796562000, 1796590800, "2026-12-06T13:00:00Z", "2026-12-06T21:00:00Z")
        return ExpeditionContext(
            expedition_id="EXP-RANK-TEST",
            observer_name="test",
            max_bortle_class=4,
            aperture_mm=150.0,
            preferred_terrains=("alpine", "plateau"),
            obs_window=win,
            slate_size=5,
            raw_fingerprint="fp-test-rank",
        )

    @staticmethod
    def _camp(
        camp_id: str,
        terrain: str = "alpine",
        bortle: int = 2,
        sqm: float = 21.92,
        cloud: float = 0.08,
        seeing: float = 1.05,
        horizon: float = 84.0,
        wind: float = 3.4,
        is_padding: bool = False,
    ) -> CampTelemetry:
        win = HalfOpenUtcInterval(1796562000, 1796590800, "2026-12-06T13:00:00Z", "2026-12-06T21:00:00Z")
        return CampTelemetry(
            camp_id=camp_id,
            name=camp_id,
            terrain=terrain,
            bortle_class=bortle,
            sqm_mag=sqm,
            cloud_cover_idx=cloud,
            seeing_arcsec=seeing,
            horizon_clearance_deg=horizon,
            wind_gust_mps=wind,
            moonset_window=win,
            clear_window=win,
            elevation_m=3000.0,
            is_padding=is_padding,
        )

    def test_shifted_logsumexp_extreme_logits(self) -> None:
        logits = [-1000.0, 998.5, 1000.0, 999.25]
        # Verify naive math.exp(1000.0) overflows float64
        with self.assertRaises(OverflowError):
            _ = math.exp(logits[2])

        lse, probs, dec_probs = shifted_logsumexp_softmax(logits, temperature=1.0)
        ref_lse, ref_probs = decimal_logsumexp_reference(logits, temperature=1.0)

        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - float(ref_lse)), 1e-9)
        for p, rp in zip(probs, ref_probs):
            self.assertLess(abs(p - float(rp)), 1e-9)
        self.assertEqual(sum(dec_probs, Decimal("0")), Decimal("1.000000000000"))

    def test_helmholtz_ood_rejection_and_calibration(self) -> None:
        # Demonstrate temperature scaling lowers ECE for overconfident logits (3/4 accuracy)
        logits_batch = [
            [2.2, 0.3, 0.2],
            [2.1, 0.4, 0.2],
            [2.3, 0.2, 0.1],
            [0.3, 2.2, 0.2],
        ]
        labels = [0, 1, 0, 1]
        ece_overconfident = compute_expected_calibration_error(logits_batch, labels, temperature=0.2)
        ece_calibrated = compute_expected_calibration_error(logits_batch, labels, temperature=1.5)
        self.assertLess(ece_calibrated, ece_overconfident)

        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "rank.sqlite3")
            hub = DarkSkyCfgHubService(store)
            policy = hub.get_active_policy()
            ranker = SkyFineRankerService(store)

            valid_camp = self._camp("CAMP-GOOD", sqm=22.02, cloud=0.05, seeing=0.95)
            ood_camp = self._camp(
                "CAMP-OOD-NOISE",
                terrain="plateau",
                bortle=3,
                sqm=15.0,
                cloud=0.92,
                seeing=6.4,
                horizon=15.0,
                wind=20.0,
            )
            res = ranker.score_candidates(self._expedition(), [valid_camp, ood_camp], policy)
            self.assertEqual(len(res.ranked_camps), 1)
            self.assertEqual(res.ranked_camps[0].camp_id, "CAMP-GOOD")
            self.assertEqual(len(res.ood_rejected), 1)
            self.assertEqual(res.ood_rejected[0].camp_id, "CAMP-OOD-NOISE")
            self.assertEqual(res.ood_rejected[0].reason_code, "OOD_REJECTED")
            self.assertGreater(res.ood_rejected[0].free_energy, policy.ood_energy_threshold)

    def test_batch_invariance_with_padding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "inv.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            ranker = SkyFineRankerService(store)
            exp = self._expedition()

            camp_a = self._camp("CAMP-A", sqm=21.95, cloud=0.06, seeing=1.0)
            res_single = ranker.score_candidates(exp, [camp_a], policy)

            padded = [camp_a] + [
                self._camp(f"PAD-{i}", sqm=14.0, cloud=0.99, seeing=7.0, is_padding=True)
                for i in range(7)
            ]
            res_batch = ranker.score_candidates(exp, padded, policy)

            self.assertEqual(res_batch.padding_ignored, 7)
            self.assertEqual(len(res_batch.ranked_camps), 1)
            self.assertLess(
                abs(res_single.ranked_camps[0].raw_logit - res_batch.ranked_camps[0].raw_logit),
                1e-9,
            )
            self.assertLess(
                abs(res_single.ranked_camps[0].free_energy - res_batch.ranked_camps[0].free_energy),
                1e-9,
            )
            self.assertLess(
                abs(res_single.ranked_camps[0].calibrated_prob - res_batch.ranked_camps[0].calibrated_prob),
                1e-9,
            )

    def test_decimal_unity_across_multi_camp_slate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "dec.sqlite3")
            policy = DarkSkyCfgHubService(store).get_active_policy()
            ranker = SkyFineRankerService(store)
            camps = [
                self._camp("C1", sqm=22.05, cloud=0.04, seeing=0.8),
                self._camp("C2", sqm=21.80, cloud=0.12, seeing=1.2),
                self._camp("C3", sqm=21.35, cloud=0.18, seeing=1.6),
                self._camp("C4", sqm=20.95, cloud=0.21, seeing=1.9),
            ]
            res = ranker.score_candidates(self._expedition(), camps, policy)
            self.assertEqual(res.decimal_prob_sum, Decimal("1.000000000000"))

    def test_cache_invalidated_on_policy_publish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DarkSkyWalStore(Path(tmp) / "cache.sqlite3")
            hub = DarkSkyCfgHubService(store)
            ranker = SkyFineRankerService(store)
            exp = self._expedition()
            camps = [self._camp("C1"), self._camp("C2", sqm=21.5)]

            p1 = hub.get_active_policy()
            first = ranker.score_candidates(exp, camps, p1)
            second = ranker.score_candidates(exp, camps, p1)
            self.assertFalse(first.cache_hit)
            self.assertTrue(second.cache_hit)
            self.assertEqual(ranker.cache_size(), 1)

            new_payload = p1.to_payload_dict()
            new_payload["temperature"] = 2.0
            hub.publish(PolicyPublishRequest(expected_version=1, policy_payload=new_payload, note="v2"))
            self.assertEqual(ranker.cache_size(), 0)

            p2 = hub.get_active_policy()
            third = ranker.score_candidates(exp, camps, p2)
            self.assertFalse(third.cache_hit)
            self.assertNotEqual(first.config_hash, third.config_hash)

    def test_free_energy_empty_channels_safe(self) -> None:
        self.assertEqual(helmholtz_free_energy([], temperature=1.0), float("inf"))
