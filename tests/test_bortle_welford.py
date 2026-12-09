"""Unit tests for online Welford feature normalization and zero-variance protection."""

from __future__ import annotations

import math
import unittest

from stargaze_camp_rank.astro_ctx_prep import CampTelemetry, HalfOpenUtcInterval
from stargaze_camp_rank.bortle_welford import (
    build_frozen_stats_from_priors,
    fit_welford_stats,
    normalize_camp_batch,
    normalize_single_camp,
)
from stargaze_camp_rank.core import DarkSkyDomainError


class TestBortleWelford(unittest.TestCase):
    @staticmethod
    def _make_camp(
        camp_id: str,
        sqm: float,
        cloud: float = 0.1,
        seeing: float = 1.2,
        horizon: float = 80.0,
        wind: float = 3.0,
        is_padding: bool = False,
    ) -> CampTelemetry:
        iv = HalfOpenUtcInterval(
            start_epoch=1796562000,
            end_epoch=1796580000,
            start_iso="2026-12-06T13:00:00Z",
            end_iso="2026-12-06T18:00:00Z",
        )
        return CampTelemetry(
            camp_id=camp_id,
            name=camp_id,
            terrain="alpine",
            bortle_class=2,
            sqm_mag=sqm,
            cloud_cover_idx=cloud,
            seeing_arcsec=seeing,
            horizon_clearance_deg=horizon,
            wind_gust_mps=wind,
            moonset_window=iv,
            clear_window=iv,
            elevation_m=3000.0,
            is_padding=is_padding,
        )

    def test_large_offset_and_zero_variance(self) -> None:
        # Large constant offset 1e6 + 1e-3 deltas: naive E[x^2]-E[x]^2 suffers catastrophic cancellation
        offset = 1e6
        deltas = [1e-3, 2e-3, 3e-3, 4e-3]
        camps = [
            self._make_camp(f"C-{i}", sqm=offset + d, cloud=0.1, seeing=1.2, horizon=80.0, wind=3.0)
            for i, d in enumerate(deltas)
        ]
        sqms = [c.sqm_mag for c in camps]
        naive_mean = sum(sqms) / len(sqms)
        naive_var = (sum(x * x for x in sqms) / len(sqms)) - (naive_mean * naive_mean)
        expected_var = 1.25e-6
        self.assertGreater(abs(naive_var - expected_var), 1e-5)

        stats = fit_welford_stats(camps, eps=1e-8)
        stats_map = stats.as_map()
        self.assertAlmostEqual(stats_map["sqm_mag"].variance, expected_var, places=12)
        self.assertFalse(math.isnan(stats_map["sqm_mag"].std_safe))

        # Constant features must clamp cleanly without zero division
        self.assertTrue(stats_map["cloud_cover_idx"].zero_variance_clamped)
        self.assertAlmostEqual(stats_map["cloud_cover_idx"].std_safe, math.sqrt(1e-8), places=12)

        report = normalize_camp_batch(camps, frozen_stats=stats)
        self.assertIn("cloud_cover_idx", report.zero_variance_features)
        for item in report.normalized_camps:
            self.assertEqual(item.z_values["cloud_cover_idx"], 0.0)
            self.assertTrue(math.isfinite(item.z_values["sqm_mag"]))

    def test_single_constant_camp_normalization(self) -> None:
        only_camp = self._make_camp("ONLY-1", sqm=21.86)
        report = normalize_camp_batch([only_camp], eps=1e-8)
        self.assertEqual(report.valid_count, 1)
        self.assertEqual(len(report.zero_variance_features), 5)
        for val in report.normalized_camps[0].z_values.values():
            self.assertEqual(val, 0.0)

    def test_padding_slots_do_not_pollute_welford_stats(self) -> None:
        real_camps = [
            self._make_camp("R-1", sqm=21.4),
            self._make_camp("R-2", sqm=22.0),
        ]
        pad_camps = [
            self._make_camp(f"PAD-{i}", sqm=9999.0, cloud=99.0, is_padding=True)
            for i in range(6)
        ]
        stats_clean = fit_welford_stats(real_camps)
        stats_with_pad = fit_welford_stats(real_camps + pad_camps)
        self.assertAlmostEqual(
            stats_clean.as_map()["sqm_mag"].mean,
            stats_with_pad.as_map()["sqm_mag"].mean,
            places=12,
        )
        report = normalize_camp_batch(real_camps + pad_camps, frozen_stats=stats_clean)
        self.assertEqual(report.valid_count, 2)
        self.assertEqual(report.padding_count, 6)
        self.assertIn("PADDING_SLOT_ZEROED", report.normalized_camps[2].diagnostics)

    def test_frozen_priors_match_single_camp_vs_batch(self) -> None:
        priors = {
            "sqm_mag": {"mean": 21.35, "std": 0.55},
            "cloud_cover_idx": {"mean": 0.18, "std": 0.14},
            "seeing_arcsec": {"mean": 1.65, "std": 0.62},
            "horizon_clearance_deg": {"mean": 72.0, "std": 11.5},
            "wind_gust_mps": {"mean": 4.8, "std": 2.4},
        }
        frozen = build_frozen_stats_from_priors(priors, eps=1e-8)
        camp_a = self._make_camp("A", sqm=21.9)
        camp_b = self._make_camp("B", sqm=20.7)
        single = normalize_single_camp(camp_a, frozen)
        batch = normalize_camp_batch([camp_a, camp_b], frozen_stats=frozen)
        for fname in single.z_values:
            self.assertAlmostEqual(single.z_values[fname], batch.normalized_camps[0].z_values[fname], places=12)

    def test_rejects_empty_input_and_invalid_eps(self) -> None:
        with self.assertRaises(DarkSkyDomainError) as ctx_empty:
            fit_welford_stats([])
        self.assertEqual(ctx_empty.exception.code, "ERR_EMPTY_WELFORD_INPUT")

        with self.assertRaises(DarkSkyDomainError) as ctx_eps:
            build_frozen_stats_from_priors({}, eps=0.0)
        self.assertEqual(ctx_eps.exception.code, "ERR_INVALID_WELFORD_EPS")

    def test_rejects_non_finite_feature_value(self) -> None:
        bad_camp = self._make_camp("INF-CAMP", sqm=float("inf"))
        with self.assertRaises(DarkSkyDomainError) as ctx:
            fit_welford_stats([bad_camp])
        self.assertEqual(ctx.exception.code, "ERR_NON_FINITE_FEATURE")
