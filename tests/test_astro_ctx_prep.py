"""Unit tests for astronomical expedition context and half-open UTC intervals."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from stargaze_camp_rank.astro_ctx_prep import (
    check_half_open_partition,
    prepare_expedition_bundle,
)
from stargaze_camp_rank.core import DarkSkyDomainError


class TestAstroCtxPrep(unittest.TestCase):
    def _base_expedition(self) -> dict:
        return {
            "expedition_id": "EXP-UNIT-01",
            "observer_name": "观测员甲",
            "max_bortle_class": 4,
            "aperture_mm": 150,
            "preferred_terrains": ["alpine", "plateau"],
            "obs_start_utc": "2026-12-06T13:00:00Z",
            "obs_end_utc": "2026-12-06T21:00:00Z",
            "slate_size": 5,
        }

    def _valid_camp(self, camp_id: str = "CAMP-A1", bortle: int = 2) -> dict:
        return {
            "camp_id": camp_id,
            "name": f"暗夜营地-{camp_id}",
            "terrain": "alpine",
            "bortle_class": bortle,
            "sqm_mag": 21.88,
            "cloud_cover_idx": 0.09,
            "seeing_arcsec": 1.15,
            "horizon_clearance_deg": 82.0,
            "wind_gust_mps": 3.5,
            "moonset_start_utc": "2026-12-06T13:00:00Z",
            "moonset_end_utc": "2026-12-06T21:00:00Z",
            "clear_start_utc": "2026-12-06T13:30:00Z",
            "clear_end_utc": "2026-12-06T20:00:00Z",
            "elevation_m": 3200,
        }

    def test_adjacent_half_open_utc_windows(self) -> None:
        report = check_half_open_partition(
            raw_windows=[
                ("2026-12-06T14:00:00Z", "2026-12-06T16:00:00Z"),
                ("2026-12-06T16:00:00Z", "2026-12-06T18:00:00Z"),
            ],
            probe_timestamps=[
                "2026-12-06T14:00:00Z",
                "2026-12-06T16:00:00Z",
                "2026-12-06T18:00:00Z",
            ],
        )
        self.assertFalse(report["has_overlap"])
        self.assertEqual(report["total_covered_seconds"], 4 * 3600)
        assignments = list(report["probe_assignments"].values())
        self.assertEqual(assignments[0], [0])
        self.assertEqual(assignments[1], [1])
        self.assertEqual(assignments[2], [])

    def test_cross_timezone_utc_normalization(self) -> None:
        exp = self._base_expedition()
        exp["obs_start_utc"] = "2026-12-06T21:00:00+08:00"
        exp["obs_end_utc"] = "2026-12-07T05:00:00+08:00"
        bundle = prepare_expedition_bundle(exp, [self._valid_camp()])
        self.assertEqual(bundle.expedition.obs_window.start_iso, "2026-12-06T13:00:00Z")
        self.assertEqual(bundle.expedition.obs_window.end_iso, "2026-12-06T21:00:00Z")
        self.assertEqual(bundle.expedition.obs_window.duration_seconds(), 8 * 3600)

    def test_rejects_degenerate_expedition_window(self) -> None:
        exp = self._base_expedition()
        exp["obs_start_utc"] = "2026-12-06T21:00:00Z"
        exp["obs_end_utc"] = "2026-12-06T21:00:00Z"
        with self.assertRaises(DarkSkyDomainError) as ctx:
            prepare_expedition_bundle(exp, [self._valid_camp()])
        self.assertEqual(ctx.exception.code, "ERR_INVALID_HALF_OPEN_WINDOW")

    def test_rejects_naive_timestamp_without_timezone(self) -> None:
        exp = self._base_expedition()
        exp["obs_start_utc"] = "2026-12-06T13:00:00"
        with self.assertRaises(DarkSkyDomainError) as ctx:
            prepare_expedition_bundle(exp, [self._valid_camp()])
        self.assertEqual(ctx.exception.code, "ERR_MISSING_TIMEZONE")

    def test_quarantines_bad_camp_windows_bortle_and_duplicates(self) -> None:
        bad_win = self._valid_camp("CAMP-BAD-WIN")
        bad_win["moonset_start_utc"] = "2026-12-06T20:00:00Z"
        bad_win["moonset_end_utc"] = "2026-12-06T18:00:00Z"

        high_bortle = self._valid_camp("CAMP-BRIGHT", bortle=7)
        dup_camp = self._valid_camp("CAMP-A1")
        nan_camp = self._valid_camp("CAMP-NAN")
        nan_camp["sqm_mag"] = float("nan")

        bundle = prepare_expedition_bundle(
            self._base_expedition(),
            [self._valid_camp("CAMP-A1"), dup_camp, bad_win, high_bortle, nan_camp],
        )
        self.assertEqual(len(bundle.eligible_camps), 1)
        self.assertEqual(bundle.eligible_camps[0].camp_id, "CAMP-A1")
        reason_map = {q.camp_id: q.reason_code for q in bundle.quarantined_camps}
        self.assertEqual(reason_map["CAMP-BAD-WIN"], "ERR_INVALID_HALF_OPEN_WINDOW")
        self.assertEqual(reason_map["CAMP-BRIGHT"], "ERR_BORTLE_EXCEEDS_LIMIT")
        self.assertEqual(reason_map["CAMP-NAN"], "ERR_NON_FINITE_TELEMETRY")

    def test_sample_nominal_data_loads_cleanly(self) -> None:
        sample_dir = Path(__file__).resolve().parents[1] / "sample_data"
        exp = json.loads((sample_dir / "expedition_requests.json").read_text(encoding="utf-8"))["nominal_expedition"]
        camps = json.loads((sample_dir / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))
        bundle = prepare_expedition_bundle(exp, camps)
        self.assertEqual(len(bundle.eligible_camps), 8)
        self.assertEqual(len(bundle.quarantined_camps), 0)
