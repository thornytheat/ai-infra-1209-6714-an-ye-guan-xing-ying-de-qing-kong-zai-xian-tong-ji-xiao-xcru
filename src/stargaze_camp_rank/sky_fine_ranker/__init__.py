"""Fine-ranking, shifted LogSumExp calibration, and Helmholtz OOD rejection facade."""

from __future__ import annotations

from stargaze_camp_rank.sky_fine_ranker.contracts import (
    FineRankedCamp,
    FineRankingResult,
    OodRejectedCamp,
)
from stargaze_camp_rank.sky_fine_ranker.free_energy_scorer import (
    compute_expected_calibration_error,
    decimal_logsumexp_reference,
    helmholtz_free_energy,
    shifted_logsumexp_softmax,
)
from stargaze_camp_rank.sky_fine_ranker.service import SkyFineRankerService

__all__ = [
    "FineRankedCamp",
    "FineRankingResult",
    "OodRejectedCamp",
    "SkyFineRankerService",
    "compute_expected_calibration_error",
    "decimal_logsumexp_reference",
    "helmholtz_free_energy",
    "shifted_logsumexp_softmax",
]
