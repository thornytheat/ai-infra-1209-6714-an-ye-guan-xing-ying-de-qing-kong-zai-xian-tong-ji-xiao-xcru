"""Shifted LogSumExp/Softmax, Decimal unity checks, and Helmholtz free-energy OOD scoring."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from stargaze_camp_rank.astro_ctx_prep import CampTelemetry, ExpeditionContext
from stargaze_camp_rank.bortle_welford import NormalizedCampFeatures
from stargaze_camp_rank.core import DarkSkyDomainError
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyPolicySnapshot

_PROB_QUANT = Decimal("0.000000000001")


def shifted_logsumexp_softmax(
    logits: Sequence[float],
    temperature: float = 1.0,
) -> tuple[float, list[float], list[Decimal]]:
    """Compute overflow-safe shifted LogSumExp, float probs, and exact-sum Decimal probs."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise DarkSkyDomainError(
            code="ERR_INVALID_TEMPERATURE",
            message=f"Temperature must be positive and finite, got {temperature}",
            http_status=400,
        )
    if not logits:
        return float("-inf"), [], []

    scaled = [float(val) / temperature for val in logits]
    for item in scaled:
        if not math.isfinite(item):
            raise DarkSkyDomainError(
                code="ERR_NON_FINITE_LOGIT",
                message=f"Non-finite logit encountered: {item}",
                http_status=400,
            )

    max_scaled = max(scaled)
    exp_shifted = [math.exp(val - max_scaled) for val in scaled]
    sum_exp = sum(exp_shifted)
    lse_scaled = max_scaled + math.log(sum_exp)
    probs = [math.exp(val - lse_scaled) for val in scaled]

    decimal_probs = [Decimal(str(p)).quantize(_PROB_QUANT) for p in probs]
    residual = Decimal("1.000000000000") - sum(decimal_probs, Decimal("0"))
    if decimal_probs:
        argmax_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        decimal_probs[argmax_idx] = decimal_probs[argmax_idx] + residual

    return lse_scaled * temperature, probs, decimal_probs


def decimal_logsumexp_reference(
    logits: Sequence[float],
    temperature: float = 1.0,
) -> tuple[Decimal, list[Decimal]]:
    """High-precision Decimal(prec=60) reference oracle for LogSumExp and Softmax."""
    if not logits:
        return Decimal("-Infinity"), []
    with localcontext() as ctx:
        ctx.prec = 60
        temp_d = Decimal(str(temperature))
        scaled = [Decimal(str(val)) / temp_d for val in logits]
        max_s = max(scaled)
        exps = [(val - max_s).exp() for val in scaled]
        sum_exp = sum(exps)
        lse = (max_s + sum_exp.ln()) * temp_d
        probs = [item / sum_exp for item in exps]
    return lse, probs


def helmholtz_free_energy(channel_logits: Sequence[float], temperature: float = 1.0) -> float:
    """Compute Helmholtz free energy F(x) = -T * logsumexp(u / T)."""
    if not channel_logits:
        return float("inf")
    lse, _, _ = shifted_logsumexp_softmax(channel_logits, temperature=temperature)
    return -lse


def compute_expected_calibration_error(
    logits_per_sample: Sequence[Sequence[float]],
    labels: Sequence[int],
    temperature: float = 1.0,
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over multi-class logits."""
    if len(logits_per_sample) != len(labels) or not labels:
        raise DarkSkyDomainError(
            code="ERR_INVALID_ECE_INPUT",
            message="logits_per_sample and labels must have equal non-zero length",
            http_status=400,
        )
    bins_conf: list[list[float]] = [[] for _ in range(num_bins)]
    bins_acc: list[list[float]] = [[] for _ in range(num_bins)]

    for logits, label in zip(logits_per_sample, labels):
        _, probs, _ = shifted_logsumexp_softmax(logits, temperature=temperature)
        pred_cls = max(range(len(probs)), key=lambda idx: probs[idx])
        conf = probs[pred_cls]
        acc = 1.0 if pred_cls == label else 0.0
        bin_idx = min(num_bins - 1, max(0, int(conf * num_bins)))
        bins_conf[bin_idx].append(conf)
        bins_acc[bin_idx].append(acc)

    total = float(len(labels))
    ece = 0.0
    for b_conf, b_acc in zip(bins_conf, bins_acc):
        if not b_conf:
            continue
        avg_conf = sum(b_conf) / len(b_conf)
        avg_acc = sum(b_acc) / len(b_acc)
        ece += (len(b_conf) / total) * abs(avg_acc - avg_conf)
    return ece


def compute_camp_channel_logits(
    norm: NormalizedCampFeatures,
    expedition: ExpeditionContext,
) -> tuple[float, float, float, float]:
    """Project standardized sky features onto 4 dark-sky quality prototype channels."""
    z = norm.z_values
    z_sqm = z["sqm_mag"]
    z_cloud = z["cloud_cover_idx"]
    z_seeing = z["seeing_arcsec"]
    z_horizon = z["horizon_clearance_deg"]
    z_wind = z["wind_gust_mps"]

    aperture_factor = math.log10(max(50.0, expedition.aperture_mm) / 50.0) * 0.25
    ch_deep_sky = 2.4 + 0.90 * z_sqm - 0.80 * z_cloud - 0.60 * z_seeing + 0.30 * z_horizon + aperture_factor
    ch_plateau = 2.0 + 0.65 * z_sqm - 0.85 * z_cloud - 0.50 * z_seeing - 0.30 * z_wind
    ch_desert = 1.9 + 0.55 * z_sqm - 0.70 * z_cloud + 0.45 * z_horizon - 0.40 * z_wind
    ch_coastal = 1.4 + 0.35 * z_sqm - 0.50 * z_cloud - 0.40 * z_seeing + 0.20 * z_horizon
    return (ch_deep_sky, ch_plateau, ch_desert, ch_coastal)


def compute_camp_raw_logit(
    camp: CampTelemetry,
    norm: NormalizedCampFeatures,
    expedition: ExpeditionContext,
    policy: DarkSkyPolicySnapshot,
) -> float:
    """Compute single-camp linear-nonlinear fine-ranking logit deterministically."""
    z = norm.z_values
    fw = policy.feature_weights
    linear_score = (
        fw["sqm_mag"] * z["sqm_mag"]
        + fw["cloud_cover_idx"] * z["cloud_cover_idx"]
        + fw["seeing_arcsec"] * z["seeing_arcsec"]
        + fw["horizon_clearance_deg"] * z["horizon_clearance_deg"]
        + fw["wind_gust_mps"] * z["wind_gust_mps"]
    )
    terrain_bonus = 0.35 if camp.terrain in expedition.preferred_terrains else 0.0
    bortle_margin = (expedition.max_bortle_class - camp.bortle_class) * 0.22
    aperture_dark_bonus = 0.0
    if expedition.aperture_mm >= 150.0 and camp.bortle_class <= 2:
        aperture_dark_bonus = 0.28
    return linear_score + terrain_bonus + bortle_margin + aperture_dark_bonus
