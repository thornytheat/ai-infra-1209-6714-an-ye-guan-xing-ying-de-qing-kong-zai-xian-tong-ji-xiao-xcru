"""Deterministic candidate slicing and slice-order permutations.

Slicing is purely positional over the canonical eligible-camp tuple produced by
``prepare_expedition_bundle`` (which preserves input order after quarantine).  The
merge step always restores global sequence order, so the order in which slices are
cut or processed cannot affect scores, quotas, or the final slate.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Sequence

from stargaze_camp_rank.batch_recommend.contracts import (
    ORDER_INPUT,
    ORDER_REVERSE,
    ORDER_SHUFFLED,
    SUPPORTED_ORDERS,
    BatchSlicePlan,
)
from stargaze_camp_rank.core import DarkSkyDomainError, canonical_config_hash


def normalize_batch_size(batch_size: int, total: int) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise DarkSkyDomainError(
            code="ERR_INVALID_BATCH_SIZE",
            message=f"batch_size must be an integer, got {batch_size!r}",
            http_status=400,
        )
    if batch_size < 1:
        raise DarkSkyDomainError(
            code="ERR_INVALID_BATCH_SIZE",
            message="batch_size must be >= 1",
            http_status=400,
        )
    return min(batch_size, max(1, total)) if total > 0 else batch_size


def slice_ranges(total: int, batch_size: int) -> list[tuple[int, int]]:
    """Return contiguous ``[start, end)`` ranges covering ``range(total)`` exactly."""
    if total <= 0:
        return []
    size = normalize_batch_size(batch_size, total)
    return [(start, min(start + size, total)) for start in range(0, total, size)]


def slice_digest(camp_ids: Sequence[str], feature_rows: Sequence[Sequence[float]], windows: Sequence[Sequence[int]]) -> str:
    """Content digest for a slice, used by content-addressed checkpoint reuse."""
    return canonical_config_hash(
        {
            "camp_ids": list(camp_ids),
            "features": [[float(v) for v in row] for row in feature_rows],
            "windows": [[int(v) for v in row] for row in windows],
            "schema": "batch_slice_digest_v1",
        }
    )


def build_slice_plans(
    camps: Sequence[Any],
    batch_size: int,
) -> tuple[BatchSlicePlan, ...]:
    """Build immutable slice plans over parsed ``CampTelemetry``-like camps."""
    total = len(camps)
    plans: list[BatchSlicePlan] = []
    for slice_index, (start, end) in enumerate(slice_ranges(total, batch_size)):
        chunk = list(camps[start:end])
        camp_ids = tuple(str(camp.camp_id) for camp in chunk)
        features = [tuple(camp.feature_vector()) for camp in chunk]
        windows = [
            [
                camp.moonset_window.start_epoch,
                camp.moonset_window.end_epoch,
                camp.clear_window.start_epoch,
                camp.clear_window.end_epoch,
            ]
            for camp in chunk
        ]
        digest = slice_digest(camp_ids, features, windows)
        plans.append(
            BatchSlicePlan(
                slice_index=slice_index,
                start_seq=start,
                end_seq=end,
                camp_ids=camp_ids,
                digest=digest,
            )
        )
    return tuple(plans)


def slice_order_indices(
    slice_count: int,
    order: str = ORDER_INPUT,
    shuffle_seed: int = 20261209,
) -> tuple[int, ...]:
    """Return the order in which slices should be processed.

    ``shuffled`` uses a deterministic seeded permutation so adversarial out-of-order
    replays are reproducible; the final merge is order-independent.
    """
    if order not in SUPPORTED_ORDERS:
        raise DarkSkyDomainError(
            code="ERR_INVALID_BATCH_ORDER",
            message=f"order must be one of {SUPPORTED_ORDERS}, got {order!r}",
            http_status=400,
            details={"supported": list(SUPPORTED_ORDERS)},
        )
    indices = list(range(slice_count))
    if order == ORDER_INPUT:
        return tuple(indices)
    if order == ORDER_REVERSE:
        return tuple(reversed(indices))
    rng = random.Random(int(shuffle_seed))
    rng.shuffle(indices)
    return tuple(indices)


def split_records_into_batches(
    records: list[dict[str, Any]],
    batch_size: int,
) -> list[list[dict[str, Any]]]:
    """Plain helper splitting raw candidate JSON records into fixed-size batches."""
    if not isinstance(records, list):
        raise DarkSkyDomainError(
            code="ERR_INVALID_BATCH_INPUT",
            message="records must be a JSON array",
            http_status=400,
        )
    size = normalize_batch_size(batch_size, len(records))
    return [records[start:end] for start, end in slice_ranges(len(records), size)]


def stable_json_digest(payload: Any) -> str:
    """Small helper for session fingerprints independent of dict insertion order."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
