"""Forecast revision ledger: late corrections and withdrawn clear-sky slots.

A forecast correction either replaces a camp's clear window wholesale
(``REVISE_CLEAR_WINDOW``) or carves one or more revoked half-open slots out of the
currently effective clear window (``REVOKE_CLEAR_SLOT``).  ``RESTORE_CLEAR_WINDOW``
returns to the original published window.  All interval arithmetic stays strict
half-open ``[start, end)`` so touching boundaries never double-count.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from stargaze_camp_rank.astro_ctx_prep.contracts import HalfOpenUtcInterval
from stargaze_camp_rank.astro_ctx_prep.expedition_parser import parse_utc_epoch
from stargaze_camp_rank.batch_recommend.contracts import (
    ACTION_RESTORE_WINDOW,
    ACTION_REVISE_WINDOW,
    ACTION_REVOKE_SLOT,
    FORECAST_ACTIONS,
    ForecastRevision,
)
from stargaze_camp_rank.core import DarkSkyDomainError, canonical_config_hash

IntervalPair = tuple[int, int]


def subtract_half_open_interval(
    fragments: Sequence[IntervalPair],
    revoke_start: int,
    revoke_end: int,
) -> list[IntervalPair]:
    """Subtract ``[revoke_start, revoke_end)`` from disjoint half-open fragments."""
    if revoke_end <= revoke_start:
        raise DarkSkyDomainError(
            code="ERR_INVALID_FORECAST_REVISION",
            message=f"Revoked slot requires start < end, got [{revoke_start}, {revoke_end})",
            http_status=400,
            details={"revoke_start_epoch": revoke_start, "revoke_end_epoch": revoke_end},
        )
    result: list[IntervalPair] = []
    for raw_start, raw_end in fragments:
        start, end = int(raw_start), int(raw_end)
        if end <= start:
            continue
        # No overlap with the revocation.
        if revoke_end <= start or revoke_start >= end:
            result.append((start, end))
            continue
        # Left remnant [start, revoke_start).
        if revoke_start > start:
            result.append((start, min(revoke_start, end)))
        # Right remnant [revoke_end, end).
        if revoke_end < end:
            result.append((max(revoke_end, start), end))
    return [(s, e) for s, e in result if e > s]


def normalize_action(raw_action: Any) -> str:
    """Accept the vocabulary used by payloads, CLI files, and tests."""
    if not isinstance(raw_action, str) or not raw_action.strip():
        raise DarkSkyDomainError(
            code="ERR_INVALID_FORECAST_REVISION",
            message="Forecast revision 'action' must be a non-empty string",
            http_status=400,
        )
    action = raw_action.strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "REVISE": ACTION_REVISE_WINDOW,
        "UPDATE_WINDOW": ACTION_REVISE_WINDOW,
        "CORRECT_WINDOW": ACTION_REVISE_WINDOW,
        "REVISE_CLEAR_WINDOW": ACTION_REVISE_WINDOW,
        "REVOKE": ACTION_REVOKE_SLOT,
        "WITHDRAW": ACTION_REVOKE_SLOT,
        "WITHDRAW_SLOT": ACTION_REVOKE_SLOT,
        "REVOKE_SLOT": ACTION_REVOKE_SLOT,
        "REMOVE_SLOT": ACTION_REVOKE_SLOT,
        "RESTORE": ACTION_RESTORE_WINDOW,
        "RESTORE_WINDOW": ACTION_RESTORE_WINDOW,
        "RESTORE_CLEAR_WINDOW": ACTION_RESTORE_WINDOW,
    }
    normalized = aliases.get(action, action)
    if normalized not in FORECAST_ACTIONS:
        raise DarkSkyDomainError(
            code="ERR_INVALID_FORECAST_REVISION",
            message=f"Unsupported forecast revision action '{raw_action}'",
            http_status=400,
            details={"supported": list(FORECAST_ACTIONS)},
        )
    return normalized


def _epoch_or_iso(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise DarkSkyDomainError(
            code="ERR_INVALID_FORECAST_REVISION",
            message=f"Forecast field '{field_name}' must be an epoch int or ISO-8601 string",
            http_status=400,
        )
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip():
        epoch, _ = parse_utc_epoch(value, field_name)
        return epoch
    raise DarkSkyDomainError(
        code="ERR_INVALID_FORECAST_REVISION",
        message=f"Forecast field '{field_name}' has unsupported value {value!r}",
        http_status=400,
    )


def parse_forecast_revision(raw: dict[str, Any], seq: int) -> ForecastRevision:
    """Validate one raw forecast revision payload and assign its monotonic sequence."""
    if not isinstance(raw, dict):
        raise DarkSkyDomainError(
            code="ERR_INVALID_FORECAST_REVISION",
            message="Forecast revision must be a JSON object",
            http_status=400,
        )
    camp_id = str(raw.get("camp_id", "")).strip()
    if not camp_id:
        raise DarkSkyDomainError(
            code="ERR_INVALID_FORECAST_REVISION",
            message="Forecast revision requires non-empty 'camp_id'",
            http_status=400,
        )
    action = normalize_action(raw.get("action", ACTION_REVOKE_SLOT))
    reason = str(raw.get("reason", "") or "")
    issued_at = str(raw.get("issued_at_utc", "") or datetime.now(timezone.utc).isoformat())

    clear_start = _epoch_or_iso(
        raw.get("clear_start_utc", raw.get("clear_start_epoch", raw.get("start_utc", raw.get("start_epoch")))),
        "clear_start",
    )
    clear_end = _epoch_or_iso(
        raw.get("clear_end_utc", raw.get("clear_end_epoch", raw.get("end_utc", raw.get("end_epoch")))),
        "clear_end",
    )
    revoke_start = _epoch_or_iso(
        raw.get("revoke_start_utc", raw.get("revoke_start_epoch", raw.get("slot_start_utc"))),
        "revoke_start",
    )
    revoke_end = _epoch_or_iso(
        raw.get("revoke_end_utc", raw.get("revoke_end_epoch", raw.get("slot_end_utc"))),
        "revoke_end",
    )

    if action == ACTION_REVISE_WINDOW:
        if clear_start is None or clear_end is None or clear_start >= clear_end:
            raise DarkSkyDomainError(
                code="ERR_INVALID_FORECAST_REVISION",
                message=(
                    f"REVISE_CLEAR_WINDOW for {camp_id} requires valid half-open "
                    f"[clear_start, clear_end), got {clear_start!r}..{clear_end!r}"
                ),
                http_status=400,
            )
    elif action == ACTION_REVOKE_SLOT:
        # A revocation may carry explicit slot bounds; when omitted we accept the
        # clear-window style keys as the revoked fragment bounds.
        if revoke_start is None:
            revoke_start = clear_start
        if revoke_end is None:
            revoke_end = clear_end
        if revoke_start is None or revoke_end is None or revoke_start >= revoke_end:
            raise DarkSkyDomainError(
                code="ERR_INVALID_FORECAST_REVISION",
                message=(
                    f"REVOKE_CLEAR_SLOT for {camp_id} requires valid revoked interval "
                    f"[revoke_start, revoke_end), got {revoke_start!r}..{revoke_end!r}"
                ),
                http_status=400,
            )
    # RESTORE needs no bounds.

    return ForecastRevision(
        seq=int(seq),
        camp_id=camp_id,
        action=action,
        clear_start_epoch=clear_start,
        clear_end_epoch=clear_end,
        revoke_start_epoch=revoke_start,
        revoke_end_epoch=revoke_end,
        reason=reason,
        issued_at_utc=issued_at,
    )


class ClearForecastBook:
    """Thread-safe ordered ledger computing the effective clear fragments per camp."""

    def __init__(
        self,
        expedition_id: str | None = None,
        revisions: Iterable[ForecastRevision | dict[str, Any]] = (),
    ) -> None:
        self.expedition_id = expedition_id
        self._lock = threading.RLock()
        self._revisions: list[ForecastRevision] = []
        self._by_camp: dict[str, list[ForecastRevision]] = {}
        for item in revisions:
            self.add(item)

    def add(self, revision: ForecastRevision | dict[str, Any]) -> ForecastRevision:
        with self._lock:
            seq = len(self._revisions) + 1
            if isinstance(revision, ForecastRevision):
                parsed = ForecastRevision(
                    seq=seq,
                    camp_id=revision.camp_id,
                    action=normalize_action(revision.action),
                    clear_start_epoch=revision.clear_start_epoch,
                    clear_end_epoch=revision.clear_end_epoch,
                    revoke_start_epoch=revision.revoke_start_epoch,
                    revoke_end_epoch=revision.revoke_end_epoch,
                    reason=revision.reason,
                    issued_at_utc=revision.issued_at_utc,
                )
            else:
                parsed = parse_forecast_revision(revision, seq=seq)
            self._revisions.append(parsed)
            self._by_camp.setdefault(parsed.camp_id, []).append(parsed)
            return parsed

    def add_many(self, revisions: Iterable[ForecastRevision | dict[str, Any]]) -> list[ForecastRevision]:
        return [self.add(item) for item in revisions]

    @property
    def revision_seq(self) -> int:
        with self._lock:
            return len(self._revisions)

    def revisions(self, camp_id: str | None = None) -> tuple[ForecastRevision, ...]:
        with self._lock:
            if camp_id is None:
                return tuple(self._revisions)
            return tuple(self._by_camp.get(camp_id, ()))

    def digest(self) -> str:
        with self._lock:
            return canonical_config_hash(
                {"revisions": [rev.to_dict() for rev in self._revisions]}
            )

    def effective_fragments(
        self,
        camp_id: str,
        base_clear_window: HalfOpenUtcInterval | IntervalPair | Sequence[int],
    ) -> tuple[IntervalPair, ...]:
        """Apply all ordered revisions for *camp_id* to its original clear window."""
        if isinstance(base_clear_window, HalfOpenUtcInterval):
            fragments: list[IntervalPair] = [
                (base_clear_window.start_epoch, base_clear_window.end_epoch)
            ]
        else:
            fragments = [(int(base_clear_window[0]), int(base_clear_window[1]))]

        with self._lock:
            camp_revisions = list(self._by_camp.get(camp_id, ()))

        for rev in camp_revisions:
            if rev.action == ACTION_REVISE_WINDOW:
                fragments = [(int(rev.clear_start_epoch), int(rev.clear_end_epoch))]  # type: ignore[arg-type]
            elif rev.action == ACTION_REVOKE_SLOT:
                fragments = subtract_half_open_interval(
                    fragments,
                    int(rev.revoke_start_epoch),  # type: ignore[arg-type]
                    int(rev.revoke_end_epoch),  # type: ignore[arg-type]
                )
            elif rev.action == ACTION_RESTORE_WINDOW:
                if isinstance(base_clear_window, HalfOpenUtcInterval):
                    fragments = [
                        (base_clear_window.start_epoch, base_clear_window.end_epoch)
                    ]
                else:
                    fragments = [(int(base_clear_window[0]), int(base_clear_window[1]))]
        return tuple(fragments)

    def fragments_for_camp(self, camp: Any) -> tuple[IntervalPair, ...]:
        """Convenience wrapper accepting a ``CampTelemetry`` or FineRankedCamp-like."""
        window = getattr(camp, "clear_window", None)
        if window is not None:
            return self.effective_fragments(camp.camp_id, window)
        return self.effective_fragments(
            camp.camp_id,
            (int(camp.clear_start_epoch), int(camp.clear_end_epoch)),
        )

    def fragments_by_camp(
        self,
        camps_or_slots: Sequence[Any],
    ) -> dict[str, list[IntervalPair]]:
        """Build ``{camp_id: effective fragments}`` for camps or diversity slots."""
        mapping: dict[str, list[IntervalPair]] = {}
        for item in camps_or_slots:
            camp = getattr(item, "camp", item)
            mapping[camp.camp_id] = list(self.fragments_for_camp(camp))
        return mapping

    def withdrawn_epochs(self, camp_id: str, base_clear_window: Any) -> list[IntervalPair]:
        """Return the revoked fragments (useful for diagnostics/audit)."""
        if isinstance(base_clear_window, HalfOpenUtcInterval):
            base = (base_clear_window.start_epoch, base_clear_window.end_epoch)
        else:
            base = (int(base_clear_window[0]), int(base_clear_window[1]))
        effective = set(self.effective_fragments(camp_id, base))
        # Recompute the union of revocation intervals clipped to the base window.
        withdrawn: list[IntervalPair] = []
        cursor = base[0]
        for rev in self.revisions(camp_id):
            if rev.action == ACTION_REVOKE_SLOT:
                rs = max(base[0], int(rev.revoke_start_epoch))  # type: ignore[arg-type]
                re_ = min(base[1], int(rev.revoke_end_epoch))  # type: ignore[arg-type]
                if re_ > rs:
                    withdrawn.append((rs, re_))
        return withdrawn

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "expedition_id": self.expedition_id,
                "revision_seq": len(self._revisions),
                "digest": self.digest(),
                "revisions": [rev.to_dict() for rev in self._revisions],
            }
