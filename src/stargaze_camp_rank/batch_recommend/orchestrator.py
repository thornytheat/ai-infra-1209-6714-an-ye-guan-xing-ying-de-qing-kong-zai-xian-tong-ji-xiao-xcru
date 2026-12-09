"""Batch recommendation orchestrator: split, map, merge, fence, and reconcile.

The orchestrator is the entry point for the split-batch consistency guarantees:

* candidate camps are parsed once into the canonical eligible order and sliced
  deterministically;
* slices are mapped to order-independent ``CampScoreArtifact`` records (per-camp
  dark-night scores only, no cross-camp Softmax);
* the global merge computes the single Softmax, Hamilton quota mix, and
  half-open clear-window rerank over the complete union -- identical to the
  whole-batch pipeline regardless of slice order or later backfill;
* every emitted list is bound to the policy version/hash and forecast revision
  it was computed under; serving paths fence stale lists after concurrent
  publish/rollback;
* content-addressed slice checkpoints let a rolled-back/interrupted session
  reuse already-mapped artifacts and only rerun the cheap merge, avoiding a
  full recompute that could miss the observation window.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

from stargaze_camp_rank.astro_ctx_prep import prepare_expedition_bundle
from stargaze_camp_rank.batch_recommend.checkpoint_store import BatchGovernanceStore
from stargaze_camp_rank.batch_recommend.compose import compose_batch_result
from stargaze_camp_rank.batch_recommend.contracts import (
    ORDER_INPUT,
    BatchRecommendationOutcome,
    BatchSlicePlan,
    PolicyCurrency,
)
from stargaze_camp_rank.batch_recommend.forecast_book import ClearForecastBook
from stargaze_camp_rank.batch_recommend.score_map import score_camp_slice
from stargaze_camp_rank.batch_recommend.splitter import (
    build_slice_plans,
    slice_order_indices,
)
from stargaze_camp_rank.bortle_welford import (
    build_frozen_stats_from_priors,
    fit_welford_stats,
)
from stargaze_camp_rank.core import DarkSkyDomainError, DarkSkyWalStore
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyPolicySnapshot
from stargaze_camp_rank.sky_fine_ranker.contracts import OodRejectedCamp

try:  # Convenience defaults for component-level construction (no full runtime).
    from stargaze_camp_rank.astro_rank_log import AstroRankLogService
    from stargaze_camp_rank.moonset_rerank import MoonsetRerankService
except Exception:  # pragma: no cover - import surface is always available in-repo
    AstroRankLogService = None  # type: ignore[assignment]
    MoonsetRerankService = None  # type: ignore[assignment]


@dataclass
class _BatchSession:
    session_id: str
    expedition_payload: dict[str, Any]
    candidates_payload: list[dict[str, Any]]
    bundle: Any
    plans: tuple[BatchSlicePlan, ...]
    batch_size: int
    order: str
    shuffle_seed: int
    processing_order: tuple[int, ...]
    book: ClearForecastBook
    use_batch_welford: bool
    frozen_stats: Any
    pinned_policy: DarkSkyPolicySnapshot | None = None
    artifacts_by_slice: dict[int, list[Any]] = field(default_factory=dict)
    ood_by_slice: dict[int, list[tuple[int, OodRejectedCamp]]] = field(default_factory=dict)
    processed_slices: set[int] = field(default_factory=set)
    created_at_utc: str = ""
    last_result: dict[str, Any] | None = None


class BatchRecommendService:
    """Facade coordinating split-batch consensus over the seven domain modules."""

    def __init__(
        self,
        runtime: Any | None = None,
        *,
        store: DarkSkyWalStore | None = None,
        cfg_hub: Any | None = None,
        fine_ranker: Any | None = None,
        moonset_reranker: Any | None = None,
        rank_logger: Any | None = None,
        governance: BatchGovernanceStore | None = None,
        durable: bool = True,
    ) -> None:
        if runtime is not None:
            self.runtime = runtime
            self.store = runtime.store
            self.cfg_hub = runtime.cfg_hub
            self.fine_ranker = runtime.fine_ranker
            self.moonset_reranker = runtime.moonset_reranker
            self.rank_logger = runtime.rank_logger
        elif store is None or cfg_hub is None:
            # Zero-argument convenience: spin up the standard composed runtime.
            from stargaze_camp_rank.cli import StargazeRankRuntime

            runtime = StargazeRankRuntime()
            self.runtime = runtime
            self.store = runtime.store
            self.cfg_hub = runtime.cfg_hub
            self.fine_ranker = runtime.fine_ranker
            self.moonset_reranker = runtime.moonset_reranker
            self.rank_logger = runtime.rank_logger
        else:
            if store is None or cfg_hub is None:
                raise DarkSkyDomainError(
                    code="ERR_BATCH_RUNTIME_REQUIRED",
                    message="BatchRecommendService requires a StargazeRankRuntime or store+cfg_hub",
                    http_status=500,
                )
            self.runtime = None
            self.store = store
            self.cfg_hub = cfg_hub
            self.fine_ranker = fine_ranker
            self.moonset_reranker = moonset_reranker or (
                MoonsetRerankService(store) if MoonsetRerankService is not None else None
            )
            self.rank_logger = rank_logger or (
                AstroRankLogService(store) if AstroRankLogService is not None else None
            )
        self._lock = threading.RLock()
        # Durable SQLite checkpoints are opt-in for the lean one-shot path; the
        # in-memory content-addressed artifact cache always provides reuse within a
        # serving process (the rollback/reconcile fast path).
        if governance is not None:
            self.governance = governance
        elif durable and self.store is not None:
            self.governance = BatchGovernanceStore(self.store)
        else:
            self.governance = None
        self._sessions: dict[str, _BatchSession] = {}
        self._books: dict[str, ClearForecastBook] = {}
        # In-memory content-addressed map-artifact cache (mirrors SQLite checkpoints).
        self._artifact_mem_cache: dict[str, list[Any]] = {}
        self._ood_mem_cache: dict[str, list[dict[str, Any]]] = {}

    # ------------------------------------------------------------------ helpers
    def _active_policy(self) -> DarkSkyPolicySnapshot:
        return self.cfg_hub.get_active_policy()

    def _resolve_stats(self, bundle: Any, policy: DarkSkyPolicySnapshot, use_batch_welford: bool) -> Any:
        if use_batch_welford and bundle.eligible_camps:
            # Global fit over the UNION of all slices: never per-slice statistics.
            return fit_welford_stats(bundle.eligible_camps, eps=policy.welford_eps)
        return build_frozen_stats_from_priors(
            policy.calibration_priors, eps=policy.welford_eps
        )

    def _build_book(
        self,
        expedition_id: str,
        forecast_revisions: Sequence[dict[str, Any]] | ClearForecastBook | None,
    ) -> ClearForecastBook:
        if isinstance(forecast_revisions, ClearForecastBook):
            book = forecast_revisions
            book.expedition_id = expedition_id
            self._books[expedition_id] = book
            return book
        if forecast_revisions:
            book = ClearForecastBook(expedition_id=expedition_id, revisions=forecast_revisions)
            self._books[expedition_id] = book
            if self.governance is not None:
                self.governance.record_forecast_revisions(
                    expedition_id, [rev.to_dict() for rev in book.revisions()]
                )
            return book
        existing = self._books.get(expedition_id)
        return existing or ClearForecastBook(expedition_id=expedition_id)

    def apply_forecast_revisions(
        self,
        expedition_id: str,
        revisions: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Record a late forecast correction/withdrawal for an expedition."""
        with self._lock:
            book = self._books.get(expedition_id) or ClearForecastBook(expedition_id=expedition_id)
            book.add_many(revisions)
            self._books[expedition_id] = book
            if self.governance is not None:
                self.governance.record_forecast_revisions(
                    expedition_id, [rev.to_dict() for rev in book.revisions()[-len(revisions):]]
                )
            return book.to_dict()

    def latest_forecast_seq(self, expedition_id: str) -> int:
        book = self._books.get(expedition_id)
        return book.revision_seq if book is not None else 0

    def _currency(
        self,
        pinned_policy: DarkSkyPolicySnapshot,
        forecast_seq: int,
        expedition_id: str,
    ) -> PolicyCurrency:
        active = self._active_policy()
        return PolicyCurrency(
            pinned_policy_version=pinned_policy.version,
            pinned_config_hash=pinned_policy.config_hash,
            active_policy_version=active.version,
            active_config_hash=active.config_hash,
            forecast_revision_seq=forecast_seq,
            latest_forecast_revision_seq=self.latest_forecast_seq(expedition_id),
        )

    # ------------------------------------------------------------- slice mapping
    def _map_plan(
        self,
        session: _BatchSession,
        plan: BatchSlicePlan,
        policy: DarkSkyPolicySnapshot,
    ) -> tuple[list[Any], list[tuple[int, OodRejectedCamp]], bool]:
        """Map one slice with content-addressed checkpoint reuse; return (artifacts, ood, hit)."""
        exp_fp = session.bundle.expedition.raw_fingerprint
        cache_key = BatchGovernanceStore.artifact_key(exp_fp, policy.config_hash, plan.digest)

        cached_artifacts = self._artifact_mem_cache.get(cache_key)
        cached_ood_dicts = self._ood_mem_cache.get(cache_key)
        if cached_artifacts is not None and cached_ood_dicts is not None:
            artifacts = list(cached_artifacts)
            ood = self._rebuild_ood(cached_ood_dicts, policy)
            return artifacts, ood, True

        if self.governance is not None:
            stored = self.governance.get_slice_artifacts(
                expedition_fingerprint=exp_fp,
                policy_config_hash=policy.config_hash,
                slice_digest=plan.digest,
            )
            if stored is not None:
                artifact_dicts, ood_dicts = stored
                from stargaze_camp_rank.batch_recommend.contracts import CampScoreArtifact

                artifacts = [CampScoreArtifact.from_dict(item) for item in artifact_dicts]
                ood = self._rebuild_ood(ood_dicts, policy)
                self._artifact_mem_cache[cache_key] = artifacts
                self._ood_mem_cache[cache_key] = ood_dicts
                return artifacts, ood, True

        chunk = list(session.bundle.eligible_camps[plan.start_seq:plan.end_seq])
        artifacts, ood = score_camp_slice(
            chunk,
            session.bundle.expedition,
            policy,
            session.frozen_stats,
            start_seq=plan.start_seq,
        )
        ood_dicts = [
            {"seq": seq, **record.to_dict()} for seq, record in ood
        ]
        self._artifact_mem_cache[cache_key] = artifacts
        self._ood_mem_cache[cache_key] = ood_dicts
        if self.governance is not None:
            self.governance.put_slice_artifacts(
                session_id=session.session_id,
                expedition_fingerprint=exp_fp,
                policy_config_hash=policy.config_hash,
                slice_digest=plan.digest,
                slice_index=plan.slice_index,
                artifacts=[art.to_dict() for art in artifacts],
                ood_records=ood_dicts,
            )
        return artifacts, ood, False

    @staticmethod
    def _rebuild_ood(
        ood_dicts: Sequence[dict[str, Any]],
        policy: DarkSkyPolicySnapshot,
    ) -> list[tuple[int, OodRejectedCamp]]:
        rebuilt: list[tuple[int, OodRejectedCamp]] = []
        for item in ood_dicts:
            seq = int(item.get("seq", 0))
            record = OodRejectedCamp(
                camp_id=str(item["camp_id"]),
                name=str(item.get("name", item["camp_id"])),
                terrain=str(item["terrain"]),
                bortle_class=int(item["bortle_class"]),
                free_energy=float(item["free_energy"]),
                threshold=float(item.get("threshold", policy.ood_energy_threshold)),
                reason_code=str(item.get("reason_code", "OOD_REJECTED")),
                detail=str(item.get("detail", "")),
            )
            rebuilt.append((seq, record))
        return rebuilt

    # ------------------------------------------------------------------ sessions
    def create_session(
        self,
        expedition_payload: dict[str, Any],
        candidates_payload: list[dict[str, Any]],
        *,
        batch_size: int = 64,
        order: str = ORDER_INPUT,
        shuffle_seed: int = 20261209,
        forecast_revisions: Sequence[dict[str, Any]] | ClearForecastBook | None = None,
        use_batch_welford: bool = False,
        session_id: str | None = None,
    ) -> _BatchSession:
        """Parse inputs, build deterministic slice plans, and register a session."""
        if not isinstance(expedition_payload, dict):
            raise DarkSkyDomainError("ERR_INVALID_EXPEDITION", "expedition payload must be an object", 400)
        if not isinstance(candidates_payload, list):
            raise DarkSkyDomainError("ERR_INVALID_EXPEDITION", "candidates must be a JSON array", 400)

        policy = self._active_policy()
        bundle = prepare_expedition_bundle(expedition_payload, candidates_payload)
        plans = build_slice_plans(bundle.eligible_camps, batch_size)
        processing_order = slice_order_indices(len(plans), order=order, shuffle_seed=shuffle_seed)
        book = self._build_book(bundle.expedition.expedition_id, forecast_revisions)
        frozen_stats = self._resolve_stats(bundle, policy, use_batch_welford)
        sid = session_id or f"BATCH-{uuid.uuid4().hex[:12].upper()}"
        session = _BatchSession(
            session_id=sid,
            expedition_payload=expedition_payload,
            candidates_payload=candidates_payload,
            bundle=bundle,
            plans=plans,
            batch_size=int(batch_size),
            order=order,
            shuffle_seed=int(shuffle_seed),
            processing_order=processing_order,
            book=book,
            use_batch_welford=use_batch_welford,
            frozen_stats=frozen_stats,
            pinned_policy=policy,
            created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        with self._lock:
            self._sessions[sid] = session
        if self.governance is not None:
            self.governance.upsert_session(
                {
                    "session_id": sid,
                    "expedition_id": bundle.expedition.expedition_id,
                    "expedition_fingerprint": bundle.expedition.raw_fingerprint,
                    "pinned_policy_version": policy.version,
                    "pinned_config_hash": policy.config_hash,
                    "forecast_revision_seq": book.revision_seq,
                    "forecast_digest": book.digest(),
                    "batch_size": session.batch_size,
                    "order_mode": order,
                    "total_camps": len(bundle.eligible_camps),
                    "slice_count": len(plans),
                    "completed_slice_count": 0,
                    "status": "PLANNING",
                    "result": None,
                    "created_at_utc": session.created_at_utc,
                }
            )
        return session

    def process_slice(
        self,
        session_id: str,
        slice_index: int,
    ) -> dict[str, Any]:
        """Map one planned slice (used by streaming/out-of-order workers)."""
        session = self._require_session(session_id)
        policy = session.pinned_policy or self._active_policy()
        plan = next((p for p in session.plans if p.slice_index == slice_index), None)
        if plan is None:
            raise DarkSkyDomainError(
                code="ERR_BATCH_SLICE_NOT_FOUND",
                message=f"Session {session_id} has no slice {slice_index}",
                http_status=404,
                details={"slice_count": len(session.plans)},
            )
        artifacts, ood, hit = self._map_plan(session, plan, policy)
        session.artifacts_by_slice[slice_index] = artifacts
        session.ood_by_slice[slice_index] = ood
        session.processed_slices.add(slice_index)
        self._persist_session_progress(session, policy)
        return {
            "session_id": session_id,
            "slice_index": slice_index,
            "camp_count": plan.camp_count,
            "artifact_count": len(artifacts),
            "checkpoint_hit": hit,
        }

    def append_candidates(
        self,
        session_id: str,
        extra_candidates_payload: list[dict[str, Any]],
        *,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Backfill vacancies by appending more camps and replanning the union.

        The whole union is re-sliced deterministically; already mapped content
        artifacts are reused via the content-addressed cache.  Global merge over
        the union yields exactly the whole-batch result for the final candidate set.
        """
        session = self._require_session(session_id)
        merged_payload = list(session.candidates_payload) + list(extra_candidates_payload)
        new_session = self.create_session(
            session.expedition_payload,
            merged_payload,
            batch_size=batch_size or session.batch_size,
            order=session.order,
            shuffle_seed=session.shuffle_seed,
            forecast_revisions=session.book,
            use_batch_welford=session.use_batch_welford,
            session_id=session.session_id,
        )
        # Preserve processed map artifacts via the content cache; mark all plans
        # eligible for cache reuse on finalize.
        self._sessions[session_id] = new_session
        return {
            "session_id": session_id,
            "total_camps": len(new_session.bundle.eligible_camps),
            "slice_count": len(new_session.plans),
            "backfilled_camps": len(extra_candidates_payload),
        }

    def _persist_session_progress(self, session: _BatchSession, policy: DarkSkyPolicySnapshot) -> None:
        if self.governance is None:
            return
        self.governance.upsert_session(
            {
                "session_id": session.session_id,
                "expedition_id": session.bundle.expedition.expedition_id,
                "expedition_fingerprint": session.bundle.expedition.raw_fingerprint,
                "pinned_policy_version": policy.version,
                "pinned_config_hash": policy.config_hash,
                "forecast_revision_seq": session.book.revision_seq,
                "forecast_digest": session.book.digest(),
                "batch_size": session.batch_size,
                "order_mode": session.order,
                "total_camps": len(session.bundle.eligible_camps),
                "slice_count": len(session.plans),
                "completed_slice_count": len(session.processed_slices),
                "status": "PROCESSING",
                "result": None,
                "created_at_utc": session.created_at_utc,
            }
        )

    def _require_session(self, session_id: str) -> _BatchSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise DarkSkyDomainError(
                code="ERR_BATCH_SESSION_NOT_FOUND",
                message=f"Unknown batch session '{session_id}'",
                http_status=404,
            )
        return session

    # --------------------------------------------------------------- finalize
    def finalize_session_outcome(
        self,
        session_id: str,
        *,
        archive: bool = True,
        export_path: str | None = None,
        require_current_policy: bool = False,
    ) -> BatchRecommendationOutcome:
        """Merge all processed slices into the consensus slate and fence currency."""
        started = time.perf_counter()
        session = self._require_session(session_id)

        # The session is pinned to the policy snapshot its slices were mapped under;
        # currency fencing below compares that pin against the live pointer so a
        # concurrent publish/rollback can never relabel an old list as current.
        policy = session.pinned_policy or self._active_policy()

        # Process any slices not yet mapped (covers one-shot runs and partial resumes).
        hits = 0
        misses = 0
        for slice_index in session.processing_order:
            if slice_index in session.processed_slices:
                plan = next(p for p in session.plans if p.slice_index == slice_index)
                # Ensure artifacts are loaded into session from cache if needed.
                if slice_index not in session.artifacts_by_slice:
                    artifacts, ood, hit = self._map_plan(session, plan, policy)
                    session.artifacts_by_slice[slice_index] = artifacts
                    session.ood_by_slice[slice_index] = ood
                    session.processed_slices.add(slice_index)
                    hits += int(hit)
                    misses += int(not hit)
                continue
            plan = next(p for p in session.plans if p.slice_index == slice_index)
            artifacts, ood, hit = self._map_plan(session, plan, policy)
            session.artifacts_by_slice[slice_index] = artifacts
            session.ood_by_slice[slice_index] = ood
            session.processed_slices.add(slice_index)
            hits += int(hit)
            misses += int(not hit)

        all_artifacts: list[Any] = []
        all_ood: list[tuple[int, OodRejectedCamp]] = []
        for plan in sorted(session.plans, key=lambda p: p.slice_index):
            all_artifacts.extend(session.artifacts_by_slice.get(plan.slice_index, []))
            all_ood.extend(session.ood_by_slice.get(plan.slice_index, []))

        currency = self._currency(policy, session.book.revision_seq,
                                  session.bundle.expedition.expedition_id)
        if require_current_policy and not currency.is_current:
            raise DarkSkyDomainError(
                code="ERR_STALE_BATCH_POLICY_FENCED",
                message=(
                    f"Batch session {session_id} is bound to policy v"
                    f"{currency.pinned_policy_version} ({currency.pinned_config_hash[:12]}), "
                    f"but live policy is v{currency.active_policy_version} "
                    f"({currency.active_config_hash[:12]}); refusing to serve stale list"
                ),
                http_status=409,
                details=currency.to_dict(),
            )

        meta = {
            "session_id": session_id,
            "mode": "split_batch_global_consensus",
            "batch_size": session.batch_size,
            "batch_count": len(session.plans),
            "total_eligible_camps": len(session.bundle.eligible_camps),
            "order_mode": session.order,
            "shuffle_seed": session.shuffle_seed,
            "processing_order": list(session.processing_order),
            "slice_processing": [
                {
                    "slice_index": plan.slice_index,
                    "start_seq": plan.start_seq,
                    "end_seq": plan.end_seq,
                    "camp_count": plan.camp_count,
                    "digest": plan.digest,
                    "artifact_count": len(session.artifacts_by_slice.get(plan.slice_index, [])),
                }
                for plan in sorted(session.plans, key=lambda p: p.slice_index)
            ],
            "checkpoint_hits": hits,
            "checkpoint_misses": misses,
            "resumed": hits > 0,
            "forecast_revision_seq": session.book.revision_seq,
            "forecast_digest": session.book.digest(),
            "invariant": "SCORES_QUOTAS_AND_SLATE_EQUAL_WHOLE_BATCH",
        }

        result = compose_batch_result(
            runtime=self.runtime or _RuntimeShim(self),
            bundle=session.bundle,
            artifacts=all_artifacts,
            ood_records=all_ood,
            policy=policy,
            frozen_stats=session.frozen_stats,
            forecast_book=session.book if session.book.revision_seq > 0 else None,
            currency=currency,
            batch_meta=meta,
            archive=archive,
            export_path=export_path,
        )

        elapsed = time.perf_counter() - started
        result["batch_recommendation"]["elapsed_sec"] = round(elapsed, 6)
        session.last_result = result

        if self.governance is not None:
            self.governance.upsert_session(
                {
                    "session_id": session_id,
                    "expedition_id": session.bundle.expedition.expedition_id,
                    "expedition_fingerprint": session.bundle.expedition.raw_fingerprint,
                    "pinned_policy_version": policy.version,
                    "pinned_config_hash": policy.config_hash,
                    "forecast_revision_seq": session.book.revision_seq,
                    "forecast_digest": session.book.digest(),
                    "batch_size": session.batch_size,
                    "order_mode": session.order,
                    "total_camps": len(session.bundle.eligible_camps),
                    "slice_count": len(session.plans),
                    "completed_slice_count": len(session.processed_slices),
                    "status": "COMPLETED" if currency.is_current else "COMPLETED_STALE_FENCED",
                    "result": result,
                    "created_at_utc": session.created_at_utc,
                }
            )

        return BatchRecommendationOutcome(
            result=result,
            session_id=session_id,
            plan=session.plans,
            order=session.order,
            processing_order=session.processing_order,
            currency=currency,
            checkpoint_hits=hits,
            checkpoint_misses=misses,
            resumed=hits > 0,
            elapsed_sec=elapsed,
            forecast_seq=session.book.revision_seq,
        )

    def finalize_session(self, session_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.finalize_session_outcome(session_id, **kwargs).to_dict()

    # ------------------------------------------------------------- one-shot run
    def run_outcome(
        self,
        expedition_payload: dict[str, Any],
        candidates_payload: list[dict[str, Any]],
        *,
        batch_size: int = 64,
        order: str = ORDER_INPUT,
        shuffle_seed: int = 20261209,
        forecast_revisions: Sequence[dict[str, Any]] | ClearForecastBook | None = None,
        use_batch_welford: bool = False,
        session_id: str | None = None,
        archive: bool = True,
        export_path: str | None = None,
        require_current_policy: bool = False,
    ) -> BatchRecommendationOutcome:
        session = self.create_session(
            expedition_payload,
            candidates_payload,
            batch_size=batch_size,
            order=order,
            shuffle_seed=shuffle_seed,
            forecast_revisions=forecast_revisions,
            use_batch_welford=use_batch_welford,
            session_id=session_id,
        )
        # Map slices in the requested (possibly shuffled/reversed) processing order.
        policy = session.pinned_policy or self._active_policy()
        hits = misses = 0
        for slice_index in session.processing_order:
            plan = next(p for p in session.plans if p.slice_index == slice_index)
            artifacts, ood, hit = self._map_plan(session, plan, policy)
            session.artifacts_by_slice[slice_index] = artifacts
            session.ood_by_slice[slice_index] = ood
            session.processed_slices.add(slice_index)
            hits += int(hit)
            misses += int(not hit)
        outcome = self.finalize_session_outcome(
            session.session_id,
            archive=archive,
            export_path=export_path,
            require_current_policy=require_current_policy,
        )
        # Report aggregate map checkpoint stats on the outcome/result meta.
        outcome.checkpoint_hits = hits + outcome.checkpoint_hits
        outcome.checkpoint_misses = misses + outcome.checkpoint_misses
        outcome.result["batch_recommendation"]["checkpoint_hits"] = outcome.checkpoint_hits
        outcome.result["batch_recommendation"]["checkpoint_misses"] = outcome.checkpoint_misses
        outcome.result["batch_recommendation"]["resumed"] = hits > 0
        return outcome

    def run(self, expedition_payload: dict[str, Any], candidates_payload: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        """One-shot split-batch recommendation returning the pipeline-shaped dict."""
        return self.run_outcome(expedition_payload, candidates_payload, **kwargs).to_dict()

    def recommend(self, expedition_payload: dict[str, Any], candidates_payload: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        """Convenience alias for :meth:`run`."""
        return self.run(expedition_payload, candidates_payload, **kwargs)

    def recommend_batches(self, expedition_payload: dict[str, Any], candidates_payload: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        """Convenience alias for :meth:`run`."""
        return self.run(expedition_payload, candidates_payload, **kwargs)

    # ----------------------------------------------------------- reconciliation
    def reconcile_session(self, session_id: str, *, archive: bool = True) -> dict[str, Any]:
        """Re-finalize a session under the CURRENT active policy.

        Map artifacts keyed by ``(expedition, policy_hash, slice_digest)`` are
        reused; after a rollback to a previously computed policy version this is
        essentially a global merge only -- fast enough to fit the observation
        window instead of recomputing the whole batch from scratch.
        """
        session = self._require_session(session_id)
        active_policy = self._active_policy()
        # Re-pin the session to the live policy (e.g. after a concurrent rollback) and
        # rebuild policy-bound priors.  Slice artifacts are content+hash addressed, so
        # mapping under the restored historical hash is reused from checkpoints.
        session.pinned_policy = active_policy
        session.frozen_stats = self._resolve_stats(
            session.bundle, active_policy, session.use_batch_welford
        )
        # Drop per-session mapped arrays so finalize re-resolves content cache
        # under the active policy (which may match a rolled-back historical hash).
        session.artifacts_by_slice.clear()
        session.ood_by_slice.clear()
        session.processed_slices.clear()
        outcome = self.finalize_session_outcome(session_id, archive=archive)
        if not outcome.currency.is_current:
            raise DarkSkyDomainError(
                code="ERR_STALE_BATCH_POLICY_FENCED",
                message=(
                    f"Reconciled session {session_id} still does not match live policy "
                    f"v{outcome.currency.active_policy_version}"
                ),
                http_status=409,
                details=outcome.currency.to_dict(),
            )
        return outcome.to_dict()

    def serve_live(self, expedition_id: str, *, session_id: str | None = None) -> dict[str, Any]:
        """Return the latest completed list only when it matches the live policy."""
        result: dict[str, Any] | None = None
        if session_id is not None:
            session = self._sessions.get(session_id)
            if session is not None:
                result = session.last_result
                if result is None and self.governance is not None:
                    record = self.governance.get_session(session_id)
                    result = record.get("result") if record else None
            elif self.governance is not None:
                record = self.governance.get_session(session_id)
                result = record.get("result") if record else None
        elif self.governance is not None:
            record = self.governance.latest_session_for_expedition(expedition_id)
            if record is not None and record.get("result") is not None:
                result = record["result"]
            else:
                # Fall back to an in-memory session for this expedition.
                for session in reversed(list(self._sessions.values())):
                    if session.bundle.expedition.expedition_id == expedition_id and session.last_result:
                        result = session.last_result
                        break
        if result is None:
            raise DarkSkyDomainError(
                code="ERR_NO_LIVE_BATCH_SLATE",
                message=f"No completed batch recommendation for expedition '{expedition_id}'",
                http_status=404,
            )
        currency = result.get("batch_recommendation", {}).get("currency", {})
        active = self._active_policy()
        current = (
            currency.get("is_current", False)
            and currency.get("active_policy_version") == active.version
            and currency.get("active_config_hash") == active.config_hash
        )
        if not current:
            raise DarkSkyDomainError(
                code="ERR_STALE_BATCH_POLICY_FENCED",
                message=(
                    "Refusing to serve a batch slate bound to a non-active policy "
                    "version; reconcile the session or rerun under the live policy"
                ),
                http_status=409,
                details=currency,
            )
        return result


class _RuntimeShim:
    """Allows compose to run with component injections instead of a full runtime."""

    def __init__(self, service: BatchRecommendService) -> None:
        self.moonset_reranker = service.moonset_reranker
        self.rank_logger = service.rank_logger
