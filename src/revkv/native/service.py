"""API/CLI-facing product service over the native RocksDB authority."""

from __future__ import annotations

import base64
from collections import OrderedDict, deque
import copy
import hashlib
import json
import math
import secrets
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from ..product.editing import (
    EDIT_SAVE_MODE_V2,
    build_multi_hunk_edit_plan,
    public_edit_plan,
)
from .external_dependency import DaseRError, require_external_dependency
from .ec4_policy import (
    Accounting as EC4Accounting,
    Gate as EC4Gate,
    GateStatus as EC4GateStatus,
    MaintenanceHistory as EC4MaintenanceHistory,
    MaintenanceInputs as EC4MaintenanceInputs,
    Representation as EC4Representation,
    RepresentationCandidate as EC4RepresentationCandidate,
    SemanticRisk as EC4SemanticRisk,
    ViewPolicyConfig as EC4ViewPolicyConfig,
    decide_joint as decide_ec4_joint,
    observed_cost as ec4_observed_cost,
    unknown_cost as ec4_unknown_cost,
)
from .errors import (
    NativeBusy,
    NativeConflict,
    NativeInvalidArgument,
    NativeNotFound,
    NativeStoreClosed,
    NativeUnsupported,
)
from .owners import (
    OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID,
    OwnerLedger,
)
from .policy import SemanticRisk, ThreeFactorRebasePolicy
from .profiling import (
    PROFILE_MODE_BOUNDED_ASYNC,
    StructuredProfiler,
    profiled,
)
from .representation_selector import (
    BoundedSourceBindingMemo,
    PreviewCandidate,
    RequestView,
    analyze_question_source_locator,
    analyze_query_binding,
    plan_preview_candidates,
    qualify_unrelated_delete_history,
    qualify_unchanged_base_binding,
    resolve_question_contract,
    select_request_view,
    select_request_view_cache_aware,
    select_request_view_cheap,
    select_request_view_v39_exact,
)
from .shadow_apc import ShadowAPC
from .cost_snapshot import build_snapshot as build_cost_snapshot
from .generalized_rebase_policy import (
    BoundedGainConfig,
    SCHEMA as GENERALIZED_REBASE_SCHEMA,
    RENEWAL_PLAN_SCHEMA,
    DecisionGates as GeneralizedDecisionGates,
    generalized_bounded_gain_decision,
    generalized_policy_decision,
    generalized_renewal_plan_decision,
)
from .store import NativeDocumentStore, encode_compound_hunks
from .tasks import CacheTaskIdentity, CacheTaskManager
from .unified_policy import (
    LiveActionEstimate,
    QARState,
    QRentState,
    QStop2Calibration,
    qar_decide,
    qrent_decide,
    qstop2_decide,
)


def _decode_base64(value: Any, field: str) -> bytes:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be base64 text")
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as exc:
        raise TypeError(f"{field} is not canonical base64") from exc


def _utf8(value: bytes, field: str) -> str:
    try:
        return value.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise NativeUnsupported(
            "model-facing native documents must be UTF-8",
            status=7,
            native_code="INFERENCE_REQUIRES_UTF8",
            details={"field": field},
        ) from exc


def _document_key(database_id: str, tenant_id: str, doc_id: str) -> str:
    encoded = json.dumps(
        [database_id, tenant_id, doc_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"revkv:{hashlib.sha256(encoded).hexdigest()}"


class NativeRevKVService:
    """Native document authority with optional qualified DaseR integration."""

    _ANALYSIS_SNAPSHOT_ATTEMPTS = 3
    # Product analysis is a correctness path, not a creative-generation path.
    # Keep DELTA/FULL comparisons reproducible and prevent the DaseR/vLLM
    # server default (temperature=0.7) from turning semantic qualification
    # into a sampling lottery.
    _ANALYSIS_GENERATION_PARAMETERS = {"max_tokens": 256, "temperature": 0.0}
    _RETIREMENT_INITIAL_RETRY_SECONDS = 0.05
    _RETIREMENT_MAX_RETRY_SECONDS = 1.0
    _RETIREMENT_CLOSE_WAIT_SECONDS = 0.5
    _CACHE_SUPERSESSION_REASON = "CACHE_INCARNATION_SUPERSEDED"
    _LATEST_BLOCKS_RENDERER_VERSION = "rockskv.latest-blocks.v1"
    # The native projection continues to expose the audited V5 coordinate
    # contract.  V6 changes only the model-facing rendering: the canonical
    # payload still carries every byte coordinate and oracle field so DaseR
    # can independently reconstruct the latest document before emitting the
    # minimal prompt.  Keep the two versions separate so an old V5 KV owner
    # can never be accepted for the new token stream.
    _FOLDED_V2_NATIVE_RENDERER_VERSION = "rockskv.folded-updates.v6"
    _FOLDED_V2_RENDERER_VERSION = "rockskv.folded-updates.v7-minimal.3"
    _FOLDED_STABLE_BASE_REPRESENTATION = "STABLE_BASE_FOLDED"
    _MAX_DOCUMENT_BYTES = 256 * 1024 * 1024
    _MAX_COMPOUND_REPLACEMENT_BYTES = 64 * 1024 * 1024
    _QRENT_STATE_SCHEMA = "rockskv.ec20.qrent-state.v2"
    _QRENT_LEGACY_STATE_SCHEMAS = {"rockskv.ec14.qrent-state.v1"}
    _QRENT_STATE_TENANT = "__rockskv_internal_qrent_v1__"

    @staticmethod
    def _cache_control_label(admission: object) -> str:
        if not isinstance(admission, Mapping):
            return "DISABLED_SKIP_LOAD_AND_STORE"
        load = bool(admission.get("load"))
        store = bool(admission.get("store"))
        if load and store:
            return "ENABLED_LOAD_AND_STORE"
        if store:
            return "ENABLED_STORE_SKIP_EXTERNAL_LOAD"
        if load:
            return "ENABLED_LOAD_SKIP_EXTERNAL_STORE"
        if not bool(admission.get("true_bypass")):
            return "ENABLED_APC_SKIP_EXTERNAL_LOAD_AND_STORE"
        return "DISABLED_SKIP_LOAD_AND_STORE"

    def __init__(
        self,
        store: NativeDocumentStore,
        *,
        daser: Any | None = None,
        compute_signature: str | None = None,
        rebuild_policy: str = "lazy",
        max_eager_tasks: int = 8,
        eager_cache_salt: str | None = None,
        policy: ThreeFactorRebasePolicy | None = None,
        natural_compaction_on_patch: bool = False,
        cache_observation_ttl_seconds: float = 60.0,
        owner_ledger_path: str | Path | None = None,
        profiler: StructuredProfiler | None = None,
        profiler_owned: bool | None = None,
    ) -> None:
        if rebuild_policy not in {"lazy", "eager"}:
            raise ValueError("rebuild_policy must be lazy or eager")
        if not isinstance(natural_compaction_on_patch, bool):
            raise TypeError("natural_compaction_on_patch must be boolean")
        if (daser is None) != (compute_signature is None):
            raise ValueError("DaseR and compute_signature must be configured together")
        if compute_signature is not None and (
            not isinstance(compute_signature, str)
            or not compute_signature
            or "\x00" in compute_signature
        ):
            raise TypeError("compute_signature must be non-empty NUL-free text")
        if eager_cache_salt is not None and (
            not isinstance(eager_cache_salt, str)
            or not eager_cache_salt
            or len(eager_cache_salt) > 128
            or "\x00" in eager_cache_salt
        ):
            raise TypeError(
                "eager_cache_salt must be a non-empty string of at most 128 "
                "characters without NUL"
            )
        if (
            isinstance(cache_observation_ttl_seconds, bool)
            or not isinstance(cache_observation_ttl_seconds, (int, float))
            or not math.isfinite(float(cache_observation_ttl_seconds))
            or float(cache_observation_ttl_seconds) <= 0
        ):
            raise TypeError("cache_observation_ttl_seconds must be finite and positive")
        self.store = store
        self.profiler = profiler or StructuredProfiler()
        self._profiler_owned = (
            profiler is None if profiler_owned is None else bool(profiler_owned)
        )
        raw_database_id = getattr(store, "database_id", None)
        if not isinstance(raw_database_id, str) or not raw_database_id:
            raw_database_id = "TEST_DOUBLE:" + str(
                getattr(store, "database_path", "memory")
            )
        self.database_id = raw_database_id
        self.daser = daser
        self.compute_signature = compute_signature
        self.rebuild_policy = rebuild_policy
        # DaseR namespaces rolling prefix keys with vLLM's APC salt.  Eager
        # work must use the same immutable service-level namespace as product
        # requests; warming without it can reach READY for a chain that every
        # salted foreground request will correctly reject as divergent.
        self.eager_cache_salt = eager_cache_salt
        self.policy = policy or ThreeFactorRebasePolicy()
        self.natural_compaction_on_patch = natural_compaction_on_patch
        self.cache_observation_ttl_ns = int(float(cache_observation_ttl_seconds) * 1_000_000_000)
        self.tasks = CacheTaskManager(max_pending=max_eager_tasks)
        self._close_lock = threading.Lock()
        self._closed = False
        self._lease_condition = threading.Condition(threading.RLock())
        self._active_external_leases = 0
        self._close_task_result: dict[str, Any] | None = None
        self._close_retirement_result: dict[str, Any] | None = None
        self._store_close_result: dict[str, Any] | None = None
        self._profile_close_result: dict[str, Any] | None = None
        self._observation_lock = threading.RLock()
        # RocksDB serializes process writers, while this lock makes the
        # read/decide/persist QRENT sequence linearizable between service
        # threads.  The durable document CAS below remains the final guard.
        self._unified_policy_lock = threading.RLock()
        self._cache_observations: dict[CacheTaskIdentity, dict[str, Any]] = {}
        # Past-only, bounded process-local query history for the shadow cost
        # snapshot.  It is diagnostic input, never durable policy state.
        self._shadow_query_history: OrderedDict[
            tuple[str, str, int], list[int]
        ] = OrderedDict()
        # Research-only, bounded completed-request observations for V32's
        # cache-aware selector.  This state is process-local and never changes
        # durable document/Owner policy.
        self._cache_aware_history: OrderedDict[
            tuple[str, str, int], dict[str, Any]
        ] = OrderedDict()
        self._cache_aware_requests: deque[
            tuple[int, tuple[str, str, int], int]
        ] = deque(maxlen=64)
        self._cache_aware_sequence = 0
        # Exact-source process-local preparation only. It stores neither the
        # question nor a selected view and is destroyed with this service.
        self._source_binding_memo = BoundedSourceBindingMemo()
        # V39 is an explicit research mode.  Its shared process-local shadow
        # never changes native, Owner, DaseR, or vLLM state.
        self._v39_shadow: ShadowAPC | None = None
        self._v39_last_view: OrderedDict[tuple[str, str, int], str] = OrderedDict()
        self._retirement_events: list[dict[str, Any]] = []
        self._retirement_condition = threading.Condition(threading.RLock())
        self._pending_retirements: dict[CacheTaskIdentity, dict[str, Any]] = {}
        # A queued record remains in ``_pending_retirements`` while the
        # compensation worker performs its remote RPC.  Track that interval
        # explicitly so a foreground product-GC call can either atomically
        # claim the record between retries or report the background executor;
        # it must never issue a concurrent retire/drain/release sequence for
        # the same exact owner.
        self._retirement_inflight: set[CacheTaskIdentity] = set()
        self._retirement_thread: threading.Thread | None = None
        self._retirement_stop = False
        self._retirement_persistence_lock = threading.RLock()
        self._retirement_persistence_open = True
        # Natural CompactionJob publication is durable in the document column
        # family before its deterministic owner-outbox record is recovered.
        # Serialize active-service consumption of that native outbox so two
        # concurrent product calls cannot independently select or queue a
        # different retirement set for the same publication.
        self._outbox_reconciliation_lock = threading.RLock()
        self._outbox_pending_lock = threading.RLock()
        self._outbox_pending: dict[str, dict[str, Any]] = {}
        database_path = getattr(store, "database_path", None)
        if owner_ledger_path is None and database_path is not None:
            database = Path(database_path).resolve(strict=False)
            owner_ledger_path = database.parent / (
                f"{database.name}.revkv-owner-ledger.json"
            )
        native_ledger_store = (
            store
            if callable(getattr(store, "ledger_snapshot", None))
            and callable(getattr(store, "ledger_apply", None))
            else None
        )
        self.owner_ledger = OwnerLedger(
            owner_ledger_path,
            native_store=native_ledger_store,
            profiler=self.profiler,
        )
        self._owner_reconciliation = self._reconcile_owner_ledger()
        self._outbox_reconciliation = self._reconcile_native_outbox()

    def __enter__(self) -> NativeRevKVService:  # noqa: PYI034
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    @classmethod
    def open(
        cls,
        database_path: str | Path,
        *,
        library_path: str | Path,
        expected_patch_sha256: str,
        create_if_missing: bool = True,
        daser_url: str | None = None,
        prepared_prompt_reuse: bool = False,
        compute_signature: str | None = None,
        rebuild_policy: str = "lazy",
        max_eager_tasks: int = 8,
        eager_cache_salt: str | None = None,
        natural_compaction_on_patch: bool = True,
        cache_observation_ttl_seconds: float = 60.0,
        owner_ledger_path: str | Path | None = None,
        profile_trace_path: str | Path | None = None,
        profile_sink_mode: str = PROFILE_MODE_BOUNDED_ASYNC,
        profile_queue_capacity: int = 4096,
    ) -> NativeRevKVService:
        profiler = StructuredProfiler(
            profile_trace_path,
            mode=profile_sink_mode,
            queue_capacity=profile_queue_capacity,
        )
        store: NativeDocumentStore | None = None
        try:
            daser = (
                None
                if daser_url is None
                else require_external_dependency(
                    daser_url, profiler=profiler,
                    prepared_prompt_reuse=prepared_prompt_reuse,
                )
            )
            store = NativeDocumentStore.open(
                database_path,
                library_path=library_path,
                expected_patch_sha256=expected_patch_sha256,
                create_if_missing=create_if_missing,
            )
            return cls(
                store,
                daser=daser,
                compute_signature=compute_signature,
                rebuild_policy=rebuild_policy,
                max_eager_tasks=max_eager_tasks,
                eager_cache_salt=eager_cache_salt,
                natural_compaction_on_patch=natural_compaction_on_patch,
                cache_observation_ttl_seconds=cache_observation_ttl_seconds,
                owner_ledger_path=owner_ledger_path,
                profiler=profiler,
                profiler_owned=True,
            )
        except BaseException:
            try:
                if store is not None and not store.closed:
                    store.close()
            finally:
                profiler.close()
            raise

    def _require_open(self) -> None:
        if self._closed or self.store.closed:
            raise NativeStoreClosed("native service is closed")
        self._refresh_native_outbox()

    def _require_daser(self) -> Any:
        if self.daser is None or self.compute_signature is None:
            raise NativeUnsupported(
                "DaseR is not configured for this native service",
                status=7,
                native_code="DASER_NOT_CONFIGURED",
                details={},
            )
        return self.daser

    @contextmanager
    def _external_inference_lease(
        self,
        tenant_id: str,
        doc_id: str,
    ) -> Any:
        """Keep the native handle and one document generation alive for RPC.

        Admission is fenced before ``close`` can start.  Production stores
        additionally hold the native inference lease across the complete
        DaseR/vLLM request; narrow test doubles may omit both lease methods.
        """

        with self._lease_condition:
            if self._closed or self.store.closed:
                raise NativeStoreClosed("native service is closing")
            self._active_external_leases += 1
        begin_inference = getattr(self.store, "begin_inference", None)
        end_inference = getattr(self.store, "end_inference", None)
        lease_id: int | None = None
        try:
            if not callable(begin_inference) and not callable(end_inference):
                yield None
                return
            if not callable(begin_inference) or not callable(end_inference):
                raise NativeUnsupported(
                    "native inference lease API is incomplete",
                    status=7,
                    native_code="INFERENCE_LEASE_API_INCOMPLETE",
                    details={},
                )
            lease = begin_inference(tenant_id, doc_id)
            if not isinstance(lease, Mapping):
                raise NativeConflict(
                    "native inference lease response is malformed",
                    status=2,
                    native_code="INFERENCE_LEASE_MALFORMED",
                    details={},
                )
            raw_lease_id = lease.get("lease_id")
            leased_view = lease.get("view")
            if (
                isinstance(raw_lease_id, bool)
                or not isinstance(raw_lease_id, int)
                or raw_lease_id < 1
                or not isinstance(leased_view, Mapping)
            ):
                raise NativeConflict(
                    "native inference lease response is malformed",
                    status=2,
                    native_code="INFERENCE_LEASE_MALFORMED",
                    details={},
                )
            lease_id = raw_lease_id
            yield dict(leased_view)
        finally:
            end_error: BaseException | None = None
            if lease_id is not None and callable(end_inference):
                try:
                    end_inference(lease_id)
                except BaseException as exc:  # preserve handle safety on failure
                    end_error = exc
            with self._lease_condition:
                self._active_external_leases -= 1
                should_finalize = (
                    self._closed
                    and self._active_external_leases == 0
                    and not self.store.closed
                )
                self._lease_condition.notify_all()
            if should_finalize:
                with self._close_lock:
                    if not self.store.closed:
                        self._store_close_result = self.store.close()
            if end_error is not None:
                raise end_error

    def health(self) -> dict[str, Any]:
        self._require_open()
        daser_health: dict[str, Any] | None = None
        if self.daser is not None:
            try:
                daser_health = {
                    "service": self.daser.health(),
                    "backend": self.daser.backend(),
                    "configured": True,
                }
            except DaseRError as exc:
                daser_health = {
                    "configured": True,
                    "available": False,
                    "error": exc.to_dict(),
                }
        return {
            "service": "RocksKV Native Rebuild",
            "healthy": True,
            "storage": "MODIFIED_ROCKSDB_NATIVE",
            "native_library_path": self.store.native_library_path,
            "native_build_identity": self.store.build_identity,
            "database_id": self.database_id,
            "python_document_authority": False,
            "legacy_fallback": False,
            "rebuild_policy": self.rebuild_policy.upper(),
            "compute_signature": self.compute_signature,
            "eager_cache_namespace": {
                "configured": self.eager_cache_salt is not None,
                "salt_sha256": (
                    None
                    if self.eager_cache_salt is None
                    else hashlib.sha256(self.eager_cache_salt.encode("utf-8")).hexdigest()
                ),
                "plaintext_exported": False,
            },
            "profiling": self.profiler.status(),
            "cache_observation_ttl_seconds": self.cache_observation_ttl_ns / 1_000_000_000,
            "daser_status": daser_health,
            "owner_ledger": {
                **self.owner_ledger.boundary(),
                "reconciliation": copy.deepcopy(self._owner_reconciliation),
                "outbox_reconciliation": copy.deepcopy(
                    self._outbox_reconciliation
                ),
            },
            "capabilities": {
                "put": True,
                "patch": True,
                "patch_multi": True,
                "get_latest": True,
                "get_inference_view": True,
                "cpu_rebase": True,
                "delete": True,
                "physical_compact": True,
                "opportunity_compact": True,
                "three_factor_policy": True,
                "snapshot": True,
                "trace": True,
                "analyze": self.daser is not None,
                "selector_preview": callable(
                    getattr(self.store, "get_projection_bundle", None)
                ),
                "daser": self.daser is not None,
                "request_views": [
                    "ORDERED",
                    "LATEST_BLOCKS",
                    "FOLDED_UPDATES_V2",
                    "FULL_LATEST",
                ],
                "view_maintenance_independent": True,
                "ec4_joint_policy_shadow": True,
                "lazy_default": True,
                "eager_optional": True,
                "persistent_owner_ledger": self.owner_ledger.durable,
                "scoped_owner_gc": self.daser is not None,
            },
        }

    def create(self, tenant_id: str, doc_id: str, text: str, request_id: str) -> dict[str, Any]:
        self._require_open()
        return self.store.put_document(tenant_id, doc_id, text, request_id)

    def get(self, tenant_id: str, doc_id: str, revision: int | None = None) -> dict[str, Any]:
        self._require_open()
        projection_method = getattr(self.store, "get_projection_bundle", None)
        if callable(projection_method):
            bundle = projection_method(tenant_id, doc_id)
            view, _, _, full_source, source = self._projection_material(bundle)
            content_base64 = full_source["content_base64"]
            content = _decode_base64(content_base64, "content_base64")
            # Preserve the established latest-read fields while sourcing both
            # the materialized bytes and Patch count from one native decode and
            # one replay.  Legacy test doubles without the bundle ABI retain
            # the bounded two-call fallback below.
            result = {
                **source,
                "content_base64": content_base64,
                "representation_version": view.get("representation_version"),
                "size_bytes": len(content),
            }
        else:
            result = self.store.get_latest(tenant_id, doc_id)
            content = _decode_base64(result.get("content_base64"), "content_base64")
            view = self.store.get_inference_view(tenant_id, doc_id)
        if revision is not None and result.get("revision") != revision:
            raise NativeUnsupported(
                "the first native API exposes latest Get only",
                status=7,
                native_code="HISTORICAL_READ_UNSUPPORTED",
                details={"requested_revision": revision},
            )
        enriched = dict(result)
        with suppress(NativeUnsupported):
            enriched["content_utf8"] = _utf8(content, "content_base64")
        enriched["content_bytes"] = content
        enriched["active_update_count"] = len(view.get("ordered_patches", []))
        return enriched

    def history(self, tenant_id: str, doc_id: str) -> dict[str, Any]:
        """Expose the exact retained native representation, not invented history."""

        self._require_open()
        view = self.store.get_inference_view(tenant_id, doc_id)
        return {
            "schema": "revkv.native.retained-history.v1",
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "document_epoch": view["document_epoch"],
            "generation": view["generation"],
            "base_revision": view["base_revision"],
            "revision": view["revision"],
            "updates": list(view.get("ordered_patches", [])),
            "historical_full_reads_supported": False,
        }

    def inference_view(self, tenant_id: str, doc_id: str) -> dict[str, Any]:
        self._require_open()
        return self.store.get_inference_view(tenant_id, doc_id)

    @staticmethod
    def _replay_sha256(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8", errors="strict")).hexdigest()

    def _patch_replay_result(
        self,
        tenant_id: str,
        doc_id: str,
        document_epoch: int,
        request_id: str,
        *,
        expected_revision: int,
        expected_epoch_constraint: int | None,
        expected_generation: int | None,
        expected_content_sha256: str | None,
        coordinate_system: str | tuple[str, ...],
        request_start: int | None,
        request_end: int | None,
        replacement_text: str | None,
        expected_old: str | None,
        check_patch_payload: bool,
        result_content_sha256: str | None = None,
        patch_payload_sha256: str | None = None,
    ) -> dict[str, Any] | None:
        replay = self.store.mutation_replay(
            tenant_id, doc_id, document_epoch, request_id
        )
        if replay.get("found") is False:
            return None
        source = replay.get("source")
        target = replay.get("target")
        patch = replay.get("patch")
        mismatches: list[str] = []
        if replay.get("operation") != "patch":
            mismatches.append("operation")
        if not isinstance(source, Mapping) or not isinstance(target, Mapping):
            mismatches.append("identity")
        else:
            if (
                source.get("document_epoch") != document_epoch
                or source.get("revision") != expected_revision
            ):
                mismatches.append("source_revision")
            if (
                expected_generation is not None
                and source.get("generation") != expected_generation
            ):
                mismatches.append("source_generation")
            if (
                expected_content_sha256 is not None
                and source.get("sha256") != expected_content_sha256
            ):
                mismatches.append("source_sha256")
            if target.get("deleted") is not False:
                mismatches.append("deleted_target")
        if not isinstance(patch, Mapping):
            mismatches.append("patch")
        else:
            allowed_coordinates = (
                (coordinate_system,)
                if isinstance(coordinate_system, str)
                else coordinate_system
            )
            if patch.get("coordinate_system") not in allowed_coordinates:
                mismatches.append("coordinate_system")
            if patch.get("expected_epoch") != expected_epoch_constraint:
                mismatches.append("expected_epoch")
            if patch.get("expected_generation") != expected_generation:
                mismatches.append("expected_generation")
            if patch.get("expected_content_sha256") != expected_content_sha256:
                mismatches.append("expected_content_sha256")
            if request_start is not None and patch.get("start") != request_start:
                mismatches.append("request_start")
            if request_end is not None and patch.get("end") != request_end:
                mismatches.append("request_end")
            if check_patch_payload:
                assert replacement_text is not None
                if patch.get("replacement_sha256") != self._replay_sha256(
                    replacement_text
                ):
                    mismatches.append("replacement")
                expected_old_sha256 = (
                    None
                    if expected_old is None
                    else self._replay_sha256(expected_old)
                )
                if patch.get("expected_old_sha256") != expected_old_sha256:
                    mismatches.append("expected_old")
            if (
                patch_payload_sha256 is not None
                and patch.get("replacement_sha256") != patch_payload_sha256
            ):
                mismatches.append("patch_payload")
            if patch.get("result_sha256") != result_content_sha256:
                mismatches.append("result_sha256")
        if mismatches:
            raise NativeConflict(
                "request_id is already bound to a different mutation payload",
                status=2,
                native_code="MUTATION_IDEMPOTENCY_CONFLICT",
                details={
                    "document_epoch": document_epoch,
                    "request_id": request_id,
                    "mismatches": mismatches,
                },
            )
        assert isinstance(target, Mapping)
        return {
            "doc_id": doc_id,
            "document_epoch": int(target["document_epoch"]),
            "generation": int(target["generation"]),
            "idempotent_replay": True,
            "operation": "patch",
            "revision": int(target["revision"]),
            "sha256": str(target["sha256"]),
            "tenant_id": tenant_id,
        }

    @profiled("service.patch")
    def patch(
        self,
        tenant_id: str,
        doc_id: str,
        expected_revision: int,
        request_id: str,
        replacement_text: str,
        *,
        start_byte: int | None = None,
        end_byte: int | None = None,
        start_char: int | None = None,
        end_char: int | None = None,
        expected_old: str | None = None,
        expected_content_sha256: str | None = None,
        expected_epoch: int,
        expected_generation: int | None = None,
        semantic_risk: str = "UNKNOWN",
        _request_coordinate_system: str | None = None,
        _request_start: int | None = None,
        _request_end: int | None = None,
        _result_content_sha256: str | None = None,
    ) -> dict[str, Any]:
        self._require_open()
        byte_pair = start_byte is not None or end_byte is not None
        char_pair = start_char is not None or end_char is not None
        if byte_pair == char_pair:
            raise TypeError("exactly one byte or character coordinate pair is required")
        if byte_pair:
            if start_byte is None or end_byte is None:
                raise TypeError("start_byte and end_byte must be supplied together")
            start, end = start_byte, end_byte
            coordinate_system = "byte"
            raw_start, raw_end = start_byte, end_byte
        else:
            if start_char is None or end_char is None:
                raise TypeError("start_char and end_char must be supplied together")
            coordinate_system = "char"
            raw_start, raw_end = start_char, end_char
        if _request_coordinate_system is not None:
            coordinate_system = _request_coordinate_system
            raw_start, raw_end = _request_start, _request_end
        replay_result = self._patch_replay_result(
            tenant_id,
            doc_id,
            expected_epoch,
            request_id,
            expected_revision=expected_revision,
            expected_epoch_constraint=expected_epoch,
            expected_generation=expected_generation,
            expected_content_sha256=expected_content_sha256,
            coordinate_system=coordinate_system,
            request_start=raw_start,
            request_end=raw_end,
            replacement_text=replacement_text,
            expected_old=expected_old,
            check_patch_payload=True,
            result_content_sha256=_result_content_sha256,
        )
        if replay_result is not None:
            return replay_result
        if char_pair:
            latest = self.store.get_latest(tenant_id, doc_id)
            if int(latest["revision"]) != expected_revision:
                replay_result = self._patch_replay_result(
                    tenant_id,
                    doc_id,
                    expected_epoch,
                    request_id,
                    expected_revision=expected_revision,
                    expected_epoch_constraint=expected_epoch,
                    expected_generation=expected_generation,
                    expected_content_sha256=expected_content_sha256,
                    coordinate_system=coordinate_system,
                    request_start=raw_start,
                    request_end=raw_end,
                    replacement_text=replacement_text,
                    expected_old=expected_old,
                    check_patch_payload=True,
                    result_content_sha256=_result_content_sha256,
                )
                if replay_result is not None:
                    return replay_result
                raise NativeConflict(
                    "character coordinates were based on a stale revision",
                    status=2,
                    native_code="REVISION_CONFLICT",
                    details={
                        "expected_revision": expected_revision,
                        "current_revision": int(latest["revision"]),
                    },
                )
            current = _utf8(
                _decode_base64(latest["content_base64"], "content_base64"),
                "content_base64",
            )
            if not 0 <= start_char <= end_char <= len(current):
                raise TypeError("character patch range is outside the document")
            start = len(current[:start_char].encode("utf-8"))
            end = len(current[:end_char].encode("utf-8"))
        before_view = (
            self.store.get_inference_view(tenant_id, doc_id)
            if self.daser is not None or self.natural_compaction_on_patch
            else None
        )
        natural_compaction_decision: dict[str, Any] | None = None
        arm_natural_rebase = False
        if self.natural_compaction_on_patch:
            assert before_view is not None
            natural_compaction_decision = self.maintenance_decision(
                tenant_id,
                doc_id,
                semantic_risk=semantic_risk,
                compaction_opportunity=True,
                _view=before_view,
                _projected_patch_count_delta=1,
                _projected_patch_bytes_delta=(
                    len(replacement_text.encode("utf-8")) + max(0, end - start)
                ),
                _allow_remote_status=False,
            )
            arm_natural_rebase = (
                natural_compaction_decision["decision"] == "REBASE"
            )
        full_identity: CacheTaskIdentity | None = None
        latest_blocks_identity: CacheTaskIdentity | None = None
        folded_identity: CacheTaskIdentity | None = None
        revision_bound_prepared: list[CacheTaskIdentity] = []
        if before_view is not None and self.daser is not None:
            recorded = self._recorded_owner_identities(
                before_view, ("FULL", "LATEST_BLOCKS", "FOLDED")
            )
            full_identity = recorded.get("FULL")
            latest_blocks_identity = recorded.get("LATEST_BLOCKS")
            folded_identity = recorded.get("FOLDED")
            for representation, recorded_identity in recorded.items():
                self._prepare_owner_retirement(
                    before_view,
                    recorded_identity,
                    representation,
                    reason="DOCUMENT_REVISION_PUBLICATION_PREPARED",
                )
                revision_bound_prepared.append(recorded_identity)
        try:
            with self.profiler.span("native.patch_document"):
                result = self.store.patch_document(
                    tenant_id,
                    doc_id,
                    expected_revision,
                    start,
                    end,
                    replacement_text,
                    request_id,
                    expected_old=expected_old,
                    expected_content_sha256=expected_content_sha256,
                    expected_epoch=expected_epoch,
                    expected_generation=expected_generation,
                    arm_natural_rebase_after_patch=arm_natural_rebase,
                    request_coordinate_system=coordinate_system,
                    request_start=raw_start,
                    request_end=raw_end,
                    result_content_sha256=_result_content_sha256,
                )
        except Exception:
            if revision_bound_prepared:
                self._resolve_owner_retirement_intents(
                    revision_bound_prepared,
                    committed_reason="DOCUMENT_REVISION_SUPERSEDED_AFTER_ERROR",
                    abort_reason="PATCH_PUBLICATION_FAILED_OWNER_STILL_CURRENT",
                )
            raise
        if natural_compaction_decision is not None:
            result = dict(result)
            result["natural_compaction_policy"] = natural_compaction_decision
            result["natural_rebase_armed"] = bool(
                arm_natural_rebase and not result.get("idempotent_replay", False)
            )
        if (
            revision_bound_prepared
            and before_view is not None
            and int(result["revision"]) != int(before_view["revision"])
        ):
            enriched = dict(result)
            resolution = self._resolve_owner_retirement_intents(
                revision_bound_prepared,
                committed_reason="DOCUMENT_REVISION_SUPERSEDED",
                abort_reason="PATCH_RESULT_DID_NOT_SUPERSEDE_FULL_OWNER",
            )
            if full_identity is not None:
                enriched["owner_intent_resolution"] = resolution[full_identity]
            enriched["owner_intent_resolutions"] = {
                owner.key: outcome for owner, outcome in resolution.items()
            }
            if resolution.get(full_identity) == "COMMITTED_STALE":
                enriched["full_cache_retirement"] = (
                    self._defer_committed_owner_retirement(
                        full_identity,
                        reason="DOCUMENT_REVISION_SUPERSEDED",
                    )
                )
            if (
                latest_blocks_identity is not None
                and resolution.get(latest_blocks_identity) == "COMMITTED_STALE"
            ):
                enriched["latest_blocks_cache_retirement"] = (
                    self._defer_committed_owner_retirement(
                        latest_blocks_identity,
                        reason="DOCUMENT_REVISION_SUPERSEDED",
                    )
                )
            if (
                folded_identity is not None
                and resolution.get(folded_identity) == "COMMITTED_STALE"
            ):
                enriched["folded_cache_retirement"] = (
                    self._defer_committed_owner_retirement(
                        folded_identity,
                        reason="DOCUMENT_REVISION_SUPERSEDED",
                    )
                )
            if any(
                enriched.get(field) is not None
                for field in (
                    "full_cache_retirement",
                    "latest_blocks_cache_retirement",
                    "folded_cache_retirement",
                )
            ):
                enriched["retirement_settlement"] = (
                    "BACKGROUND_AFTER_DURABLE_COMMITTED_OWNER_FENCE"
                )
            return enriched
        if revision_bound_prepared:
            resolution = self._resolve_owner_retirement_intents(
                revision_bound_prepared,
                committed_reason="DOCUMENT_REVISION_SUPERSEDED",
                abort_reason="PATCH_IDEMPOTENT_OWNER_STILL_CURRENT",
            )
            if isinstance(result, dict):
                result = dict(result)
                if full_identity is not None:
                    result["owner_intent_resolution"] = resolution[full_identity]
                result["owner_intent_resolutions"] = {
                    owner.key: outcome for owner, outcome in resolution.items()
                }
        return result

    @profiled("service.patch_multi")
    def patch_multi(
        self,
        tenant_id: str,
        doc_id: str,
        expected_revision: int,
        request_id: str,
        hunks: list[Mapping[str, Any]],
        *,
        expected_content_sha256: str,
        expected_epoch: int,
        result_content_sha256: str,
        expected_generation: int | None = None,
        semantic_risk: str = "UNKNOWN",
        edit_plan_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Publish all source-snapshot hunks as one native revision."""

        self._require_open()
        encoded_hunks = encode_compound_hunks(hunks)
        payload_sha256 = hashlib.sha256(encoded_hunks).hexdigest()
        replay_result = self._patch_replay_result(
            tenant_id,
            doc_id,
            expected_epoch,
            request_id,
            expected_revision=expected_revision,
            expected_epoch_constraint=expected_epoch,
            expected_generation=expected_generation,
            expected_content_sha256=expected_content_sha256,
            coordinate_system="compound-document",
            request_start=0,
            request_end=0,
            replacement_text=None,
            expected_old=None,
            check_patch_payload=False,
            result_content_sha256=result_content_sha256,
            patch_payload_sha256=payload_sha256,
        )
        if replay_result is not None:
            replay_result = dict(replay_result)
            replay_result.update(
                compound_revision=True,
                hunk_count=len(hunks),
                edit_plan_sha256=edit_plan_sha256,
            )
            return replay_result
        before_view = (
            self.store.get_inference_view(tenant_id, doc_id)
            if self.daser is not None or self.natural_compaction_on_patch
            else None
        )
        patch_bytes = sum(
            len(str(hunk["expected_old"]).encode("utf-8"))
            + len(str(hunk["replacement"]).encode("utf-8"))
            for hunk in hunks
        )
        natural_compaction_decision: dict[str, Any] | None = None
        arm_natural_rebase = False
        if self.natural_compaction_on_patch:
            assert before_view is not None
            natural_compaction_decision = self.maintenance_decision(
                tenant_id,
                doc_id,
                semantic_risk=semantic_risk,
                compaction_opportunity=True,
                _view=before_view,
                _projected_patch_count_delta=1,
                _projected_patch_bytes_delta=patch_bytes,
                _allow_remote_status=False,
            )
            arm_natural_rebase = (
                natural_compaction_decision["decision"] == "REBASE"
            )

        prepared: list[CacheTaskIdentity] = []
        full_identity: CacheTaskIdentity | None = None
        revision_bound: list[tuple[str, CacheTaskIdentity]] = []
        if before_view is not None and self.daser is not None:
            recorded = self._recorded_owner_identities(
                before_view, ("FULL", "LATEST_BLOCKS", "FOLDED")
            )
            full_identity = recorded.get("FULL")
            revision_bound.extend(recorded.items())
            for representation, identity in revision_bound:
                self._prepare_owner_retirement(
                    before_view,
                    identity,
                    representation,
                    reason="DOCUMENT_REVISION_PUBLICATION_PREPARED",
                )
                prepared.append(identity)
        try:
            with self.profiler.span("native.patch_multi_publish", {"hunks": len(hunks)}):
                result = self.store.patch_document_multi(
                    tenant_id,
                    doc_id,
                    expected_revision,
                    hunks,
                    request_id,
                    expected_epoch=expected_epoch,
                    expected_content_sha256=expected_content_sha256,
                    result_content_sha256=result_content_sha256,
                    expected_generation=expected_generation,
                    arm_natural_rebase_after_patch=arm_natural_rebase,
                )
        except Exception:
            if prepared:
                self._resolve_owner_retirement_intents(
                    prepared,
                    committed_reason="DOCUMENT_REVISION_SUPERSEDED_AFTER_ERROR",
                    abort_reason="PATCH_PUBLICATION_FAILED_OWNER_STILL_CURRENT",
                )
            raise
        enriched = dict(result)
        enriched.update(
            compound_revision=True,
            hunk_count=len(hunks),
            edit_plan_sha256=edit_plan_sha256,
            compound_payload_sha256=payload_sha256,
        )
        if natural_compaction_decision is not None:
            enriched["natural_compaction_policy"] = natural_compaction_decision
            enriched["natural_rebase_armed"] = bool(
                arm_natural_rebase and not result.get("idempotent_replay", False)
            )
        if prepared and before_view is not None:
            changed = int(result["revision"]) != int(before_view["revision"])
            resolution = self._resolve_owner_retirement_intents(
                prepared,
                committed_reason="DOCUMENT_REVISION_SUPERSEDED",
                abort_reason=(
                    "PATCH_RESULT_DID_NOT_SUPERSEDE_REVISION_OWNER"
                    if changed
                    else "PATCH_IDEMPOTENT_OWNER_STILL_CURRENT"
                ),
            )
            enriched["owner_intent_resolutions"] = {
                owner.key: outcome for owner, outcome in resolution.items()
            }
            if full_identity is not None:
                enriched["owner_intent_resolution"] = resolution[full_identity]
            if changed:
                retirements: dict[str, Any] = {}
                for representation, identity in revision_bound:
                    if resolution.get(identity) == "COMMITTED_STALE":
                        retirements[representation] = (
                            self._defer_committed_owner_retirement(
                                identity, reason="DOCUMENT_REVISION_SUPERSEDED"
                            )
                        )
                if retirements:
                    enriched["revision_bound_cache_retirements"] = retirements
                    enriched["retirement_settlement"] = (
                        "BACKGROUND_AFTER_DURABLE_COMMITTED_OWNER_FENCE"
                    )
        return enriched

    @staticmethod
    def _preview(current: str, proposed: str) -> tuple[int, int, str, str]:
        prefix = 0
        shared = min(len(current), len(proposed))
        while prefix < shared and current[prefix] == proposed[prefix]:
            prefix += 1
        suffix = 0
        remaining_current = len(current) - prefix
        remaining_proposed = len(proposed) - prefix
        while (
            suffix < remaining_current
            and suffix < remaining_proposed
            and current[len(current) - suffix - 1] == proposed[len(proposed) - suffix - 1]
        ):
            suffix += 1
        old_end_char = len(current) - suffix
        new_end_char = len(proposed) - suffix
        start_byte = len(current[:prefix].encode("utf-8"))
        end_byte = len(current[:old_end_char].encode("utf-8"))
        return start_byte, end_byte, current[prefix:old_end_char], proposed[prefix:new_end_char]

    def preview_document_edit(
        self,
        tenant_id: str,
        doc_id: str,
        expected_revision: int,
        expected_content_sha256: str,
        proposed_text: str,
        *,
        expected_epoch: int,
        expected_generation: int | None = None,
        semantic_risk: str = "UNKNOWN",
    ) -> dict[str, Any]:
        latest, _, plan = self._verified_edit_plan(
            tenant_id=tenant_id,
            doc_id=doc_id,
            expected_revision=expected_revision,
            expected_content_sha256=expected_content_sha256,
            proposed_text=proposed_text,
            expected_epoch=expected_epoch,
            expected_generation=expected_generation,
        )
        public_plan = public_edit_plan(plan)
        response: dict[str, Any] = {
            "schema": "rockskv.native.edit-preview.v2",
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "expected_epoch": expected_epoch,
            "expected_revision": expected_revision,
            "expected_generation": expected_generation,
            "expected_content_sha256": expected_content_sha256,
            "semantic_risk": semantic_risk,
            "edit_plan": public_plan,
            "no_change": not bool(plan["changed"]),
            "authority": "MODIFIED_ROCKSDB_NATIVE",
        }
        # Preserve the v1 flat fields for older CLI/Web clients only when the
        # exact operation is representable as one span.  The V2 plan remains
        # authoritative and multi-hunk callers never infer missing hunks from
        # these compatibility fields.
        native_hunks = plan.get("_native_hunks")
        if isinstance(native_hunks, list) and len(native_hunks) == 1:
            hunk = native_hunks[0]
            response.update(
                start_byte=hunk["start_byte"],
                end_byte=hunk["end_byte"],
                expected_old=hunk["expected_old"],
                replacement_text=hunk["replacement"],
            )
        elif plan.get("native_multi_supported") is False and plan.get("changed"):
            current = _utf8(latest["content_bytes"], "content_bytes")
            start, end, removed, replacement = self._preview(current, proposed_text)
            response.update(
                start_byte=start,
                end_byte=end,
                expected_old=removed,
                replacement_text=replacement,
            )
        return response

    def _verified_edit_plan(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        expected_revision: int,
        expected_content_sha256: str,
        proposed_text: str,
        expected_epoch: int,
        expected_generation: int | None,
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        latest = self.get(tenant_id, doc_id)
        if (
            latest["document_epoch"] != expected_epoch
            or latest["revision"] != expected_revision
            or latest["sha256"] != expected_content_sha256
            or (
                expected_generation is not None
                and latest["generation"] != expected_generation
            )
        ):
            raise NativeConflict(
                "edit preview source identity is stale",
                status=2,
                native_code="REVISION_CONFLICT",
                details={"latest": latest},
            )
        current = _utf8(latest["content_bytes"], "content_bytes")
        plan = build_multi_hunk_edit_plan(
            current,
            proposed_text,
            max_content_bytes=self._MAX_DOCUMENT_BYTES,
            max_replacement_bytes=self._MAX_COMPOUND_REPLACEMENT_BYTES,
        )
        if not plan["cost"]["content_within_limit"]:
            raise NativeInvalidArgument(
                "edited document exceeds the native content limit",
                status=1,
                native_code="DOCUMENT_TOO_LARGE",
                details={"cost": plan["cost"]},
            )
        return latest, current, plan

    def save_document(self, request_id: str, **values: Any) -> dict[str, Any]:
        self._require_open()
        result_sha256 = self._replay_sha256(values["proposed_text"])
        replay_result = self._patch_replay_result(
            values["tenant_id"],
            values["doc_id"],
            values["expected_epoch"],
            request_id,
            expected_revision=values["expected_revision"],
            expected_epoch_constraint=values["expected_epoch"],
            expected_generation=values.get("expected_generation"),
            expected_content_sha256=values["expected_content_sha256"],
            coordinate_system=("document", "compound-document"),
            request_start=None,
            request_end=None,
            replacement_text=None,
            expected_old=None,
            check_patch_payload=False,
            result_content_sha256=result_sha256,
        )
        if replay_result is not None:
            return replay_result
        try:
            _, current, plan = self._verified_edit_plan(
                tenant_id=values["tenant_id"],
                doc_id=values["doc_id"],
                expected_revision=values["expected_revision"],
                expected_content_sha256=values["expected_content_sha256"],
                proposed_text=values["proposed_text"],
                expected_epoch=values["expected_epoch"],
                expected_generation=values.get("expected_generation"),
            )
        except NativeConflict:
            replay_result = self._patch_replay_result(
                values["tenant_id"],
                values["doc_id"],
                values["expected_epoch"],
                request_id,
                expected_revision=values["expected_revision"],
                expected_epoch_constraint=values["expected_epoch"],
                expected_generation=values.get("expected_generation"),
                expected_content_sha256=values["expected_content_sha256"],
                coordinate_system=("document", "compound-document"),
                request_start=None,
                request_end=None,
                replacement_text=None,
                expected_old=None,
                check_patch_payload=False,
                result_content_sha256=result_sha256,
            )
            if replay_result is not None:
                return replay_result
            raise
        if not plan["changed"]:
            raise NativeInvalidArgument(
                "save_document requires a content mutation",
                status=1,
                native_code="NO_CHANGE_MUTATION",
                details={
                    "document_epoch": values["expected_epoch"],
                    "request_id": request_id,
                },
            )
        native_hunks = plan.get("_native_hunks")
        if (
            plan.get("save_mode") == EDIT_SAVE_MODE_V2
            and isinstance(native_hunks, list)
            and native_hunks
        ):
            return self.patch_multi(
                values["tenant_id"],
                values["doc_id"],
                values["expected_revision"],
                request_id,
                native_hunks,
                expected_content_sha256=values["expected_content_sha256"],
                expected_epoch=values["expected_epoch"],
                expected_generation=values.get("expected_generation"),
                semantic_risk=values.get("semantic_risk", "UNKNOWN"),
                result_content_sha256=result_sha256,
                edit_plan_sha256=plan["canonical_plan_sha256"],
            )
        start, end, removed, replacement = self._preview(
            current, values["proposed_text"]
        )
        return self.patch(
            values["tenant_id"],
            values["doc_id"],
            values["expected_revision"],
            request_id,
            replacement,
            start_byte=start,
            end_byte=end,
            expected_old=removed,
            expected_content_sha256=values["expected_content_sha256"],
            expected_epoch=values["expected_epoch"],
            expected_generation=values.get("expected_generation"),
            semantic_risk=values.get("semantic_risk", "UNKNOWN"),
            _request_coordinate_system="document",
            _result_content_sha256=result_sha256,
        )

    def rebase(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        **expectations: Any,
    ) -> dict[str, Any]:
        """Compatibility entry point using the lifecycle-safe CPU publication path."""

        return self._cpu_rebase(
            tenant_id,
            doc_id,
            request_id,
            expectations=dict(expectations),
        )

    def _cache_artifact_identity(
        self, view: Mapping[str, Any], representation: str
    ) -> str:
        if self.compute_signature is None:
            raise NativeUnsupported(
                "DaseR compute signature is not configured",
                status=7,
                native_code="DASER_NOT_CONFIGURED",
                details={},
            )
        artifact = _document_key(
            self.database_id,
            str(view["tenant_id"]),
            str(view["doc_id"]),
        )
        if representation == "FULL":
            artifact += (
                f":full:r{int(view['revision'])}:{str(view['sha256'])}"
            )
        elif representation == "LATEST_BLOCKS":
            # The immutable generation Base can still share a real token LCP,
            # but the overlay suffix is revision-bound and has its own
            # renderer contract.  Never alias it to the growing DELTA owner.
            artifact += (
                ":latest-blocks:"
                f"{NativeRevKVService._LATEST_BLOCKS_RENDERER_VERSION}:"
                f"r{int(view['revision'])}:"
                f"{str(view['sha256'])}"
            )
        elif representation == "FOLDED":
            artifact += (
                ":folded-updates-v2:"
                f"{NativeRevKVService._FOLDED_V2_RENDERER_VERSION}:"
                f"r{int(view['revision'])}:"
                f"{str(view['sha256'])}"
            )
        elif representation == self._FOLDED_STABLE_BASE_REPRESENTATION:
            # This generation-scoped owner never selects a business revision.
            # DaseR attaches it only to exact rolling keys ending before the
            # immutable Base/dynamic Folded-overlay boundary.
            artifact += (
                ":stable-base:folded-updates-v2:"
                f"{NativeRevKVService._FOLDED_V2_RENDERER_VERSION}"
            )
        elif representation != "DELTA":
            raise TypeError(
                "representation must be DELTA, LATEST_BLOCKS, FOLDED, "
                "STABLE_BASE_FOLDED, or FULL"
            )
        return artifact

    def _cache_records_for_artifact(
        self,
        view: Mapping[str, Any],
        representation: str,
        *,
        records: list[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        artifact = self._cache_artifact_identity(view, representation)
        assert self.compute_signature is not None
        epoch = int(view["document_epoch"])
        generation = int(view["generation"])
        matched: list[dict[str, Any]] = []
        source_records = records
        if source_records is None:
            source_records = self.owner_ledger.artifact_records(
                [self._owner_artifact_scope(view, representation)])[0]
        for record in source_records:
            if record.get("representation") != representation:
                continue
            identity = self._ledger_identity(record)
            if (
                identity.artifact_identity == artifact
                and identity.epoch == epoch
                and identity.generation == generation
                and identity.compute_signature == self.compute_signature
            ):
                matched.append(dict(record))
        return matched

    def _owner_artifact_scope(self, view: Mapping[str, Any], representation: str) -> dict[str, Any]:
        assert self.compute_signature is not None
        return self.owner_ledger.artifact_scope(
            tenant_id=str(view["tenant_id"]), doc_id=str(view["doc_id"]),
            representation=representation,
            artifact_identity=self._cache_artifact_identity(view, representation),
            epoch=int(view["document_epoch"]), generation=int(view["generation"]),
            compute_signature=self.compute_signature)

    def _identity_for_representation(
        self,
        view: Mapping[str, Any],
        representation: str,
        *,
        records: list[Mapping[str, Any]] | None = None,
    ) -> CacheTaskIdentity:
        artifact = self._cache_artifact_identity(view, representation)
        assert self.compute_signature is not None
        existing = (
            self.owner_ledger.artifact_records(
                [self._owner_artifact_scope(view, representation)], latest_only=True)[0]
            if records is None else self._cache_records_for_artifact(view, representation, records=records)
        )
        if existing:
            return max(
                (self._ledger_identity(record) for record in existing),
                key=lambda identity: (identity.cache_incarnation, identity.key),
            )
        return CacheTaskIdentity(
            key=artifact,
            epoch=int(view["document_epoch"]),
            generation=int(view["generation"]),
            compute_signature=self.compute_signature,
        )

    def _cache_identity(self, view: Mapping[str, Any]) -> CacheTaskIdentity:
        return self._identity_for_representation(view, "DELTA")

    def _full_cache_identity(self, view: Mapping[str, Any]) -> CacheTaskIdentity:
        """Isolate the FULL baseline from the stable-Base owner chain.

        A materialized current document is not the same exact token prefix as
        the generation's stable Base.  Reusing the DELTA owner would therefore
        either make DaseR reject a divergent chain or, worse, conflate two
        representations.  The revision and content hash make the baseline
        owner explicit and independently reclaimable.
        """

        return self._identity_for_representation(view, "FULL")

    def _latest_blocks_cache_identity(
        self, view: Mapping[str, Any]
    ) -> CacheTaskIdentity:
        """Return the revision-bound owner for the deterministic overlay."""

        return self._identity_for_representation(view, "LATEST_BLOCKS")

    def _folded_v2_cache_identity(
        self, view: Mapping[str, Any]
    ) -> CacheTaskIdentity:
        return self._identity_for_representation(view, "FOLDED")

    def _folded_stable_base_identity(
        self, view: Mapping[str, Any]
    ) -> CacheTaskIdentity:
        """Return the generation-scoped physical-reference owner for Folded."""

        return self._identity_for_representation(
            view, self._FOLDED_STABLE_BASE_REPRESENTATION
        )

    def _recorded_latest_blocks_identity(
        self,
        view: Mapping[str, Any],
        *,
        records: list[Mapping[str, Any]] | None = None,
    ) -> CacheTaskIdentity | None:
        """Avoid inventing a remote overlay owner solely to retire it."""

        existing = self._cache_records_for_artifact(
            view, "LATEST_BLOCKS", records=records
        )
        return (
            max(
                (self._ledger_identity(record) for record in existing),
                key=lambda identity: (identity.cache_incarnation, identity.key),
            )
            if existing
            else None
        )

    def _recorded_folded_v2_identity(
        self,
        view: Mapping[str, Any],
        *,
        records: list[Mapping[str, Any]] | None = None,
    ) -> CacheTaskIdentity | None:
        existing = self._cache_records_for_artifact(
            view, "FOLDED", records=records
        )
        return (
            max(
                (self._ledger_identity(record) for record in existing),
                key=lambda identity: (identity.cache_incarnation, identity.key),
            )
            if existing
            else None
        )

    @profiled("service.recorded_owner_identities")
    def _recorded_owner_identities(
        self,
        view: Mapping[str, Any],
        representations: Sequence[str],
    ) -> dict[str, CacheTaskIdentity]:
        """Read the ledger once and return only owners that actually existed.

        Every cache-producing request durably observes its exact owner while
        holding the native generation lease, before DaseR can accept a store.
        Therefore an absent ledger record cannot have a legitimate late store
        to fence.  Inventing such an owner during Patch/Rebase used to write a
        PREPARE row and perform remote retire/drain/release for an object that
        had never been cacheable.  Besides latency, that obscured the product
        lifecycle audit with synthetic zero-token owners.
        """

        # One snapshot for all requested representations, including RELEASED
        # high water. An index miss is authoritative only after qualification;
        # the ledger owns the old-binary/unqualified full-read fallback.
        groups = self.owner_ledger.artifact_records(
            [self._owner_artifact_scope(view, representation) for representation in representations],
            latest_only=True,
        )
        result: dict[str, CacheTaskIdentity] = {}
        for representation, existing in zip(representations, groups, strict=True):
            if existing:
                result[representation] = max(
                    (self._ledger_identity(record) for record in existing),
                    key=lambda identity: (
                        identity.cache_incarnation,
                        identity.key,
                    ),
                )
        return result

    @staticmethod
    def _ledger_identity(record: Mapping[str, Any]) -> CacheTaskIdentity:
        owner = record["owner"]
        return CacheTaskIdentity(
            key=str(owner["key"]),
            epoch=int(owner["epoch"]),
            generation=int(owner["generation"]),
            compute_signature=str(owner["compute_signature"]),
            cache_incarnation=int(
                owner.get(
                    "cache_incarnation",
                    record.get("cache_incarnation", 1),
                )
            ),
        )

    def _owner_record(
        self, identity: CacheTaskIdentity
    ) -> dict[str, Any] | None:
        return self.owner_ledger.record(identity)

    @classmethod
    def _cache_supersession_requested(cls, record: Mapping[str, Any]) -> bool:
        return bool(record.get("retirement_requested")) and str(
            record.get("retirement_reason") or ""
        ).startswith(cls._CACHE_SUPERSESSION_REASON)

    @staticmethod
    def _cache_identity_metadata(identity: CacheTaskIdentity) -> dict[str, Any]:
        return {
            "owner": identity.to_owner(),
            "artifact_identity": identity.artifact_identity,
            "cache_incarnation": identity.cache_incarnation,
        }

    def _advance_cache_incarnation(
        self,
        view: Mapping[str, Any],
        identity: CacheTaskIdentity,
        representation: str,
        *,
        trigger: str,
    ) -> tuple[CacheTaskIdentity, dict[str, Any]]:
        """Fence one physical cache owner without changing business identity."""

        current = self.store.get_inference_view(
            str(view["tenant_id"]), str(view["doc_id"])
        )
        if self._analysis_identity(current) != self._analysis_identity(view):
            raise NativeConflict(
                "document changed while advancing cache incarnation",
                status=2,
                native_code="CACHE_REINCARNATION_SOURCE_CHANGED",
                details={
                    "source_identity": list(self._analysis_identity(view)),
                    "current_identity": list(self._analysis_identity(current)),
                },
            )
        record = self._owner_record(identity)
        if (
            record is not None
            and bool(record.get("retirement_requested"))
            and not self._cache_supersession_requested(record)
        ):
            raise NativeUnsupported(
                "a business-retirement intent cannot be revived as cache loss",
                status=7,
                native_code="CACHE_REBUILD_BLOCKED_BY_BUSINESS_RETIREMENT",
                details={
                    "owner": identity.to_owner(),
                    "retirement_reason": record.get("retirement_reason"),
                },
            )
        if record is None:
            self._track_owner(view, identity, representation)
        reason = f"{self._CACHE_SUPERSESSION_REASON}:{trigger}"
        self.owner_ledger.request_retirement(identity, reason=reason)

        # The successor is deterministic, so concurrent rebuild callers that
        # observed the same old owner converge on one physical incarnation.
        next_incarnation = identity.cache_incarnation + 1
        replacement = identity.with_cache_incarnation(next_incarnation)
        self._track_owner(view, replacement, representation)
        invalidated = self.tasks.invalidate(identity)
        stale = self.tasks.cancel_stale(replacement)
        retirement = (
            self._retire_owner_if_present(identity, reason=reason)
            if self.daser is not None
            else None
        )
        return replacement, {
            "schema": "revkv.native.cache-incarnation-transition.v1",
            "trigger": trigger,
            "business_identity": {
                "document_epoch": int(view["document_epoch"]),
                "generation": int(view["generation"]),
                "revision": int(view["revision"]),
                "sha256": str(view["sha256"]),
            },
            "superseded": self._cache_identity_metadata(identity),
            "replacement": self._cache_identity_metadata(replacement),
            "invalidated_task": invalidated,
            "stale_tasks": stale,
            "retirement": retirement,
        }

    @profiled("service.ensure_cache_identity_for_build")
    def _ensure_cache_identity_for_build(
        self,
        view: Mapping[str, Any],
        representation: str,
        *,
        force_rebuild: bool,
    ) -> tuple[
        CacheTaskIdentity,
        dict[str, Any] | None,
        dict[str, Any] | None,
        dict[str, Any] | None,
    ]:
        """Return a reusable physical owner or durably allocate its successor."""

        assert self.daser is not None
        identity = self._identity_for_representation(view, representation)
        record = self._owner_record(identity)
        if record is None:
            self._track_owner(view, identity, representation)
            return identity, None, None, None

        local_task = self.tasks.status(identity)
        local_live = isinstance(local_task, Mapping) and local_task.get("state") in {
            "PENDING",
            "RUNNING",
        }
        remote: dict[str, Any] | None = None
        remote_error: dict[str, Any] | None = None
        trigger: str | None = None
        if force_rebuild:
            trigger = "FORCE_REBUILD"
        elif self._cache_supersession_requested(record):
            trigger = "RECOVER_PENDING_SUPERSESSION"
        elif bool(record.get("retirement_requested")):
            raise NativeUnsupported(
                "a business-retirement intent cannot be rebuilt in place",
                status=7,
                native_code="CACHE_REBUILD_BLOCKED_BY_BUSINESS_RETIREMENT",
                details={
                    "owner": identity.to_owner(),
                    "retirement_reason": record.get("retirement_reason"),
                },
            )
        elif self.owner_ledger.is_terminal(record):
            trigger = "LEDGER_TERMINAL"
        else:
            try:
                status_compact = getattr(self.daser, "status_compact", None)
                remote = (
                    status_compact(identity.to_owner())
                    if callable(status_compact)
                    else self.daser.status(identity.to_owner())
                )
            except DaseRError as exc:
                remote_error = exc.to_dict()
                if self._retirement_missing(exc):
                    self.owner_ledger.record_missing(
                        identity, remote_error, source="cache-build-status"
                    )
                    if not local_live:
                        trigger = "REMOTE_MISSING"
                else:
                    self.owner_ledger.record_unavailable(
                        identity, remote_error, source="cache-build-status"
                    )
            else:
                durable_record = self.owner_ledger.record_remote(
                    identity, remote, source="cache-build-status"
                )
                # Remote responses can arrive after a newer fence/backend
                # observation.  OwnerLedger is the monotonic authority: a
                # rejected late response must not decide whether this exact
                # physical owner may be reused or reincarnated.
                remote_state = (
                    str(durable_record.get("lifecycle_state", "")).upper()
                    if isinstance(durable_record, Mapping)
                    else ""
                )
                remote_audit = (
                    durable_record.get("last_remote_status")
                    if isinstance(durable_record, Mapping)
                    else None
                )
                transition_applied = bool(
                    isinstance(remote_audit, Mapping)
                    and remote_audit.get(
                        "authoritative_transition_applied", False
                    )
                )
                missing_chunks = remote.get("missing_chunk_keys")
                missing_chunk_count = remote.get("missing_chunk_count")
                remote_incomplete = bool(
                    transition_applied
                    and (
                        (isinstance(missing_chunks, list) and missing_chunks)
                        or (
                            isinstance(missing_chunk_count, int)
                            and not isinstance(missing_chunk_count, bool)
                            and missing_chunk_count > 0
                        )
                    )
                )
                if (
                    remote_state == "ACTIVE"
                    and remote_incomplete
                    and isinstance(local_task, Mapping)
                    and local_task.get("state") == "FAILED"
                ):
                    # A failed store may have attached only a subset of the
                    # prefix under an otherwise ACTIVE owner.  Reusing that
                    # physical owner lets late chunks from the failed attempt
                    # race a retry, so fence it with a new incarnation.
                    trigger = "REMOTE_ACTIVE_INCOMPLETE_AFTER_FAILED_BUILD"
                if remote_state in {"RETIRING", "RETIRED", "RELEASED"}:
                    trigger = f"REMOTE_{remote_state}"
        if trigger is None:
            return identity, None, remote, remote_error
        replacement, transition = self._advance_cache_incarnation(
            view,
            identity,
            representation,
            trigger=trigger,
        )
        return replacement, transition, remote, remote_error

    @profiled("service.track_owner")
    def _track_owner(
        self,
        view: Mapping[str, Any],
        identity: CacheTaskIdentity,
        representation: str,
    ) -> dict[str, Any]:
        """Durably bind one exact DaseR identity to its source document."""

        return self.owner_ledger.observe(
            identity,
            tenant_id=str(view["tenant_id"]),
            doc_id=str(view["doc_id"]),
            representation=representation,
            revision=int(view["revision"]),
            content_sha256=str(view["sha256"]),
            database_id=self.database_id,
        )

    @staticmethod
    def _retirement_source_identity(view: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "document_epoch": int(view["document_epoch"]),
            "generation": int(view["generation"]),
            "revision": int(view["revision"]),
            "sha256": str(view["sha256"]),
        }

    @profiled("service.prepare_owner_retirement")
    def _prepare_owner_retirement(
        self,
        view: Mapping[str, Any],
        identity: CacheTaskIdentity,
        representation: str,
        *,
        reason: str,
    ) -> None:
        """WAL one recorded owner's retirement before an authority mutation."""

        prepared = self.owner_ledger.prepare_retirement(
            identity,
            reason=reason,
            source_identity=self._retirement_source_identity(view),
        )
        if prepared is None:
            # Callers first take one authoritative ledger snapshot and pass
            # only recorded identities.  Records are never physically removed,
            # so disappearance here means the safety premise was violated.
            raise NativeConflict(
                "recorded cache owner disappeared before retirement prepare",
                status=2,
                native_code="OWNER_RETIREMENT_RECORD_DISAPPEARED",
                details={
                    "owner": identity.to_owner(),
                    "representation": representation,
                },
            )

    @profiled("service.resolve_owner_retirement_intents")
    def _resolve_owner_retirement_intents(
        self,
        identities: list[CacheTaskIdentity],
        *,
        committed_reason: str,
        abort_reason: str,
    ) -> dict[CacheTaskIdentity, str]:
        """Commit only owners proven stale; abort intents that remain current.

        A RocksDB read failure leaves the PREPARED record intact for the next
        service-open reconciliation.  This fail-closed choice never retires an
        owner whose authority state could not be checked.
        """

        outcomes: dict[CacheTaskIdentity, str] = {}
        # The WAL preparation already resolved each exact incarnation; do
        # not enumerate every unrelated Owner and historical Outbox again.
        records = self.owner_ledger.records_for(identities)
        for identity in identities:
            record = records.get(identity)
            if record is None:
                outcomes[identity] = "MISSING_LEDGER_RECORD"
                continue
            try:
                stale = self._ledger_owner_is_stale(record)
            except Exception:  # noqa: BLE001 - PREPARED WAL must survive uncertainty
                outcomes[identity] = "PREPARED_RECONCILE_PENDING"
                continue
            if stale:
                self.owner_ledger.commit_retirement(
                    identity, reason=committed_reason
                )
                outcomes[identity] = "COMMITTED_STALE"
            else:
                self.owner_ledger.abort_retirement(identity, reason=abort_reason)
                outcomes[identity] = "ABORTED_CURRENT"
        return outcomes

    def _ledger_owner_is_stale(self, record: Mapping[str, Any]) -> bool:
        """Compare one durable owner with the current RocksDB identity."""

        if (
            record.get("namespace_scope")
            == OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID
        ):
            # A pre-database-id key can be shared by unrelated databases.
            # Its sidecar location proves ledger provenance, not exclusive
            # ownership of the external object, so staleness is unknowable.
            return False

        try:
            current = self.store.get_inference_view(
                str(record["tenant_id"]), str(record["doc_id"])
            )
        except NativeNotFound:
            return True
        identity = self._ledger_identity(record)
        current_epoch = int(current["document_epoch"])
        current_generation = int(current["generation"])
        if identity.epoch < current_epoch:
            return True
        if identity.epoch > current_epoch:
            return False
        if identity.generation < current_generation:
            return True
        if identity.generation > current_generation:
            return False
        expected_artifact = _document_key(
            self.database_id,
            str(current["tenant_id"]),
            str(current["doc_id"]),
        )
        if record["representation"] == "FULL":
            expected_artifact += (
                f":full:r{int(current['revision'])}:{str(current['sha256'])}"
            )
        elif record["representation"] == "LATEST_BLOCKS":
            expected_artifact += (
                ":latest-blocks:"
                f"{self._LATEST_BLOCKS_RENDERER_VERSION}:"
                f"r{int(current['revision'])}:"
                f"{str(current['sha256'])}"
            )
        elif record["representation"] == "FOLDED":
            expected_artifact += (
                ":folded-updates-v2:"
                f"{self._FOLDED_V2_RENDERER_VERSION}:"
                f"r{int(current['revision'])}:"
                f"{str(current['sha256'])}"
            )
        elif (
            record["representation"]
            == self._FOLDED_STABLE_BASE_REPRESENTATION
        ):
            expected_artifact += (
                ":stable-base:folded-updates-v2:"
                f"{self._FOLDED_V2_RENDERER_VERSION}"
            )
        if (
            identity.artifact_identity != expected_artifact
            or (
                self.compute_signature is not None
                and identity.compute_signature != self.compute_signature
            )
        ):
            return True
        return record["representation"] in {
            "FULL",
            "LATEST_BLOCKS",
            "FOLDED",
        } and (
            int(record["revision"]) != int(current["revision"])
            or str(record["content_sha256"]) != str(current["sha256"])
        )

    def _reconcile_owner_ledger(self) -> dict[str, Any]:
        """Refresh durable owners and resume interrupted retirements on open.

        Reconciliation is deliberately best effort with respect to the optional
        DaseR service: an unavailable cache cannot prevent the RocksDB document
        authority from opening.  Every unavailable owner remains durable and a
        previously requested retirement is queued for bounded compensation.
        """

        records = self.owner_ledger.records()
        summary: dict[str, Any] = {
            "status": "NOT_CONFIGURED" if self.daser is None else "COMPLETE",
            "owners_seen": len(records),
            "remote_refreshed": 0,
            "missing": 0,
            "unavailable": 0,
            "retirements_resumed": 0,
            "stale_owners_marked": 0,
            "prepared_intents_committed": 0,
            "current_intents_aborted": 0,
            "unowned_legacy_namespace": 0,
        }
        reconciled_records: list[dict[str, Any]] = []
        for record in records:
            if (
                record.get("namespace_scope")
                == OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID
            ):
                summary["unowned_legacy_namespace"] += 1
                reconciled_records.append(record)
                continue
            if not self.owner_ledger.is_terminal(record):
                # Cache incarnation supersession is physical-owner staleness,
                # even though the business epoch/generation deliberately did
                # not change.  Never abort that durable fence on restart.
                stale = self._cache_supersession_requested(
                    record
                ) or self._ledger_owner_is_stale(record)
                identity = self._ledger_identity(record)
                if stale and bool(record.get("retirement_requested")):
                    if record.get("retirement_intent_state") == "PREPARED":
                        updated = self.owner_ledger.commit_retirement(
                            identity,
                            reason="RESTART_ROCKSDB_OWNER_RECONCILIATION",
                        )
                        if updated is not None:
                            record = updated
                            summary["prepared_intents_committed"] += 1
                elif stale:
                    updated = self.owner_ledger.request_retirement(
                        identity,
                        reason="RESTART_ROCKSDB_OWNER_RECONCILIATION",
                    )
                    if updated is not None:
                        record = updated
                        summary["stale_owners_marked"] += 1
                elif bool(record.get("retirement_requested")):
                    updated = self.owner_ledger.abort_retirement(
                        identity,
                        reason="RESTART_OWNER_STILL_CURRENT",
                    )
                    if updated is not None:
                        record = updated
                        summary["current_intents_aborted"] += 1
            reconciled_records.append(record)
        if self.daser is None:
            return summary
        for record in reconciled_records:
            if (
                record.get("namespace_scope")
                == OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID
            ):
                continue
            identity = self._ledger_identity(record)
            terminal = self.owner_ledger.is_terminal(record)
            if terminal:
                continue
            try:
                remote = self.daser.status(identity.to_owner())
            except Exception as exc:  # noqa: BLE001 - durable reconciliation evidence
                error = self._retirement_error(exc)
                if self._retirement_missing(exc):
                    self.owner_ledger.record_missing(
                        identity, error, source="service-open-reconcile"
                    )
                    summary["missing"] += 1
                else:
                    self.owner_ledger.record_unavailable(
                        identity, error, source="service-open-reconcile"
                    )
                    summary["unavailable"] += 1
            else:
                durable_record = self.owner_ledger.record_remote(
                    identity, remote, source="service-open-reconcile"
                )
                if isinstance(durable_record, Mapping):
                    record = durable_record
                summary["remote_refreshed"] += 1
                if self.owner_ledger.is_terminal(record):
                    continue
            if bool(record.get("retirement_requested")):
                event = {
                    "identity": identity.to_owner(),
                    "status": "RESTART_RECONCILIATION_PENDING",
                    "retired": None,
                    "drained": None,
                    "released": None,
                    "source": "OWNER_LEDGER_RESTART_RECONCILIATION",
                }
                with self._retirement_condition:
                    self._retirement_events.append(event)
                self._queue_retirement(identity, event)
                summary["retirements_resumed"] += 1
        if summary["unavailable"]:
            summary["status"] = "PARTIAL_DASER_UNAVAILABLE"
        elif summary["missing"] and summary["retirements_resumed"]:
            # A 404 is not proof of release.  DaseR may have accepted a store
            # before crashing or may recover its owner directory later, so the
            # exact fenced identity must remain pending across service opens.
            summary["status"] = "PENDING_DASER_MISSING_FENCE"
        return summary

    def _outbox_owner_candidates(
        self, event: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        source = event.get("source")
        target = event.get("target")
        if not isinstance(source, Mapping) or not isinstance(target, Mapping):
            return []
        tenant_id = event.get("tenant_id")
        doc_id = event.get("doc_id")
        if not isinstance(tenant_id, str) or not isinstance(doc_id, str):
            return []
        if any(type(source.get(key)) is not int or source[key] < 1
               for key in ("document_epoch", "generation")):
            return []
        return [
            record
            for record in self.owner_ledger.generation_records(
                tenant_id=tenant_id, doc_id=doc_id,
                epoch=int(source["document_epoch"]), generation=int(source["generation"]))
            if self.owner_ledger.matches_outbox_source(event, record)
        ]

    def _finalize_ready_outboxes(self) -> int:
        finalized = 0
        # This is a scheduling hint, not a recoverability index. Startup and
        # explicit reconciliation populate it from authoritative Outboxes.
        # Pending entries survive errors; the point CAS revalidates all
        # associated rows before acknowledging logical completion.
        with self._outbox_pending_lock:
            for outbox_id, event in list(self._outbox_pending.items()):
                candidate_ids = event["candidate_record_ids"]
                records = self.owner_ledger.records_by_id(candidate_ids)
                if all(
                    record_id in records
                    and self.owner_ledger.matches_outbox_source(event, records[record_id])
                    and self.owner_ledger.is_terminal(records[record_id])
                    for record_id in candidate_ids
                ):
                    completed = dict(
                        event, state="RELEASED", released_ns=time.time_ns()
                    )
                    self.owner_ledger.update_outbox(completed)
                    del self._outbox_pending[outbox_id]
                    finalized += 1
        return finalized

    def _reconcile_native_outbox(self) -> dict[str, Any]:
        rows, previously_released, indexed = self.owner_ledger.outbox_reconciliation_snapshot()
        if indexed:
            # Same-snapshot complete pending set: absence here means a known
            # RELEASED Outbox, not absence of an Owner or an unqualified hint.
            pending_ids = {row["outbox_id"] for row in rows}
            with self._outbox_pending_lock:
                for outbox_id in set(self._outbox_pending) - pending_ids:
                    self._outbox_pending.pop(outbox_id, None)
        summary = {
            "status": "COMPLETE",
            "events_seen": previously_released,
            "source_invalid": 0,
            "released": previously_released,
            "pending": 0,
            "candidate_records_missing": 0,
            "unknown_preserved": 0,
        }
        for raw_event in rows:
            if raw_event.get("schema") != "revkv.native.owner-outbox.v2":
                summary["unknown_preserved"] += 1
                continue
            summary["events_seen"] += 1
            state = raw_event.get("state")
            if state == "RELEASED":
                with self._outbox_pending_lock:
                    self._outbox_pending.pop(raw_event["outbox_id"], None)
                summary["released"] += 1
                continue
            if state not in {"COMMITTED", "SOURCE_INVALID"}:
                summary["unknown_preserved"] += 1
                continue
            if not self.owner_ledger.outbox_source_well_formed(raw_event):
                summary["unknown_preserved"] += 1
                summary["pending"] += 1
                continue
            event = dict(raw_event)
            if state == "COMMITTED":
                candidates = self._outbox_owner_candidates(event)
                candidate_ids = [record["record_id"] for record in candidates]
                event["candidate_record_ids"] = candidate_ids
                event["source_invalid_ns"] = time.time_ns()
                event["state"] = "SOURCE_INVALID"
                event = self.owner_ledger.update_outbox(event)
                summary["source_invalid"] += 1
            else:
                # SOURCE_INVALID is the durable selection point.  Never
                # rediscover a different owner set on restart: doing so could
                # acknowledge an outbox after an originally selected owner was
                # rebound, omitted, or temporarily unreadable.
                candidate_ids = event.get("candidate_record_ids")
                if (
                    not isinstance(candidate_ids, list)
                    or any(
                        not isinstance(record_id, str) or not record_id
                        for record_id in candidate_ids
                    )
                    or len(candidate_ids) != len(set(candidate_ids))
                ):
                    summary["unknown_preserved"] += 1
                    summary["pending"] += 1
                    continue
                records = self.owner_ledger.records_by_id(candidate_ids)
                missing_ids = [
                    record_id
                    for record_id in candidate_ids
                    if record_id not in records
                ]
                if missing_ids:
                    summary["candidate_records_missing"] += len(missing_ids)
                    summary["pending"] += 1
                    continue
                candidates = [records[record_id] for record_id in candidate_ids]
                if any(not self.owner_ledger.matches_outbox_source(event, record)
                       for record in candidates):
                    summary["unknown_preserved"] += 1
                    summary["pending"] += 1
                    continue
            with self._outbox_pending_lock:
                self._outbox_pending[event["outbox_id"]] = dict(event)
            if not candidates:
                event["released_ns"] = time.time_ns()
                event["state"] = "RELEASED"
                with self._outbox_pending_lock:
                    self.owner_ledger.update_outbox(event)
                    self._outbox_pending.pop(event["outbox_id"], None)
                summary["released"] += 1
                continue
            for record in candidates:
                identity = self._ledger_identity(record)
                reason = f"NATIVE_OUTBOX:{event['outbox_id']}"
                if not self.owner_ledger.is_terminal(record):
                    if not (
                        bool(record.get("retirement_requested"))
                        and record.get("retirement_intent_state") == "COMMITTED"
                        and record.get("retirement_reason") == reason
                    ):
                        self.owner_ledger.request_retirement(
                            identity,
                            reason=reason,
                        )
                    if self.daser is not None:
                        retirement_event = {
                            "identity": identity.to_owner(),
                            "status": "RESTART_RECONCILIATION_PENDING",
                            "retired": None,
                            "drained": None,
                            "released": None,
                            "reason": reason,
                            "source": "NATIVE_OUTBOX_RECONCILIATION",
                        }
                        # Reconciliation is asynchronous and deduplicated with
                        # owner-ledger recovery.  A restart must not issue a
                        # second synchronous retire sequence for the same
                        # exact identity before the first worker runs.
                        if self._queue_retirement(identity, retirement_event):
                            with self._retirement_condition:
                                self._retirement_events.append(retirement_event)
            summary["pending"] += 1
        finalized = self._finalize_ready_outboxes()
        summary["released"] += finalized
        summary["pending"] = max(0, summary["pending"] - finalized)
        if summary["pending"]:
            if summary["candidate_records_missing"] or summary["unknown_preserved"]:
                summary["status"] = "PENDING_INCOMPLETE_NATIVE_OUTBOX"
            else:
                summary["status"] = (
                    "PENDING_DASER_NOT_CONFIGURED"
                    if self.daser is None
                    else "PENDING_REMOTE_RELEASE"
                )
        return summary

    def _refresh_native_outbox(self) -> dict[str, Any]:
        """Recover and consume publications while this service stays open.

        Opening the native store already performs crash recovery, but a normal
        background CompactionJob can publish a new Base after service start.
        Reading the authoritative native ledger recovers any such publication
        before returning its outbox.  Consume it under one process-local lock
        so the source-owner set is durably frozen exactly once without waiting
        for a RevKV restart.
        """

        with self._outbox_reconciliation_lock:
            # Do not hold the persistence fence while reconciliation obtains
            # the retirement condition: the compensation worker takes those
            # locks in the opposite temporal phases (condition, then a short
            # persistence write).  Close holds this outbox lock before it
            # fences persistence and releases the native handle.
            if self._closed or self.store.closed:
                raise NativeStoreClosed("native service is closed")
            with self._retirement_persistence_lock:
                persistence_open = self._retirement_persistence_open
            if not persistence_open:
                raise NativeStoreClosed("native service is closing")
            summary = self._reconcile_native_outbox()
            self._outbox_reconciliation = summary
            return copy.deepcopy(summary)

    @staticmethod
    def _analysis_identity(value: Mapping[str, Any]) -> tuple[Any, ...]:
        """Return the native fields that bind materialized and delta reads."""

        return (
            value.get("tenant_id"),
            value.get("doc_id"),
            value.get("document_epoch"),
            value.get("generation"),
            value.get("revision"),
            value.get("sha256"),
        )

    def _coherent_analysis_pair(
        self, tenant_id: str, doc_id: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read a bounded, fail-closed latest/inference pair.

        Each native call is internally consistent, but they are separate calls.
        Comparing the complete document identity prevents a concurrent mutation
        from binding materialized bytes to another revision's FULL owner.  A
        pair that was current when read remains a valid immutable inference
        input even if a later edit wins immediately afterwards.
        """

        observations: list[dict[str, Any]] = []
        for attempt in range(1, self._ANALYSIS_SNAPSHOT_ATTEMPTS + 1):
            view = self.store.get_inference_view(tenant_id, doc_id)
            latest = self.store.get_latest(tenant_id, doc_id)
            view_identity = self._analysis_identity(view)
            latest_identity = self._analysis_identity(latest)
            if view_identity == latest_identity:
                return dict(view), dict(latest)
            observations.append(
                {
                    "attempt": attempt,
                    "inference_identity": list(view_identity),
                    "latest_identity": list(latest_identity),
                }
            )
        raise NativeConflict(
            "document changed while constructing a FULL analysis snapshot",
            status=2,
            native_code="ANALYSIS_SNAPSHOT_UNSTABLE",
            details={
                "attempts": self._ANALYSIS_SNAPSHOT_ATTEMPTS,
                "observations": observations,
            },
        )

    @staticmethod
    def _model_material(view: Mapping[str, Any]) -> tuple[str, str]:
        base_text = _utf8(
            _decode_base64(view["base_content_base64"], "base_content_base64"),
            "base_content_base64",
        )
        patches: list[dict[str, Any]] = []
        for raw in view.get("ordered_patches", []):
            patch = dict(raw)
            removed = _decode_base64(
                patch.pop("removed_base64"), "removed_base64"
            )
            replacement = _decode_base64(patch.pop("replacement_base64"), "replacement_base64")
            patch["removed_utf8"] = _utf8(removed, "removed_base64")
            patch["replacement_utf8"] = _utf8(replacement, "replacement_base64")
            patches.append(patch)
        return base_text, json.dumps(
            patches,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @staticmethod
    def _projection_identity_source(
        bundle: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Flatten one bundle identity for leases and cache ownership."""

        identity = bundle.get("identity")
        if not isinstance(identity, Mapping):
            raise TypeError("projection bundle identity must be a mapping")
        required = (
            "tenant_id",
            "doc_id",
            "document_epoch",
            "generation",
            "base_revision",
            "revision",
            "sha256",
        )
        missing = [field for field in required if field not in identity]
        if missing:
            raise TypeError(
                "projection bundle identity is incomplete: " + ",".join(missing)
            )
        return {field: identity[field] for field in required}

    @classmethod
    def _projection_material(
        cls, bundle: Mapping[str, Any]
    ) -> tuple[
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
        dict[str, Any],
    ]:
        """Validate and expose every view from one native snapshot."""

        if bundle.get("schema") != "rockskv.native.projection-bundle.v1":
            raise TypeError("native projection bundle has an unknown schema")
        representations = bundle.get("representations")
        if not isinstance(representations, Mapping):
            raise TypeError("projection bundle representations must be a mapping")
        ordered_projection = representations.get("ORDERED")
        latest_blocks = representations.get("LATEST_BLOCKS")
        folded_v2 = representations.get("FOLDED_UPDATES_V2")
        full_projection = representations.get("FULL_LATEST")
        if not all(
            isinstance(item, Mapping)
            for item in (ordered_projection, latest_blocks, full_projection)
        ):
            raise TypeError("projection bundle is missing a required legacy view")
        assert isinstance(ordered_projection, Mapping)
        assert isinstance(latest_blocks, Mapping)
        assert isinstance(full_projection, Mapping)
        if not isinstance(folded_v2, Mapping):
            # Compatibility for pre-EC6 fake/native libraries: an absent V2
            # view is explicit UNSUPPORTED and can never be selected as a
            # cache-bearing folded result.
            folded_v2 = {
                "representation_kind": "FOLDED_UPDATES_V2",
                "status": "UNSUPPORTED",
                "renderer_version": cls._FOLDED_V2_RENDERER_VERSION,
                "effective_updates": [],
                "oracle": {"verified": False},
                "fallback": {
                    "representation_kind": "FULL_LATEST",
                    "reason_code": "NATIVE_FOLDED_V2_NOT_EXPORTED",
                },
            }
        ordered_view = ordered_projection.get("view")
        if not isinstance(ordered_view, Mapping):
            raise TypeError("ORDERED projection is missing its native view")
        source = cls._projection_identity_source(bundle)
        if cls._analysis_identity(ordered_view) != cls._analysis_identity(source):
            raise TypeError("ORDERED projection identity differs from bundle identity")
        content_base64 = full_projection.get("content_base64")
        if not isinstance(content_base64, str):
            raise TypeError("FULL_LATEST projection is missing content_base64")
        full_source = {**source, "content_base64": content_base64}
        return (
            dict(ordered_view),
            dict(latest_blocks),
            dict(folded_v2),
            full_source,
            source,
        )

    @staticmethod
    def _latest_blocks_prompt_material(
        projection: Mapping[str, Any], source: Mapping[str, Any]
    ) -> str:
        """Render canonical UTF-8 overlay data without reusing patch syntax."""

        if projection.get("status") != "SUPPORTED":
            raise TypeError("LATEST_BLOCKS projection is not supported")
        if (
            projection.get("renderer_version")
            != NativeRevKVService._LATEST_BLOCKS_RENDERER_VERSION
        ):
            raise NativeUnsupported(
                "LATEST_BLOCKS native renderer version is unsupported",
                status=7,
                native_code="LATEST_BLOCKS_RENDERER_UNSUPPORTED",
                details={"renderer_version": projection.get("renderer_version")},
            )
        oracle = projection.get("oracle")
        if not isinstance(oracle, Mapping) or oracle.get("verified") is not True:
            raise NativeUnsupported(
                "LATEST_BLOCKS native oracle was not verified",
                status=7,
                native_code="LATEST_BLOCKS_ORACLE_UNVERIFIED",
                details={"oracle": dict(oracle) if isinstance(oracle, Mapping) else None},
            )
        affected = projection.get("affected_blocks")
        block_map = projection.get("block_map")
        if not isinstance(affected, list) or not isinstance(block_map, list):
            raise TypeError("LATEST_BLOCKS block collections must be lists")
        rendered_blocks: list[dict[str, Any]] = []
        for index, raw in enumerate(affected):
            if not isinstance(raw, Mapping):
                raise TypeError("LATEST_BLOCKS affected block must be a mapping")
            block = dict(raw)
            encoded = block.pop("content_base64", None)
            content = _decode_base64(
                encoded, f"affected_blocks[{index}].content_base64"
            )
            block["content_utf8"] = _utf8(
                content, f"affected_blocks[{index}].content_base64"
            )
            rendered_blocks.append(block)
        prompt = {
            "schema": "rockskv.latest-blocks.prompt.v1",
            "renderer_version": projection.get("renderer_version"),
            "identity": {
                key: source[key]
                for key in (
                    "document_epoch",
                    "generation",
                    "base_revision",
                    "revision",
                    "sha256",
                )
            },
            "affected_blocks": rendered_blocks,
            "block_map": block_map,
            "oracle": dict(oracle),
        }
        return json.dumps(
            prompt,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @staticmethod
    def _folded_v2_prompt_material(
        projection: Mapping[str, Any], source: Mapping[str, Any]
    ) -> str:
        """Render the native folded view without aliasing ORDERED syntax."""

        if projection.get("status") != "SUPPORTED":
            raise TypeError("FOLDED_UPDATES_V2 projection is not supported")
        if (
            projection.get("renderer_version")
            != NativeRevKVService._FOLDED_V2_NATIVE_RENDERER_VERSION
        ):
            raise NativeUnsupported(
                "FOLDED_UPDATES_V2 native renderer version is unsupported",
                status=7,
                native_code="FOLDED_V2_RENDERER_UNSUPPORTED",
                details={"renderer_version": projection.get("renderer_version")},
            )
        oracle = projection.get("oracle")
        if not isinstance(oracle, Mapping) or oracle.get("verified") is not True:
            raise NativeUnsupported(
                "FOLDED_UPDATES_V2 native oracle was not verified",
                status=7,
                native_code="FOLDED_V2_ORACLE_UNVERIFIED",
                details={"oracle": dict(oracle) if isinstance(oracle, Mapping) else None},
            )
        raw_updates = projection.get("effective_updates")
        if not isinstance(raw_updates, list):
            raise TypeError("FOLDED_UPDATES_V2 effective_updates must be a list")
        updates: list[dict[str, Any]] = []
        for index, raw in enumerate(raw_updates):
            if not isinstance(raw, Mapping):
                raise TypeError("FOLDED_UPDATES_V2 update must be a mapping")
            update = {
                key: raw[key]
                for key in (
                    "base_end_byte",
                    "base_start_byte",
                    "block_id",
                    "effective_revision",
                    "granularity",
                )
            }
            for encoded_name, text_name in (
                ("expected_base_base64", "expected_base_utf8"),
                ("current_base64", "current_utf8"),
                ("context_before_base64", "context_before_utf8"),
                ("context_after_base64", "context_after_utf8"),
            ):
                encoded = raw.get(encoded_name)
                value = _decode_base64(
                    encoded, f"effective_updates[{index}].{encoded_name}"
                )
                update[text_name] = _utf8(
                    value, f"effective_updates[{index}].{encoded_name}"
                )
            updates.append(update)
        prompt = {
            "schema": "rockskv.folded-updates.prompt.v7",
            "renderer_version": NativeRevKVService._FOLDED_V2_RENDERER_VERSION,
            "native_renderer_version": projection.get("renderer_version"),
            "history_semantics": projection.get("history_semantics"),
            "identity": {
                key: source[key]
                for key in (
                    "document_epoch",
                    "generation",
                    "base_revision",
                    "revision",
                    "sha256",
                )
            },
            "effective_updates": updates,
            "oracle": dict(oracle),
        }
        return json.dumps(
            prompt,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def _ec4_cache_tier(self, identity: CacheTaskIdentity) -> str:
        """Describe prior owner evidence without predicting a future hit."""

        observation = self._cache_observation(identity)
        if not isinstance(observation, Mapping):
            return "UNKNOWN_NO_OWNER_OBSERVATION"
        owner_status = observation.get("owner_status")
        if not isinstance(owner_status, Mapping):
            return "UNKNOWN_OWNER_STATUS_UNAVAILABLE"
        state = str(owner_status.get("state", "UNKNOWN")).upper()
        if state != "ACTIVE":
            return f"OBSERVED_OWNER_{state}"
        hits = observation.get("cache_hits")
        if not isinstance(hits, list) or not hits:
            return "OBSERVED_ACTIVE_NO_PRIOR_HIT"
        tiers: set[str] = set()
        for raw in hits:
            if not isinstance(raw, Mapping):
                continue
            for field in ("layer", "tier", "source", "storage_tier"):
                value = raw.get(field)
                if isinstance(value, str) and value:
                    tiers.add(value.upper())
        return "OBSERVED_PRIOR_HIT:" + ("+".join(sorted(tiers)) or "TIER_UNKNOWN")

    def _quality_aware_view_trace(
        self,
        *,
        ordered_view: Mapping[str, Any],
        folded_v2: Mapping[str, Any],
        full_latest: Mapping[str, Any],
        projection_source: Mapping[str, Any],
        base_text: str,
        ordered_patches_text: str,
        question: str,
        business_question: str,
        question_boundary_known: bool,
        max_completion_tokens: int | None,
        apc_cache_salt: str | None,
        source_locator_mode: str = "NONE",
        exact_token_ids: bool = False,
        all_legal_candidates: bool = False,
    ) -> dict[str, Any]:
        """Preview and select among After-only, Folded and FULL.

        Prompt previews are exact tokenizer-runtime observations but have no
        Owner/cache side effects.  The returned decision remains independent
        of all Rebase and Generation-maintenance actions.
        """

        daser = self._require_daser()
        preview_method = getattr(daser, "prompt_preview", None)
        if not callable(preview_method):
            raise NativeUnsupported(
                "quality-aware auto selection requires DaseR prompt preview",
                status=7,
                native_code="DASER_PROMPT_PREVIEW_UNAVAILABLE",
            )
        generation_parameters = dict(self._ANALYSIS_GENERATION_PARAMETERS)
        if max_completion_tokens is not None:
            generation_parameters["max_tokens"] = max_completion_tokens
        if apc_cache_salt is not None:
            generation_parameters["cache_salt"] = apc_cache_salt
        full_text = _utf8(
            _decode_base64(full_latest["content_base64"], "content_base64"),
            "content_base64",
        )
        folded_supported = (
            folded_v2.get("status") == "SUPPORTED"
            and isinstance(folded_v2.get("oracle"), Mapping)
            and folded_v2["oracle"].get("verified") is True
        )
        folded_text = (
            self._folded_v2_prompt_material(folded_v2, projection_source)
            if folded_supported
            else None
        )
        specifications = {
            RequestView.ORDERED_AFTER_ONLY: (
                ordered_view, "DELTA", "ORDERED", base_text, None
            ),
            RequestView.FOLDED_UPDATES_V2: (
                projection_source,
                "FOLDED",
                "FOLDED_UPDATES_V2",
                base_text,
                folded_text,
            ),
            RequestView.FULL_LATEST: (
                full_latest, "FULL", "FULL_LATEST", full_text, None
            ),
        }
        patches = json.loads(ordered_patches_text)
        if not isinstance(patches, list):
            raise TypeError("ordered prompt material must decode to a list")
        binding = analyze_query_binding(
            question=business_question,
            base_text=base_text,
            ordered_patches=patches,
        )
        if not question_boundary_known:
            binding = dict(binding)
            binding["risk_reasons"] = [
                *list(binding["risk_reasons"]),
                "BUSINESS_QUESTION_BOUNDARY_UNKNOWN",
            ]
            binding["question_boundary_status"] = "UNKNOWN"
        else:
            binding["question_boundary_status"] = "VERIFIED"
        effective = folded_v2.get("effective_updates")
        effective_count = len(effective) if isinstance(effective, list) else None
        screening = plan_preview_candidates(
            binding=binding,
            patch_count=len(patches),
            folded_supported=folded_supported,
            folded_effective_update_count=effective_count,
        )
        included = {RequestView(value) for value in screening["included"]}
        if all_legal_candidates:
            included = set(RequestView)
            screening["included"] = [view.value for view in RequestView]
            screening["reasons"] = {
                view.value: "V39_EXACT_COST_CANDIDATE"
                for view in RequestView
            }
        candidates_by_view: dict[RequestView, PreviewCandidate] = {}
        raw_previews: dict[str, Any] = {}
        preview_order: list[str] = []

        def preview_candidate(request_view: RequestView) -> PreviewCandidate:
            source, representation, kind, material_base, overlay = specifications[
                request_view
            ]
            identity = self._identity_for_representation(source, representation)
            if request_view is RequestView.FOLDED_UPDATES_V2 and not folded_supported:
                fallback = folded_v2.get("fallback")
                reason = (
                    str(fallback.get("reason_code", "FOLDED_V2_UNSUPPORTED"))
                    if isinstance(fallback, Mapping)
                    else "FOLDED_V2_UNSUPPORTED"
                )
                return PreviewCandidate(
                    view=request_view,
                    supported=False,
                    support_reason=reason,
                    prompt_tokens=None,
                    required_tokens=None,
                    max_model_len=None,
                    stable_prefix_tokens=None,
                    aligned_prefix_tokens=None,
                    prompt_token_ids_sha256=None,
                    renderer_version=None,
                    cache_state=self._ec4_cache_tier(identity),
                )
            options: dict[str, Any] = {}
            if request_view is RequestView.FOLDED_UPDATES_V2:
                options["folded_updates_text"] = overlay
            if source_locator_mode != "NONE":
                options["source_locator_mode"] = source_locator_mode
                options["authoritative_latest_text"] = full_text
            preview_order.append(request_view.value)
            preview = dict(
                preview_method(
                    owner=identity.to_owner(),
                    base_text=material_base,
                    ordered_patches_text=(
                        ordered_patches_text
                        if request_view is RequestView.ORDERED_AFTER_ONLY
                        else "[]"
                    ),
                    question=question,
                    representation_kind=kind,
                    return_prompt_token_ids=exact_token_ids,
                    generation_parameters=generation_parameters,
                    **options,
                )
            )
            if (
                preview.get("schema") != require_external_dependency()
                or preview.get("representation_kind") != kind
                or preview.get("owner_side_effects") is not False
                or preview.get("cache_io_side_effects") is not False
            ):
                raise NativeUnsupported(
                    "DaseR prompt preview failed the side-effect contract",
                    status=7,
                    native_code="DASER_PROMPT_PREVIEW_INVALID",
                    details={"representation_kind": kind},
                )
            timing = preview.get("timing_ms")
            preparation_ms = (
                float(timing["render_and_tokenize_ms"])
                if isinstance(timing, Mapping)
                and isinstance(timing.get("render_and_tokenize_ms"), (int, float))
                and not isinstance(timing.get("render_and_tokenize_ms"), bool)
                else None
            )
            raw_previews[request_view.value] = {
                key: preview.get(key)
                for key in (
                    "schema",
                    "representation_kind",
                    "renderer_version",
                    "prompt_protocol",
                    "prompt_tokens",
                    "stable_prefix_tokens",
                    "aligned_prefix_tokens",
                    "generation_max_tokens",
                    "required_tokens",
                    "max_model_len",
                    "context_fits",
                    "prompt_token_ids_sha256",
                    "prompt_token_ids",
                    "prompt_preparation",
                    "timing_ms",
                    "owner_side_effects",
                    "cache_io_side_effects",
                )
            }
            return PreviewCandidate(
                view=request_view,
                supported=True,
                support_reason=(
                    "NATIVE_FOLDED_ORACLE_VERIFIED"
                    if request_view is RequestView.FOLDED_UPDATES_V2
                    else "AUTHENTICATED_NATIVE_VIEW"
                ),
                prompt_tokens=preview.get("prompt_tokens"),
                required_tokens=preview.get("required_tokens"),
                max_model_len=preview.get("max_model_len"),
                stable_prefix_tokens=preview.get("stable_prefix_tokens"),
                aligned_prefix_tokens=preview.get("aligned_prefix_tokens"),
                prompt_token_ids_sha256=preview.get("prompt_token_ids_sha256"),
                renderer_version=preview.get("renderer_version"),
                cache_state=self._ec4_cache_tier(identity),
                preparation_ms=preparation_ms,
            )

        for request_view in RequestView:
            if request_view in included or (
                request_view is RequestView.FOLDED_UPDATES_V2
                and not folded_supported
            ):
                candidates_by_view[request_view] = preview_candidate(request_view)
                continue
            source, representation, _, _, _ = specifications[request_view]
            identity = self._identity_for_representation(source, representation)
            candidates_by_view[request_view] = PreviewCandidate(
                view=request_view,
                supported=False,
                support_reason="STAGE1_FILTERED_NO_COMPETITIVE_VALUE",
                prompt_tokens=None,
                required_tokens=None,
                max_model_len=None,
                stable_prefix_tokens=None,
                aligned_prefix_tokens=None,
                prompt_token_ids_sha256=None,
                renderer_version=None,
                cache_state=self._ec4_cache_tier(identity),
            )

        ordered_candidate = candidates_by_view[RequestView.ORDERED_AFTER_ONLY]
        if (
            screening["folded_overflow_probe_deferred"] is True
            and not all_legal_candidates
            and ordered_candidate.supported
            and not ordered_candidate.context_fits
        ):
            candidates_by_view[RequestView.FOLDED_UPDATES_V2] = preview_candidate(
                RequestView.FOLDED_UPDATES_V2
            )
            screening["included"].append(RequestView.FOLDED_UPDATES_V2.value)
            screening["reasons"][RequestView.FOLDED_UPDATES_V2.value] = (
                "ORDERED_EXACT_PREVIEW_EXCEEDS_CONTEXT"
            )
        # FULL is not an ordinary token-length competitor for a valid stable
        # Base path.  It remains the terminal context fail-safe and is prepared
        # exactly when all supported stable-Base views fail their exact context
        # guard.  No estimate or cached length is used for the final candidate.
        ordered_candidate = candidates_by_view[RequestView.ORDERED_AFTER_ONLY]
        folded_candidate = candidates_by_view[RequestView.FOLDED_UPDATES_V2]
        stable_base_fits = any(
            candidate.supported and candidate.context_fits
            for candidate in (ordered_candidate, folded_candidate)
        )
        if (
            screening["full_fallback_probe_deferred"] is True
            and not all_legal_candidates
            and not stable_base_fits
        ):
            candidates_by_view[RequestView.FULL_LATEST] = preview_candidate(
                RequestView.FULL_LATEST
            )
            screening["included"].append(RequestView.FULL_LATEST.value)
            screening["reasons"][RequestView.FULL_LATEST.value] = (
                "ALL_STABLE_BASE_VIEWS_EXCEED_CONTEXT"
            )
        candidates = [candidates_by_view[view] for view in RequestView]
        decision = select_request_view(
            candidates,
            binding=binding,
            patch_count=len(patches),
            folded_effective_update_count=effective_count,
        )
        screening["exact_preview_calls"] = len(preview_order)
        screening["exact_preview_order"] = preview_order
        decision["screening"] = screening
        decision["previews"] = raw_previews
        decision["previews_have_owner_side_effects"] = False
        decision["view_choice_triggers_rebase"] = False
        if exact_token_ids:
            decision["_candidate_token_ids"] = {
                view: list(preview["prompt_token_ids"])
                for view, preview in raw_previews.items()
                if isinstance(preview.get("prompt_token_ids"), list)
            }
        return decision

    @profiled("selector.geometry_and_binding")
    def _cheap_geometry_view_trace(
        self,
        *,
        ordered_view: Mapping[str, Any],
        folded_v2: Mapping[str, Any],
        full_latest: Mapping[str, Any],
        base_text: str,
        ordered_patches_text: str,
        business_question: str,
        question_boundary_known: bool,
        allow_folded_delete_recovery: bool = False,
        cache_aware: bool = False,
        recent_observation: Mapping[str, Any] | None = None,
        cost_calibration: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Select a view without candidate rendering, RPC, or tokenization."""

        # AUTO_CHEAP_GEOMETRY does not render/tokenize candidate prompts or
        # issue cache RPCs.  It does one bounded exact source-phrase lookup
        # against authenticated Native material.  An After-only suffix is not
        # quality-qualified for a uniquely located Base fact unless a verified
        # edited source paragraph binds the same locator.
        raw_patches = ordered_view.get("ordered_patches")
        if not isinstance(raw_patches, list) or any(
            not isinstance(row, Mapping) for row in raw_patches
        ):
            raise TypeError("ordered native Patch metadata must be a list")
        has_delete = any(
            str(row.get("kind", "")).casefold() == "delete"
            or (
                int(row.get("end_byte", 0)) > int(row.get("start_byte", 0))
                and row.get("replacement_base64") == ""
            )
            for row in raw_patches
        )
        decoded_patches = json.loads(ordered_patches_text)
        if not isinstance(decoded_patches, list) or any(
            not isinstance(row, Mapping) for row in decoded_patches
        ):
            raise TypeError("decoded ordered Patch metadata must be a list")
        if cache_aware:
            with self.profiler.span("selector.authenticated_source_binding"):
                source_locator, binding = self._source_binding_memo.analyze(
                    question=business_question,
                    base_text=base_text,
                    ordered_patches=decoded_patches,
                )
            binding = dict(binding)
            binding.update(
                has_delete=has_delete,
                question_binding_evaluated=True,
                business_question_bytes=len(
                    business_question.encode("utf-8")
                ),
                source="AUTHENTICATED_NATIVE_TWO_STAGE_BINDING",
                source_locator=source_locator,
            )
            binding = qualify_unrelated_delete_history(binding)
            risk_reasons = list(binding["risk_reasons"])
            if (
                raw_patches
                and source_locator["status"] == "NO_UNIQUE_SOURCE_LOCATOR"
            ):
                risk_reasons.append("QUESTION_SOURCE_LOCATOR_NOT_PATCH_BOUND")
            elif source_locator["status"] == "SOURCE_REPLAY_UNKNOWN":
                if "SOURCE_BOUND_PATCH_IDENTITY_UNKNOWN" not in risk_reasons:
                    risk_reasons.append("SOURCE_BOUND_PATCH_IDENTITY_UNKNOWN")
            binding["risk_reasons"] = risk_reasons
        else:
            with self.profiler.span("selector.source_locator"):
                source_locator = analyze_question_source_locator(
                    question=business_question,
                    base_text=base_text,
                    ordered_patches=decoded_patches,
                )
            risk_reasons = (
                ["DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"]
                if has_delete
                else []
            )
            if (
                raw_patches
                and source_locator["status"] == "UNIQUE_BASE_ONLY_VERIFIED"
            ):
                risk_reasons.append(
                    "BASE_ONLY_FACT_NOT_EXPLICIT_IN_AFTER_ONLY_UPDATES"
                )
            elif (
                raw_patches
                and source_locator["status"] == "NO_UNIQUE_SOURCE_LOCATOR"
            ):
                risk_reasons.append("QUESTION_SOURCE_LOCATOR_NOT_PATCH_BOUND")
            elif source_locator["status"] == "SOURCE_REPLAY_UNKNOWN":
                risk_reasons.append("SOURCE_BOUND_PATCH_IDENTITY_UNKNOWN")
            binding = {
                "schema": "rockskv.native-geometry-risk.v1",
                "risk_reasons": risk_reasons,
                "has_delete": has_delete,
                "question_binding_evaluated": True,
                "business_question_bytes": len(
                    business_question.encode("utf-8")
                ),
                "source": "AUTHENTICATED_NATIVE_SOURCE_LOCATOR",
                "source_locator": source_locator,
            }
        if not question_boundary_known:
            binding = dict(binding)
            binding["risk_reasons"] = [
                *list(binding["risk_reasons"]),
                "BUSINESS_QUESTION_BOUNDARY_UNKNOWN",
            ]
            binding["question_boundary_status"] = "UNKNOWN"
        else:
            binding["question_boundary_status"] = "VERIFIED"
        oracle = folded_v2.get("oracle")
        folded_supported = bool(
            folded_v2.get("status") == "SUPPORTED"
            and isinstance(oracle, Mapping)
            and oracle.get("verified") is True
        )
        raw_spans = folded_v2.get("effective_updates")
        spans = (
            [row for row in raw_spans if isinstance(row, Mapping)]
            if isinstance(raw_spans, list)
            else []
        )
        summary = folded_v2.get("summary")
        if cache_aware:
            binding = qualify_unchanged_base_binding(
                binding,
                effective_spans=spans,
                folded_summary=(
                    summary if isinstance(summary, Mapping) else None
                ),
            )
        full_size = full_latest.get("size_bytes")
        if isinstance(full_size, bool) or not isinstance(full_size, int):
            full_size = len(
                _decode_base64(full_latest["content_base64"], "content_base64")
            )
        common = {
            "binding": binding,
            "base_bytes": len(base_text.encode("utf-8")),
            "latest_bytes": full_size,
            "patch_count": len(raw_patches),
            "ordered_model_visible_bytes": len(
                ordered_patches_text.encode("utf-8")
            ),
            "folded_supported": folded_supported,
            "folded_summary": (
                summary if isinstance(summary, Mapping) else None
            ),
            "effective_spans": spans,
            "allow_folded_delete_recovery": allow_folded_delete_recovery,
            "heuristics": getattr(self, "selector_geometry_heuristics", None),
        }
        if cache_aware:
            decision = select_request_view_cache_aware(
                **common,
                base_text=base_text,
                source_revision=int(ordered_view["revision"]),
                source_generation=int(ordered_view["generation"]),
                recent_observation=recent_observation,
                cost_calibration=cost_calibration,
            )
        else:
            decision = select_request_view_cheap(**common)
        decision["screening"] = {
            "schema": "rockskv.selector-screening.v3",
            "stage": "NATIVE_GEOMETRY_ONLY",
            "exact_preview_calls": 0,
            "exact_preview_order": [],
            "candidate_tokenization_calls": 0,
            "extra_cache_status_rpc_calls": 0,
        }
        decision["previews"] = {}
        decision["previews_have_owner_side_effects"] = False
        decision["view_choice_triggers_rebase"] = False
        decision["ordered_native_identity"] = {
            key: ordered_view.get(key)
            for key in ("document_epoch", "generation", "revision", "sha256")
        }
        return decision

    def _ec4_joint_policy_trace(
        self,
        *,
        bundle: Mapping[str, Any],
        ordered_view: Mapping[str, Any],
        latest_blocks: Mapping[str, Any],
        folded_v2: Mapping[str, Any],
        full_latest: Mapping[str, Any],
        requested_view: str,
        verified_risk_reasons: list[str],
    ) -> dict[str, Any]:
        """Build an auditable two-axis EC4 decision without side effects."""

        work = bundle.get("work_counters")
        work = work if isinstance(work, Mapping) else {}
        shared_projection_ns = sum(
            int(value)
            for name in ("state_decode_ns", "replay_ns", "overlay_ns")
            if isinstance((value := work.get(name)), int)
            and not isinstance(value, bool)
            and value >= 0
        )
        shared_projection = ec4_observed_cost(
            "shared_native_projection_bundle",
            shared_projection_ns,
            source="native projection bundle work_counters",
            boundary="one protected snapshot shared by all candidate views",
            accounting=EC4Accounting.CONTEXT_ONLY,
        )
        execution_unknown = ec4_unknown_cost(
            "current_request_execution_envelope",
            source="pre-execution decision point",
            boundary="render-tokenize-cache-load-prefill-decode",
            reason="NOT_OBSERVED_BEFORE_THIS_REQUEST_EXECUTES",
        )
        context_gate = EC4Gate(
            EC4GateStatus.PASS,
            "DASER_EXECUTION_CONTEXT_LIMIT_GUARD_ACTIVE; FIT_NOT_PRECLAIMED",
            "DaseR rejects required_tokens beyond its configured max_model_len",
        )
        ordered_explicit = requested_view == "ORDERED"
        ordered_quality = EC4Gate(
            EC4GateStatus.PASS
            if not verified_risk_reasons or ordered_explicit
            else EC4GateStatus.FAIL,
            (
                "EXPLICIT_ORDERED_AUDIT_OVERRIDE_WITH_RECORDED_RISK"
                if verified_risk_reasons and ordered_explicit
                else "NO_VERIFIED_ORDERED_DELETE_COUNTEREXAMPLE"
                if not verified_risk_reasons
                else ";".join(verified_risk_reasons)
            ),
            "native ordered patch metadata and frozen semantic counterexamples",
        )
        latest_supported = (
            latest_blocks.get("status") == "SUPPORTED"
            and isinstance(latest_blocks.get("oracle"), Mapping)
            and latest_blocks["oracle"].get("verified") is True
        )
        latest_support = EC4Gate(
            EC4GateStatus.PASS if latest_supported else EC4GateStatus.FAIL,
            "NATIVE_BLOCK_ORACLE_VERIFIED"
            if latest_supported
            else str(
                latest_blocks.get("fallback", {}).get(
                    "reason_code", "LATEST_BLOCKS_UNSUPPORTED"
                )
                if isinstance(latest_blocks.get("fallback"), Mapping)
                else "LATEST_BLOCKS_UNSUPPORTED"
            ),
            "native projection bundle",
        )
        folded_supported = (
            folded_v2.get("status") == "SUPPORTED"
            and isinstance(folded_v2.get("oracle"), Mapping)
            and folded_v2["oracle"].get("verified") is True
        )
        folded_support = EC4Gate(
            EC4GateStatus.PASS if folded_supported else EC4GateStatus.FAIL,
            "NATIVE_FOLDED_V2_ORACLE_VERIFIED"
            if folded_supported
            else str(
                folded_v2.get("fallback", {}).get(
                    "reason_code", "FOLDED_V2_UNSUPPORTED"
                )
                if isinstance(folded_v2.get("fallback"), Mapping)
                else "FOLDED_V2_UNSUPPORTED"
            ),
            "native projection bundle",
        )
        full_support = EC4Gate(
            EC4GateStatus.PASS,
            "FULL_LATEST_AUTHENTICATED_NATIVE_REVISION",
            "native projection bundle",
        )
        # This is a diagnostic comparison, not Owner admission. Share one
        # freshly validated bounded snapshot across its four candidates.
        # The selected execution still acquires the generation lease and
        # independently rechecks its authoritative identity/fence below.
        # Four full-directory reads/copies manufacture age/L-dependent cost
        # without making this non-atomic diagnostic more authoritative.
        identity_sources = (
            (EC4Representation.ORDERED, ordered_view, "DELTA"),
            (EC4Representation.LATEST_BLOCKS, full_latest, "LATEST_BLOCKS"),
            (EC4Representation.FOLDED_UPDATES_V2, full_latest, "FOLDED"),
            (EC4Representation.FULL_LATEST, full_latest, "FULL"),
        )
        groups = self.owner_ledger.artifact_records(
            [self._owner_artifact_scope(source, representation)
             for _, source, representation in identity_sources], latest_only=True)
        identities = {
            kind: self._identity_for_representation(source, representation, records=records)
            for (kind, source, representation), records in zip(identity_sources, groups, strict=True)
        }
        common_costs = (execution_unknown, shared_projection)
        candidates = (
            EC4RepresentationCandidate(
                EC4Representation.ORDERED,
                EC4Gate(
                    EC4GateStatus.PASS,
                    "NATIVE_ORDERED_VIEW_AVAILABLE",
                    "native projection bundle",
                ),
                ordered_quality,
                context_gate,
                common_costs,
                cache_tier=self._ec4_cache_tier(
                    identities[EC4Representation.ORDERED]
                ),
            ),
            EC4RepresentationCandidate(
                EC4Representation.LATEST_BLOCKS,
                latest_support,
                EC4Gate(
                    EC4GateStatus.PASS if latest_supported else EC4GateStatus.FAIL,
                    "SUPPORTED_SCOPE_RECONSTRUCTION_ORACLE_VERIFIED"
                    if latest_supported
                    else "NO_INDEPENDENT_LATEST_BLOCKS_VIEW",
                    "native projection oracle",
                ),
                context_gate,
                common_costs,
                cache_tier=self._ec4_cache_tier(
                    identities[EC4Representation.LATEST_BLOCKS]
                ),
            ),
            EC4RepresentationCandidate(
                EC4Representation.FOLDED_UPDATES_V2,
                folded_support,
                EC4Gate(
                    EC4GateStatus.PASS if folded_supported else EC4GateStatus.FAIL,
                    "CURRENT_EFFECTIVE_UPDATES_RECONSTRUCTION_ORACLE_VERIFIED"
                    if folded_supported
                    else "NO_INDEPENDENT_FOLDED_V2_VIEW",
                    "native folded projection oracle",
                ),
                context_gate,
                common_costs,
                cache_tier=self._ec4_cache_tier(
                    identities[EC4Representation.FOLDED_UPDATES_V2]
                ),
            ),
            EC4RepresentationCandidate(
                EC4Representation.FULL_LATEST,
                full_support,
                EC4Gate(
                    EC4GateStatus.PASS,
                    "FAITHFUL_DOCUMENT_VIEW; MODEL_ANSWER_QUALITY_NOT_ASSUMED",
                    "native latest hash validation",
                ),
                context_gate,
                common_costs,
                cache_tier=self._ec4_cache_tier(
                    identities[EC4Representation.FULL_LATEST]
                ),
            ),
        )
        patches = ordered_view.get("ordered_patches")
        patches = patches if isinstance(patches, list) else []
        patch_bytes = 0
        for patch in patches:
            if not isinstance(patch, Mapping):
                continue
            replacement = _decode_base64(
                patch.get("replacement_base64"), "replacement_base64"
            )
            patch_bytes += len(replacement) + max(
                0,
                int(patch.get("end_byte", 0)) - int(patch.get("start_byte", 0)),
            )
        cache_tiers = [candidate.cache_tier for candidate in candidates]
        if any(value.startswith("OBSERVED_PRIOR_HIT:") for value in cache_tiers):
            hot_cache = EC4Gate(
                EC4GateStatus.PASS,
                "PRIOR_ACTIVE_OWNER_HIT_OBSERVED; CURRENT_HIT_NOT_PREDICTED",
                "owner-scoped cache observation",
            )
        elif any(not value.startswith("UNKNOWN_") for value in cache_tiers):
            hot_cache = EC4Gate(
                EC4GateStatus.FAIL,
                "NO_PRIOR_ACTIVE_OWNER_HIT_OBSERVED",
                "owner-scoped cache observation",
            )
        else:
            hot_cache = EC4Gate(
                EC4GateStatus.UNKNOWN,
                "OWNER_CACHE_TIER_NOT_OBSERVED",
                "owner-scoped cache observation",
            )
        maintenance = EC4MaintenanceInputs(
            revision=int(ordered_view["revision"]),
            generation=int(ordered_view["generation"]),
            patch_count=len(patches),
            patch_bytes=patch_bytes,
            read_projection_cost_ns=ec4_observed_cost(
                "native_projection_bundle",
                shared_projection_ns,
                source="native projection bundle work_counters",
                boundary="decode-replay-overlay serialization",
            ),
            semantic_risk=(
                EC4SemanticRisk.HIGH
                if verified_risk_reasons
                else EC4SemanticRisk.LOW
            ),
            source_reconstruction=EC4Gate(
                EC4GateStatus.PASS,
                "NATIVE_LATEST_HASH_AND_PROJECTION_ORACLE_VALIDATED",
                "native projection bundle",
            ),
            publication_safety=EC4Gate(
                EC4GateStatus.PASS,
                "NATIVE_REBASE_PUBLICATION_PATH_FENCED",
                "native store generation/revision/hash expectations",
            ),
            natural_sst_opportunity=EC4Gate(
                EC4GateStatus.UNKNOWN,
                "NO_COMPACTION_JOB_AT_REQUEST_DECISION_POINT",
                "request path observation",
            ),
            hot_cache_protection=hot_cache,
            now_ns=time.time_ns(),
        )
        requested = None if requested_view == "AUTO" else requested_view
        view_config = None
        if requested_view == "LATEST_BLOCKS" and not latest_supported:
            view_config = EC4ViewPolicyConfig(
                safe_priority=(
                    EC4Representation.FULL_LATEST,
                    EC4Representation.ORDERED,
                    EC4Representation.FOLDED_UPDATES_V2,
                    EC4Representation.LATEST_BLOCKS,
                )
            )
        elif requested_view == "FOLDED_UPDATES_V2" and not folded_supported:
            view_config = EC4ViewPolicyConfig(
                safe_priority=(
                    EC4Representation.FULL_LATEST,
                    EC4Representation.ORDERED,
                    EC4Representation.LATEST_BLOCKS,
                    EC4Representation.FOLDED_UPDATES_V2,
                )
            )
        trace = decide_ec4_joint(
            candidates,
            maintenance,
            EC4MaintenanceHistory(source_generation=int(ordered_view["generation"])),
            requested=requested,
            view_config=view_config,
        )
        trace["execution"] = {
            "view_decision_applied": True,
            "maintenance_decision_applied": False,
            "maintenance_mode": "SHADOW_ONLY_NO_GENERATION_MUTATION",
            "existing_fixed_and_three_factor_policies_retained": True,
            "unknown_costs_treated_as_zero": False,
        }
        return trace

    @staticmethod
    def _cache_work_artifact(
        source: Mapping[str, Any],
        representation: str,
        base_text: str,
        patches_text: str,
        cache_salt: str | None = None,
    ) -> str:
        """Bind Eager deduplication to the exact required model prefix."""

        material = json.dumps(
            {
                "schema": "revkv.cache-work-artifact.v1",
                "representation": representation,
                "epoch": int(source["document_epoch"]),
                "generation": int(source["generation"]),
                "revision": int(source["revision"]),
                "sha256": str(source["sha256"]),
                "base_text": base_text,
                "ordered_patches_text": patches_text,
                "cache_namespace_salt_sha256": (
                    None
                    if cache_salt is None
                    else hashlib.sha256(cache_salt.encode("utf-8")).hexdigest()
                ),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return f"revkv-prefix-v1:{hashlib.sha256(material).hexdigest()}"

    @profiled("service.selector_preview")
    def preview_representation_selector(
        self,
        tenant_id: str,
        doc_id: str,
        question: str,
        *,
        expected_epoch: int,
        expected_revision: int,
        expected_generation: int,
        expected_content_sha256: str,
        business_question: str | None = None,
        answer_protocol: str | None = None,
    ) -> dict[str, Any]:
        """Preview AUTO's cheap selector against one fenced native snapshot.

        This path deliberately stops before DaseR, prompt rendering,
        tokenization, cache lookup, Owner allocation, or maintenance.  It uses
        the same projection material and ``_cheap_geometry_view_trace`` helper
        as ``analyze(mode="auto")``.  A second native snapshot read detects a
        concurrent document change before returning the decision as current.
        """

        self._require_open()
        question_contract = resolve_question_contract(
            question,
            business_question=business_question,
            answer_protocol=answer_protocol,
        )
        projection_method = getattr(self.store, "get_projection_bundle", None)
        if not callable(projection_method):
            raise NativeUnsupported(
                "native library does not expose selector preview projections",
                status=7,
                native_code="NATIVE_PROJECTION_BUNDLE_UNAVAILABLE",
                details={"required_abi": "get_projection_bundle"},
            )

        def identity(value: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "document_epoch": int(value["document_epoch"]),
                "revision": int(value["revision"]),
                "generation": int(value["generation"]),
                "sha256": str(value["sha256"]),
            }

        with self.profiler.span("native.selector_preview_projection"):
            bundle = dict(projection_method(tenant_id, doc_id))
        (
            ordered_view,
            _latest_blocks_projection,
            folded_v2_projection,
            full_latest,
            _projection_source,
        ) = self._projection_material(bundle)
        observed = identity(ordered_view)
        expected = {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "document_epoch": expected_epoch,
            "revision": expected_revision,
            "generation": expected_generation,
            "sha256": expected_content_sha256,
        }
        if observed != expected:
            raise NativeConflict(
                "selector preview input differs from the authoritative snapshot",
                status=2,
                native_code="SELECTOR_PREVIEW_FENCE_CONFLICT",
                details={"expected": expected, "observed": observed},
            )
        base_text, ordered_patches_text = self._model_material(ordered_view)
        decision = self._cheap_geometry_view_trace(
            ordered_view=ordered_view,
            folded_v2=folded_v2_projection,
            full_latest=full_latest,
            base_text=base_text,
            ordered_patches_text=ordered_patches_text,
            business_question=str(question_contract["business_question"]),
            question_boundary_known=bool(question_contract["protocol_known"]),
        )

        # Re-read only the native snapshot bundle.  This is still read-only and
        # catches a Patch/Rebase that raced the bounded selector computation.
        with self.profiler.span("native.selector_preview_fence_verify"):
            verified_bundle = dict(projection_method(tenant_id, doc_id))
        verified_view = self._projection_material(verified_bundle)[0]
        verified = identity(verified_view)
        if verified != observed:
            raise NativeConflict(
                "document changed while selector preview was computed",
                status=2,
                native_code="SELECTOR_PREVIEW_STALE",
                details={"preview_snapshot": observed, "current_snapshot": verified},
            )

        selected_view = {
            "ORDERED_AFTER_ONLY": "ORDERED",
            "FOLDED_UPDATES_V2": "FOLDED_UPDATES_V2",
            "FULL_LATEST": "FULL_LATEST",
        }[str(decision["selected_view"])]
        return {
            "schema": "rockskv.demo.selector-preview.v1",
            "status": "PREVIEW_NOT_EXECUTED",
            "source_type": "LIVE",
            "document": observed,
            "requested_view": "AUTO",
            "selected_view": selected_view,
            "selection_reason": decision["selection_reason"],
            "representation_selector": decision,
            "question_contract": question_contract,
            "execution": {
                "model_called": False,
                "prompt_rendered": False,
                "candidate_tokenization_calls": 0,
                "cache_status_rpc_calls": 0,
                "kv_built": False,
                "owner_mutated": False,
                "generation_mutated": False,
                "maintenance_action": None,
            },
        }

    @profiled("service.hypothetical_rebase_preview")
    def preview_hypothetical_rebase(
        self,
        tenant_id: str,
        doc_id: str,
        question: str,
        *,
        expected_epoch: int,
        expected_revision: int,
        expected_generation: int,
        expected_content_sha256: str,
        apc_cache_salt: str,
        max_completion_tokens: int = 32,
    ) -> dict[str, Any]:
        """Preview prompt geometry after a prospective CPU-first Rebase.

        This is deliberately not a cache warm-up and not a maintenance API.
        It derives the hypothetical empty-history generation from one fenced
        native snapshot and invokes only DaseR's side-effect-free tokenizer
        preview.  No native write, Owner allocation, KV build, or store RPC is
        permitted by this path.
        """

        self._require_open()
        if not isinstance(apc_cache_salt, str) or not apc_cache_salt:
            raise TypeError("apc_cache_salt must be non-empty text")
        if (
            isinstance(max_completion_tokens, bool)
            or not isinstance(max_completion_tokens, int)
            or max_completion_tokens < 1
        ):
            raise TypeError("max_completion_tokens must be positive")
        projection_method = getattr(self.store, "get_projection_bundle", None)
        daser = self._require_daser()
        preview_method = getattr(daser, "prompt_preview", None)
        if not callable(projection_method) or not callable(preview_method):
            raise NativeUnsupported(
                "prospective Rebase preview requires native bundle and DaseR preview",
                status=7,
                native_code="V39_HYPOTHETICAL_PREVIEW_UNAVAILABLE",
            )
        with self.profiler.span("native.hypothetical_rebase_projection"):
            bundle = dict(projection_method(tenant_id, doc_id))
        ordered, _latest, folded, full, source = self._projection_material(bundle)
        observed = {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "document_epoch": int(ordered["document_epoch"]),
            "revision": int(ordered["revision"]),
            "generation": int(ordered["generation"]),
            "sha256": str(ordered["sha256"]),
        }
        expected = {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "document_epoch": expected_epoch,
            "revision": expected_revision,
            "generation": expected_generation,
            "sha256": expected_content_sha256,
        }
        if observed != expected:
            raise NativeConflict(
                "hypothetical Rebase preview input differs from native snapshot",
                status=2,
                native_code="V39_HYPOTHETICAL_PREVIEW_FENCE_CONFLICT",
                details={"expected": expected, "observed": observed},
            )
        latest_text = _utf8(
            _decode_base64(full["content_base64"], "content_base64"),
            "content_base64",
        )
        hypothetical = {
            **source,
            "generation": expected_generation + 1,
            "base_revision": expected_revision,
            "revision": expected_revision,
            "sha256": expected_content_sha256,
        }
        generation_parameters = {
            **self._ANALYSIS_GENERATION_PARAMETERS,
            "max_tokens": max_completion_tokens,
            "cache_salt": apc_cache_salt,
        }
        previews: dict[str, Any] = {}
        for name, representation, kind in (
            ("FULL_LATEST", "FULL", "FULL_LATEST"),
            ("ORDERED_AFTER_ONLY", "DELTA", "ORDERED"),
        ):
            owner = self._identity_for_representation(
                hypothetical, representation
            ).to_owner()
            raw = dict(
                preview_method(
                    owner=owner,
                    base_text=latest_text,
                    ordered_patches_text="[]",
                    question=question,
                    representation_kind=kind,
                    return_prompt_token_ids=True,
                    generation_parameters=generation_parameters,
                )
            )
            if (
                raw.get("owner_side_effects") is not False
                or raw.get("cache_io_side_effects") is not False
            ):
                raise NativeUnsupported(
                    "hypothetical preview reported side effects",
                    status=7,
                    native_code="V39_HYPOTHETICAL_PREVIEW_SIDE_EFFECT",
                )
            previews[name] = raw
        base_text, patches_text = self._model_material(ordered)
        current_specs: list[tuple[str, Mapping[str, Any], str, str, str, str | None]] = [
            ("FULL_LATEST", full, "FULL", "FULL_LATEST", latest_text, None),
            ("ORDERED_AFTER_ONLY", ordered, "DELTA", "ORDERED", base_text, None),
        ]
        if (
            folded.get("status") == "SUPPORTED"
            and isinstance(folded.get("oracle"), Mapping)
            and folded["oracle"].get("verified") is True
        ):
            current_specs.append(
                (
                    "FOLDED_UPDATES_V2",
                    source,
                    "FOLDED",
                    "FOLDED_UPDATES_V2",
                    base_text,
                    self._folded_v2_prompt_material(folded, source),
                )
            )
        current_previews: dict[str, Any] = {}
        for name, material_source, representation, kind, material_base, overlay in current_specs:
            owner = self._identity_for_representation(
                material_source, representation
            ).to_owner()
            raw = dict(
                preview_method(
                    owner=owner,
                    base_text=material_base,
                    ordered_patches_text=(
                        patches_text if name == "ORDERED_AFTER_ONLY" else "[]"
                    ),
                    question=question,
                    representation_kind=kind,
                    folded_updates_text=overlay,
                    return_prompt_token_ids=True,
                    generation_parameters=generation_parameters,
                )
            )
            if (
                raw.get("owner_side_effects") is not False
                or raw.get("cache_io_side_effects") is not False
            ):
                raise NativeUnsupported(
                    "current representation preview reported side effects",
                    status=7,
                    native_code="V39_CURRENT_PREVIEW_SIDE_EFFECT",
                )
            current_previews[name] = raw
        verified = self._projection_material(
            dict(projection_method(tenant_id, doc_id))
        )[0]
        if self._analysis_identity(verified) != self._analysis_identity(ordered):
            raise NativeConflict(
                "document changed during hypothetical Rebase preview",
                status=2,
                native_code="V39_HYPOTHETICAL_PREVIEW_STALE",
            )
        return {
            "schema": "rockskv.v39.hypothetical-rebase-preview.v1",
            "status": "PREVIEW_NOT_EXECUTED",
            "source": observed,
            "hypothetical": {
                "document_epoch": expected_epoch,
                "revision": expected_revision,
                "generation": expected_generation + 1,
                "base_revision": expected_revision,
                "sha256": expected_content_sha256,
                "patch_count": 0,
            },
            "previews": previews,
            "current_previews": current_previews,
            "folded_oracle_verified": (
                folded.get("status") == "SUPPORTED"
                and isinstance(folded.get("oracle"), Mapping)
                and folded["oracle"].get("verified") is True
            ),
            "execution": {
                "native_writes": 0,
                "owner_mutations": 0,
                "cache_io": False,
                "kv_built": False,
                "generation_mutated": False,
                "maintenance_action": None,
            },
        }

    @profiled("service.analyze")
    def analyze(
        self,
        tenant_id: str,
        doc_id: str,
        question: str,
        mode: str = "auto",
        compare_full: bool = False,
        output_mode: str | None = None,
        output_schema: Mapping[str, Any] | None = None,
        use_kv_cache: bool = True,
        external_load: bool | None = None,
        external_store: bool | None = None,
        external_wait_for_store: bool = False,
        external_store_view_guard: str | None = None,
        max_completion_tokens: int | None = None,
        apc_cache_salt: str | None = None,
        return_prompt_token_ids: bool = False,
        profile_request_id: str | None = None,
        business_question: str | None = None,
        answer_protocol: str | None = None,
        source_locator_mode: str = "NONE",
        diagnostic_views: bool = True,
        selector_cost_calibration: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        allowed_modes = {
            "auto",
            "auto_folded_delete_recovery",
            "auto_cache_aware",
            "auto_exact_preview_legacy",
            "auto_shadow_apc_v39",
            "delta",
            "full",
            "ordered",
            "latest_blocks",
            "folded",
            "folded_updates_v2",
            "full_latest",
        }
        if mode not in allowed_modes:
            raise TypeError(
                "mode must be auto, auto_folded_delete_recovery, auto_cache_aware, auto_exact_preview_legacy, delta, full, ordered, latest_blocks, "
                "folded, folded_updates_v2, or full_latest"
            )
        if not isinstance(use_kv_cache, bool):
            raise TypeError("use_kv_cache must be boolean")
        if external_load is not None and not isinstance(external_load, bool):
            raise TypeError("external_load must be boolean or None")
        if external_store is not None and not isinstance(external_store, bool):
            raise TypeError("external_store must be boolean or None")
        if not isinstance(external_wait_for_store, bool):
            raise TypeError("external_wait_for_store must be boolean")
        if external_store_view_guard not in {None, "FOLDED_STABLE_PREFIX"}:
            raise TypeError(
                "external_store_view_guard must be FOLDED_STABLE_PREFIX or None"
            )
        if not isinstance(return_prompt_token_ids, bool):
            raise TypeError("return_prompt_token_ids must be boolean")
        if not isinstance(diagnostic_views, bool):
            raise TypeError("diagnostic_views must be boolean")
        if selector_cost_calibration is not None and (
            mode not in {"auto_cache_aware", "auto_shadow_apc_v39"}
            or not isinstance(selector_cost_calibration, Mapping)
        ):
            raise TypeError(
                "selector_cost_calibration is restricted to auto_cache_aware"
            )
        if source_locator_mode not in {"NONE", "STRUCTURAL", "EXACT_EVIDENCE"}:
            raise TypeError("unsupported source_locator_mode")
        if profile_request_id is not None and (
            not isinstance(profile_request_id, str)
            or not profile_request_id
            or len(profile_request_id) > 256
            or "\x00" in profile_request_id
        ):
            raise TypeError(
                "profile_request_id must be a non-empty string of at most 256 "
                "characters without NUL"
            )
        load_external = use_kv_cache if external_load is None else external_load
        store_external = use_kv_cache if external_store is None else external_store
        if load_external and not use_kv_cache:
            # A cache-disabled control cannot load external KV.  Reject the
            # contradictory call instead of silently changing the experiment.
            raise TypeError("external_load requires use_kv_cache")
        if store_external and not use_kv_cache:
            raise TypeError("external_store requires use_kv_cache")
        if external_wait_for_store and not store_external:
            raise TypeError("external_wait_for_store requires external_store")
        if external_store_view_guard is not None and not store_external:
            raise TypeError("external_store_view_guard requires external_store")
        if max_completion_tokens is not None and (
            isinstance(max_completion_tokens, bool)
            or not isinstance(max_completion_tokens, int)
            or not 1 <= max_completion_tokens <= 256
        ):
            raise TypeError("max_completion_tokens must be an integer in [1, 256] or None")
        if apc_cache_salt is not None and (
            not isinstance(apc_cache_salt, str)
            or not apc_cache_salt
            or len(apc_cache_salt) > 128
            or "\x00" in apc_cache_salt
        ):
            raise TypeError(
                "apc_cache_salt must be a non-empty string of at most 128 "
                "characters without NUL"
            )
        if (
            use_kv_cache
            and self.eager_cache_salt is not None
            and apc_cache_salt != self.eager_cache_salt
        ):
            raise TypeError(
                "apc_cache_salt must match the service eager cache namespace"
            )
        if output_schema is not None or output_mode not in {None, "natural"}:
            raise NativeUnsupported(
                "the first native DaseR path supports natural output only",
                status=7,
                native_code="OUTPUT_CONTRACT_UNSUPPORTED",
                details={"output_mode": output_mode},
            )
        question_contract = resolve_question_contract(
            question,
            business_question=business_question,
            answer_protocol=answer_protocol,
        )
        daser = self._require_daser()

        requested_view = {
            "auto": "AUTO",
            "auto_folded_delete_recovery": "AUTO",
            "auto_cache_aware": "AUTO",
            "auto_exact_preview_legacy": "AUTO",
            "auto_shadow_apc_v39": "AUTO",
            "delta": "ORDERED",
            "ordered": "ORDERED",
            "full": "FULL_LATEST",
            "full_latest": "FULL_LATEST",
            "latest_blocks": "LATEST_BLOCKS",
            "folded": "FOLDED_UPDATES_V2",
            "folded_updates_v2": "FOLDED_UPDATES_V2",
        }[mode]
        bundle: dict[str, Any] | None = None
        latest_blocks_projection: dict[str, Any] | None = None
        folded_v2_projection: dict[str, Any] | None = None
        projection_source: dict[str, Any] | None = None
        projection_method = getattr(self.store, "get_projection_bundle", None)
        if callable(projection_method):
            with self.profiler.span("native.get_projection_bundle"):
                bundle = dict(projection_method(tenant_id, doc_id))
            with self.profiler.span("service.projection_material"):
                (
                    initial_view,
                    latest_blocks_projection,
                    folded_v2_projection,
                    full_latest,
                    projection_source,
                ) = self._projection_material(bundle)
            view = initial_view
            projection_read_path = "NATIVE_SINGLE_SNAPSHOT_BUNDLE"
        else:
            initial_view = self.store.get_inference_view(tenant_id, doc_id)
            view = initial_view
            full_latest = None
            projection_read_path = "LEGACY_BOUNDED_PAIR"
            if requested_view in {"LATEST_BLOCKS", "FOLDED_UPDATES_V2"}:
                raise NativeUnsupported(
                    "native library does not expose requested V2 projections",
                    status=7,
                    native_code="NATIVE_PROJECTION_BUNDLE_UNAVAILABLE",
                    details={"required_abi": "get_projection_bundle"},
                )

        verified_risk_reasons = [
            "DELETE_PATCH_HISTORICAL_DELTA_COUNTEREXAMPLE"
            for patch in initial_view.get("ordered_patches", [])
            if isinstance(patch, Mapping)
            and str(patch.get("kind", "")).lower() == "delete"
        ][:1]
        auto_full_fallback = mode in {
            "auto",
            "auto_exact_preview_legacy",
        } and bool(verified_risk_reasons)
        latest_blocks_fallback: dict[str, Any] | None = None
        folded_v2_fallback: dict[str, Any] | None = None
        if requested_view == "LATEST_BLOCKS":
            assert latest_blocks_projection is not None
            status = latest_blocks_projection.get("status")
            if status == "UNSUPPORTED":
                fallback = latest_blocks_projection.get("fallback")
                if not isinstance(fallback, Mapping):
                    raise TypeError(
                        "unsupported LATEST_BLOCKS projection lacks fallback"
                    )
                latest_blocks_fallback = dict(fallback)
            elif status != "SUPPORTED":
                raise TypeError("LATEST_BLOCKS projection has an invalid status")
        if requested_view == "FOLDED_UPDATES_V2":
            assert folded_v2_projection is not None
            status = folded_v2_projection.get("status")
            if status == "UNSUPPORTED":
                fallback = folded_v2_projection.get("fallback")
                if not isinstance(fallback, Mapping):
                    raise TypeError(
                        "unsupported FOLDED_UPDATES_V2 projection lacks fallback"
                    )
                folded_v2_fallback = dict(fallback)
            elif status != "SUPPORTED":
                raise TypeError(
                    "FOLDED_UPDATES_V2 projection has an invalid status"
                )

        if (
            bundle is None
            and (requested_view == "FULL_LATEST" or compare_full or auto_full_fallback)
        ):
            view, full_latest = self._coherent_analysis_pair(tenant_id, doc_id)
        with self.profiler.span("service.model_material"):
            delta_base, delta_patches = self._model_material(view)

        quality_selector: dict[str, Any] | None = None
        if (
            requested_view == "AUTO"
            and bundle is not None
            and folded_v2_projection is not None
            and full_latest is not None
            and projection_source is not None
        ):
            if mode in {"auto_exact_preview_legacy", "auto_shadow_apc_v39"}:
                quality_selector = self._quality_aware_view_trace(
                    ordered_view=view,
                    folded_v2=folded_v2_projection,
                    full_latest=full_latest,
                    projection_source=projection_source,
                    base_text=delta_base,
                    ordered_patches_text=delta_patches,
                    question=question,
                    business_question=str(question_contract["business_question"]),
                    question_boundary_known=bool(question_contract["protocol_known"]),
                    max_completion_tokens=max_completion_tokens,
                    apc_cache_salt=apc_cache_salt,
                    source_locator_mode=source_locator_mode,
                    exact_token_ids=mode == "auto_shadow_apc_v39",
                    all_legal_candidates=mode == "auto_shadow_apc_v39",
                )
                if mode == "auto_shadow_apc_v39":
                    calibration = dict(selector_cost_calibration or {})
                    capacity = calibration.get("apc_capacity_tokens")
                    if capacity != 1281 * 16:
                        raise NativeUnsupported(
                            "V39 exact selector requires the frozen 20,496-token APC",
                            status=7,
                            native_code="V39_APC_CAPACITY_MISMATCH",
                        )
                    if apc_cache_salt is None or self.compute_signature is None:
                        raise NativeUnsupported(
                            "V39 exact selector requires cache salt and compute identity",
                            status=7,
                            native_code="V39_CACHE_IDENTITY_INCOMPLETE",
                        )
                    with self._observation_lock:
                        if self._v39_shadow is None:
                            self._v39_shadow = ShadowAPC(
                                capacity_blocks=1281, block_size=16
                            )
                        candidate_ids = quality_selector.pop(
                            "_candidate_token_ids", {}
                        )
                        summary = (
                            folded_v2_projection.get("summary")
                            if isinstance(folded_v2_projection, Mapping)
                            else None
                        )
                        tokens_per_byte = float(
                            calibration.get("tokens_per_byte", 0.25)
                        )
                        latest_bytes = int(
                            full_latest.get("size_bytes")
                            or len(
                                _decode_base64(
                                    full_latest["content_base64"],
                                    "content_base64",
                                )
                            )
                        )
                        ordered_visible = len(delta_patches.encode("utf-8"))
                        folded_visible = int(
                            (summary or {}).get(
                                "effective_current_bytes",
                                (summary or {}).get("effective_change_bytes", 0),
                            )
                            or 0
                        )
                        effective = folded_v2_projection.get("effective_updates")
                        first_change = min(
                            (
                                int(row["base_start_byte"])
                                for row in effective
                                if isinstance(row, Mapping)
                                and isinstance(row.get("base_start_byte"), int)
                            ),
                            default=0,
                        ) if isinstance(effective, list) else 0
                        future = {
                            RequestView.FULL_LATEST.value: max(
                                0,
                                int(round(tokens_per_byte * (latest_bytes - first_change))),
                            ),
                            RequestView.ORDERED_AFTER_ONLY.value: max(
                                1, int(round(tokens_per_byte * ordered_visible))
                            ),
                            RequestView.FOLDED_UPDATES_V2.value: max(
                                1, int(round(tokens_per_byte * folded_visible))
                            ),
                        }
                        history_key = (
                            tenant_id,
                            doc_id,
                            int(view["document_epoch"]),
                        )
                        exact = select_request_view_v39_exact(
                            quality_decision=quality_selector,
                            candidate_token_ids=candidate_ids,
                            shadow=self._v39_shadow,
                            cache_salt=apc_cache_salt,
                            compute_identity=self.compute_signature,
                            cost_calibration=calibration,
                            future_remaining_prefill_tokens=future,
                            patch_count=len(view.get("ordered_patches", [])),
                            incumbent_view=self._v39_last_view.get(history_key),
                        )
                        # Token sequences are used for identity verification and
                        # shadow prediction only; public evidence records their
                        # stable SHA and size, not millions of duplicated IDs.
                        for preview in quality_selector.get("previews", {}).values():
                            if isinstance(preview, dict):
                                preview.pop("prompt_token_ids", None)
                        exact["_candidate_token_ids"] = candidate_ids
                        quality_selector = exact
            else:
                recent_observation = None
                if mode == "auto_cache_aware":
                    history_key = (
                        tenant_id,
                        doc_id,
                        int(view["document_epoch"]),
                    )
                    with self._observation_lock:
                        prior = self._cache_aware_history.get(history_key)
                        if prior is not None:
                            recent_observation = dict(prior)
                            capacity = (
                                selector_cost_calibration or {}
                            ).get("apc_capacity_tokens")
                            intervening = sum(
                                prompt
                                for sequence, key, prompt
                                in self._cache_aware_requests
                                if sequence > int(prior["sequence"])
                                and key != history_key
                            )
                            recent_observation.update(
                                cache_state=(
                                    "COLD_ESTIMATED"
                                    if isinstance(capacity, int)
                                    and not isinstance(capacity, bool)
                                    and intervening >= capacity
                                    else "HOT_ESTIMATED"
                                    if not intervening
                                    or isinstance(capacity, int)
                                    and not isinstance(capacity, bool)
                                    and intervening < capacity
                                    else "UNKNOWN"
                                ),
                                intervening_prompt_tokens=intervening,
                                cache_state_source=(
                                    "COMPLETED_REQUEST_FOOTPRINT_ESTIMATE"
                                ),
                            )
                quality_selector = self._cheap_geometry_view_trace(
                    ordered_view=view,
                    folded_v2=folded_v2_projection,
                    full_latest=full_latest,
                    base_text=delta_base,
                    ordered_patches_text=delta_patches,
                    business_question=str(question_contract["business_question"]),
                    question_boundary_known=bool(question_contract["protocol_known"]),
                    allow_folded_delete_recovery=(
                        mode
                        in {
                            "auto_folded_delete_recovery",
                            "auto_cache_aware",
                        }
                    ),
                    cache_aware=mode == "auto_cache_aware",
                    recent_observation=recent_observation,
                    cost_calibration=selector_cost_calibration,
                )

        joint_policy: dict[str, Any] | None = None
        if bundle is not None and (
            diagnostic_views or requested_view == "AUTO" and quality_selector is None
        ):
            assert latest_blocks_projection is not None
            assert folded_v2_projection is not None
            assert full_latest is not None
            joint_policy = self._ec4_joint_policy_trace(
                bundle=bundle,
                ordered_view=view,
                latest_blocks=latest_blocks_projection,
                folded_v2=folded_v2_projection,
                full_latest=full_latest,
                requested_view=requested_view,
                verified_risk_reasons=verified_risk_reasons,
            )

        if requested_view == "FULL_LATEST" or auto_full_fallback:
            selected = "full_latest"
        elif requested_view == "LATEST_BLOCKS":
            selected = (
                "full_latest"
                if latest_blocks_fallback is not None
                else "latest_blocks"
            )
        elif requested_view == "FOLDED_UPDATES_V2":
            selected = (
                "full_latest" if folded_v2_fallback is not None else "folded"
            )
        else:
            selected = "ordered"
        # A verified semantic counterexample is a correctness fence, not one
        # more cost-policy input.  In particular, the view policy must never
        # overwrite the explicit FULL fallback selected for a delete patch.
        if requested_view == "AUTO" and quality_selector is not None:
            selected = {
                "ORDERED_AFTER_ONLY": "ordered",
                "FOLDED_UPDATES_V2": "folded",
                "FULL_LATEST": "full_latest",
            }[str(quality_selector["selected_view"])]
        elif (
            requested_view == "AUTO"
            and joint_policy is not None
            and not auto_full_fallback
        ):
            policy_selected = joint_policy["view"]["selected_representation"]
            selected = {
                "ORDERED": "ordered",
                "LATEST_BLOCKS": "latest_blocks",
                "FOLDED_UPDATES_V2": "folded",
                "FULL_LATEST": "full_latest",
            }.get(policy_selected, selected)

        def representation_material(
            selected_view: str,
        ) -> tuple[str, str, Mapping[str, Any], str, str, dict[str, Any]]:
            """Resolve one representation without touching Owner/cache state."""

            infer_options: dict[str, Any] = {}
            if selected_view == "ordered":
                base_text = delta_base
                patches_text = delta_patches
                owner_source = view
                representation = "DELTA"
                representation_kind = "ORDERED"
            elif selected_view == "latest_blocks":
                assert latest_blocks_projection is not None
                assert projection_source is not None
                base_text = delta_base
                patches_text = "[]"
                owner_source = projection_source
                representation = "LATEST_BLOCKS"
                representation_kind = "LATEST_BLOCKS"
                infer_options["latest_blocks_text"] = (
                    self._latest_blocks_prompt_material(
                        latest_blocks_projection, projection_source
                    )
                )
            elif selected_view == "folded":
                assert folded_v2_projection is not None
                assert projection_source is not None
                base_text = delta_base
                patches_text = "[]"
                owner_source = projection_source
                representation = "FOLDED"
                representation_kind = "FOLDED_UPDATES_V2"
                infer_options["folded_updates_text"] = (
                    self._folded_v2_prompt_material(
                        folded_v2_projection, projection_source
                    )
                )
            elif selected_view == "full_latest":
                assert full_latest is not None
                base_text = _utf8(
                    _decode_base64(
                        full_latest["content_base64"], "content_base64"
                    ),
                    "content_base64",
                )
                patches_text = "[]"
                owner_source = full_latest
                representation = "FULL"
                representation_kind = "FULL_LATEST"
            else:  # pragma: no cover - selected is closed above
                raise AssertionError(
                    f"unknown selected representation: {selected_view}"
                )
            if source_locator_mode != "NONE":
                assert full_latest is not None
                infer_options["source_locator_mode"] = source_locator_mode
                infer_options["authoritative_latest_text"] = _utf8(
                    _decode_base64(
                        full_latest["content_base64"], "content_base64"
                    ),
                    "content_base64",
                )
            return (
                base_text,
                patches_text,
                owner_source,
                representation,
                representation_kind,
                infer_options,
            )

        def generation_parameters() -> dict[str, Any]:
            parameters = dict(self._ANALYSIS_GENERATION_PARAMETERS)
            if max_completion_tokens is not None:
                parameters["max_tokens"] = max_completion_tokens
            if apc_cache_salt is not None:
                # Salt partitions cache keys but is not model-visible.
                parameters["cache_salt"] = apc_cache_salt
            return parameters

        # CPU preparation is request/source-bound, never a KV permission.
        # The existing source-identity comparison under the native inference
        # lease below remains mandatory, even for a successfully prepared view.
        prepared_binding: dict[str, Any] | None = None
        prepared_previews: dict[str, dict[str, Any]] = {}
        if getattr(daser, "prepared_prompt_reuse", False):
            prepared_binding = {
                "request_id": profile_request_id or secrets.token_hex(16),
                "tenant_id": tenant_id, "doc_id": doc_id,
                "epoch": int(view["document_epoch"]),
                "revision": int(view["revision"]),
                "generation": int(view["generation"]),
                "source_sha256": str(view["sha256"]),
            }
        runtime_context_guard: dict[str, Any] | None = None
        if mode not in {"auto_exact_preview_legacy", "auto_shadow_apc_v39"} and selected in {"ordered", "folded"}:
            # Guard AUTO's selected view and explicit ORDERED/FOLDED before
            # Owner or KV side effects. LATEST_BLOCKS has a separate renderer
            # contract and is not one of these two fixed-view baselines.
            preview_method = getattr(daser, "prompt_preview", None)
            if not callable(preview_method):
                raise NativeUnsupported(
                    "selected-view context safety requires DaseR prompt preview",
                    status=7,
                    native_code="DASER_PROMPT_PREVIEW_UNAVAILABLE",
                    details={"selected_view": selected},
                )

            runtime_previews: dict[str, dict[str, Any]] = {}

            def preview_runtime(selected_view: str) -> dict[str, Any]:
                (
                    material_base,
                    material_patches,
                    material_owner,
                    material_representation,
                    material_kind,
                    material_options,
                ) = representation_material(selected_view)
                identity = self._identity_for_representation(
                    material_owner, material_representation
                )
                prepare_options = (
                    {"prepared_binding": prepared_binding}
                    if prepared_binding is not None else {}
                )
                preview = dict(
                    preview_method(
                        owner=identity.to_owner(),
                        base_text=material_base,
                        ordered_patches_text=material_patches,
                        question=question,
                        representation_kind=material_kind,
                        return_prompt_token_ids=False,
                        generation_parameters=generation_parameters(),
                        **prepare_options,
                        **material_options,
                    )
                )
                required = preview.get("required_tokens")
                maximum = preview.get("max_model_len")
                valid = bool(
                    preview.get("schema") == require_external_dependency()
                    and preview.get("representation_kind") == material_kind
                    and preview.get("owner_side_effects") is False
                    and preview.get("cache_io_side_effects") is False
                    and type(required) is int
                    and type(maximum) is int
                    and required >= 0
                    and maximum > 0
                )
                if not valid:
                    raise NativeUnsupported(
                        "DaseR runtime context preview failed its contract",
                        status=7,
                        native_code="DASER_PROMPT_PREVIEW_INVALID",
                        details={"representation_kind": material_kind},
                    )
                observed = {
                    key: preview.get(key)
                    for key in (
                        "schema",
                        "representation_kind",
                        "renderer_version",
                        "prompt_tokens",
                        "required_tokens",
                        "max_model_len",
                        "context_fits",
                        "prompt_token_ids_sha256",
                        "prompt_preparation",
                        "timing_ms",
                        "owner_side_effects",
                        "cache_io_side_effects",
                    )
                }
                observed["context_fits"] = required <= maximum
                if prepared_binding is not None and preview.get("prepared_handle"):
                    prepared_previews[selected_view] = {
                        "prepared_binding": prepared_binding,
                        "prepared_handle": preview["prepared_handle"],
                        "prepared_token_sha256": preview["prompt_token_ids_sha256"],
                    }
                runtime_previews[
                    {
                        "ordered": RequestView.ORDERED_AFTER_ONLY.value,
                        "folded": RequestView.FOLDED_UPDATES_V2.value,
                        "full_latest": RequestView.FULL_LATEST.value,
                    }[selected_view]
                ] = observed
                return observed

            originally_selected = selected
            selected_preview = preview_runtime(selected)
            if not selected_preview["context_fits"]:
                full_preview = preview_runtime("full_latest")
                if not full_preview["context_fits"]:
                    raise NativeUnsupported(
                        "no AUTO representation fits the runtime context",
                        status=7,
                        native_code="ALL_REPRESENTATIONS_CONTEXT_LIMIT_EXCEEDED",
                        details={"previews": runtime_previews},
                    )
                selected = "full_latest"
            runtime_context_guard = {
                "schema": "rockskv.runtime-context-guard.v1",
                "status": (
                    "FULL_FALLBACK_APPLIED"
                    if selected != originally_selected
                    else "SELECTED_VIEW_FITS"
                ),
                "original_selected_view": originally_selected,
                "executed_view": selected,
                "preview_calls": len(runtime_previews),
                "previews": runtime_previews,
                "owner_side_effects": False,
                "cache_io_side_effects": False,
            }
            if quality_selector is not None:
                quality_selector["runtime_context_guard"] = runtime_context_guard
                quality_selector["runtime_selected_before_context_guard"] = {
                    "ordered": RequestView.ORDERED_AFTER_ONLY.value,
                    "folded": RequestView.FOLDED_UPDATES_V2.value,
                    "full_latest": RequestView.FULL_LATEST.value,
                }[originally_selected]
                quality_selector["selected_view"] = {
                    "ordered": RequestView.ORDERED_AFTER_ONLY.value,
                    "folded": RequestView.FOLDED_UPDATES_V2.value,
                    "full_latest": RequestView.FULL_LATEST.value,
                }[selected]
                if selected != originally_selected:
                    quality_selector["selection_reason"] = (
                        "FULL_RUNTIME_CONTEXT_FALLBACK"
                    )
                quality_selector["previews"] = runtime_previews

        cost_aware_shadow: dict[str, Any] | None = None
        shadow_history_key = (
            tenant_id,
            doc_id,
            int(view["document_epoch"]),
        )
        if quality_selector is not None and mode == "auto_exact_preview_legacy":
            with self._observation_lock:
                prior_query_history = tuple(
                    self._shadow_query_history.get(shadow_history_key, ())
                )
            cost_aware_shadow = build_cost_snapshot(
                selector=quality_selector,
                document={
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "epoch": int(view["document_epoch"]),
                    "generation": int(view["generation"]),
                    "revision": int(view["revision"]),
                    "sha256": str(view["sha256"]),
                },
                prior_query_monotonic_ns=prior_query_history,
            )

        def execute(
            selected: str,
        ) -> tuple[CacheTaskIdentity, dict[str, Any], dict[str, Any] | None]:
            (
                base_text,
                patches_text,
                owner_source,
                representation,
                representation_kind,
                infer_options,
            ) = representation_material(selected)
            effective_store_external = store_external
            store_guard_status = "NOT_CONFIGURED"
            if external_store_view_guard == "FOLDED_STABLE_PREFIX":
                if representation == "FOLDED":
                    store_guard_status = "ALLOWED_FINAL_FOLDED_STABLE_PREFIX"
                else:
                    effective_store_external = False
                    store_guard_status = "BYPASSED_FINAL_VIEW_NOT_FOLDED"
            store_guard_rejected = bool(
                store_external and not effective_store_external
            )
            effective_use_kv_cache = bool(
                use_kv_cache
                and (
                    not store_guard_rejected
                    or load_external
                    or effective_store_external
                )
            )
            if not effective_use_kv_cache:
                # The owner-shaped request identity is required by DaseR's
                # fenced inference API, but this control must not discover,
                # refresh, supersede, or publish any cache owner.
                identity = self._identity_for_representation(
                    owner_source, representation
                )
                incarnation_transition = None
            shared_identity: CacheTaskIdentity | None = None
            shared_incarnation_transition: dict[str, Any] | None = None

            with self._external_inference_lease(tenant_id, doc_id) as leased_view:
                if leased_view is not None:
                    leased_identity = self._analysis_identity(leased_view)
                    owner_identity = self._analysis_identity(owner_source)
                    if leased_identity != owner_identity:
                        raise NativeConflict(
                            "document changed before the inference lease was acquired",
                            status=2,
                            native_code="ANALYSIS_LEASE_IDENTITY_CHANGED",
                            details={
                                "leased_identity": list(leased_identity),
                                "owner_source_identity": list(owner_identity),
                            },
                        )
                if effective_use_kv_cache:
                    # Allocate or supersede the durable owner only after the
                    # native generation/revision fence is held.  Otherwise a
                    # concurrent Patch can commit between ledger allocation
                    # and lease admission, leaving an obsolete owner outside
                    # that Patch's retirement snapshot.
                    identity, incarnation_transition, _, _ = (
                        self._ensure_cache_identity_for_build(
                            owner_source,
                            representation,
                            force_rebuild=False,
                        )
                    )
                    self.tasks.cancel_stale(identity)
                    self._track_owner(owner_source, identity, representation)
                    if representation == "FOLDED" and (
                        load_external or effective_store_external
                    ):
                        (
                            shared_identity,
                            shared_incarnation_transition,
                            _,
                            _,
                        ) = self._ensure_cache_identity_for_build(
                            owner_source,
                            self._FOLDED_STABLE_BASE_REPRESENTATION,
                            force_rebuild=False,
                        )
                        self.tasks.cancel_stale(shared_identity)
                        self._track_owner(
                            owner_source,
                            shared_identity,
                            self._FOLDED_STABLE_BASE_REPRESENTATION,
                        )
                with self.tasks.foreground():
                    result = daser.infer(
                        owner=identity.to_owner(),
                        shared_prefix_owner=(
                            shared_identity.to_owner()
                            if shared_identity is not None
                            else None
                        ),
                        base_text=base_text,
                        ordered_patches_text=patches_text,
                        question=question,
                        representation_kind=representation_kind,
                        store_prefix=effective_store_external,
                        wait_for_store=(
                            external_wait_for_store and effective_store_external
                        ),
                        use_kv_cache=load_external,
                        return_prompt_token_ids=(
                            return_prompt_token_ids
                            or mode == "auto_shadow_apc_v39"
                        ),
                        generation_parameters=generation_parameters(),
                        **prepared_previews.get(selected, {}),
                        **infer_options,
                    )
                result["stable_base_physical_owner"] = (
                    {
                        "identity": shared_identity.to_owner(),
                        "representation": self._FOLDED_STABLE_BASE_REPRESENTATION,
                        "authority": "PHYSICAL_REFERENCE_ONLY",
                        "incarnation_transition": shared_incarnation_transition,
                    }
                    if shared_identity is not None
                    else None
                )
                result["external_load_admission"] = {
                    "decision": "LOAD_ALLOWED" if load_external else "SKIP_LOAD_PREFILL",
                    "store_prefix": effective_store_external,
                    "external_store_requested": store_external,
                }
                cache_admission = {
                    "mode": (
                        "LOAD_STORE"
                        if load_external and effective_store_external
                        else "LOAD_ONLY"
                        if load_external
                        else "STORE_ONLY"
                        if effective_store_external
                        else "BYPASS"
                    ),
                    "owner_tracking": effective_use_kv_cache,
                    "load": load_external,
                    "store": effective_store_external,
                    "wait_for_store": bool(
                        external_wait_for_store and effective_store_external
                    ),
                    "true_bypass": not effective_use_kv_cache,
                }
                if external_store_view_guard is not None:
                    cache_admission.update(
                        {
                            "requested_store": store_external,
                            "store_view_guard": external_store_view_guard,
                            "store_view_guard_status": store_guard_status,
                        }
                    )
                result["external_cache_admission"] = cache_admission
                if effective_use_kv_cache:
                    self._record_cache_observation(identity, result, owner_source)
                return identity, result, incarnation_transition

        identity, result, incarnation_transition = execute(selected)
        if mode == "auto_shadow_apc_v39":
            assert quality_selector is not None
            selected_view = {
                "ordered": RequestView.ORDERED_AFTER_ONLY.value,
                "folded": RequestView.FOLDED_UPDATES_V2.value,
                "full_latest": RequestView.FULL_LATEST.value,
            }[selected]
            candidate_ids = quality_selector.pop("_candidate_token_ids", {})
            expected_ids = candidate_ids.get(selected_view)
            actual_ids = result.get("prompt_token_ids")
            if not isinstance(expected_ids, list) or actual_ids != expected_ids:
                raise NativeConflict(
                    "V39 selected prompt differs from its exact preview",
                    status=2,
                    native_code="V39_SELECTED_PROMPT_IDENTITY_CHANGED",
                    details={"selected_view": selected_view},
                )
            completion = result.get("completion_tokens")
            with self._observation_lock:
                assert self._v39_shadow is not None
                receipt = self._v39_shadow.observe_completed(
                    actual_ids,
                    str(apc_cache_salt),
                    str(self.compute_signature),
                    completion if type(completion) is int else None,
                    profile_request_id
                    or "v39:" + hashlib.sha256(
                        json.dumps(
                            [tenant_id, doc_id, view["revision"], time.time_ns()]
                        ).encode()
                    ).hexdigest(),
                    metadata={
                        "tenant_id": tenant_id,
                        "doc_id": doc_id,
                        "epoch": int(view["document_epoch"]),
                        "generation": int(view["generation"]),
                        "revision": int(view["revision"]),
                        "selected_view": selected_view,
                    },
                )
                history_key = (
                    tenant_id,
                    doc_id,
                    int(view["document_epoch"]),
                )
                self._v39_last_view[history_key] = selected_view
                self._v39_last_view.move_to_end(history_key)
                while len(self._v39_last_view) > 1024:
                    self._v39_last_view.popitem(last=False)
            predicted = quality_selector["candidate_costs_ms"][selected_view][
                "reusable_prefix_tokens_shadow"
            ]
            quality_selector["shadow_apc"] = {
                "predicted_prefix_tokens": predicted,
                "observe_receipt": receipt,
                "actual_apc_accepted_tokens": "ATTACHED_BY_REQUEST_METRICS_WINDOW",
                "prediction_error_tokens": "ATTACHED_BY_REQUEST_METRICS_WINDOW",
                "estimated": True,
            }
            if return_prompt_token_ids:
                quality_selector["candidate_prompt_token_ids"] = candidate_ids
            quality_selector["selected_prompt_identity_verified"] = True
            if not return_prompt_token_ids:
                result.pop("prompt_token_ids", None)
        if mode == "auto_cache_aware":
            history_key = (
                tenant_id,
                doc_id,
                int(view["document_epoch"]),
            )
            selected_view = {
                "ordered": RequestView.ORDERED_AFTER_ONLY.value,
                "folded": RequestView.FOLDED_UPDATES_V2.value,
                "full_latest": RequestView.FULL_LATEST.value,
            }[selected]
            prompt_tokens = result.get("prompt_tokens")
            if type(prompt_tokens) is int and prompt_tokens > 0:
                with self._observation_lock:
                    self._cache_aware_sequence += 1
                    previous = self._cache_aware_history.get(history_key)
                    completed = (
                        int(previous.get("completed_requests", 0)) + 1
                        if previous is not None
                        else 1
                    )
                    observation = {
                        "selected_view": selected_view,
                        "revision": int(view["revision"]),
                        "generation": int(view["generation"]),
                        "prompt_tokens": prompt_tokens,
                        "service_ms": result.get("latency_ms"),
                        "completed_requests": completed,
                        "sequence": self._cache_aware_sequence,
                        "cache_state": "HOT_ESTIMATED",
                    }
                    self._cache_aware_history[history_key] = observation
                    self._cache_aware_history.move_to_end(history_key)
                    while len(self._cache_aware_history) > 1024:
                        self._cache_aware_history.popitem(last=False)
                    self._cache_aware_requests.append(
                        (
                            self._cache_aware_sequence,
                            history_key,
                            prompt_tokens,
                        )
                    )
        if cost_aware_shadow is not None:
            completed_at = time.perf_counter_ns()
            with self._observation_lock:
                history = self._shadow_query_history.setdefault(
                    shadow_history_key, []
                )
                history.append(completed_at)
                del history[:-64]
                self._shadow_query_history.move_to_end(shadow_history_key)
                while len(self._shadow_query_history) > 1024:
                    self._shadow_query_history.popitem(last=False)
        if quality_selector is not None:
            selector_view = {
                "ordered": RequestView.ORDERED_AFTER_ONLY.value,
                "folded": RequestView.FOLDED_UPDATES_V2.value,
                "full_latest": RequestView.FULL_LATEST.value,
            }.get(selected)
            previews = quality_selector.get("previews")
            if mode == "auto_shadow_apc_v39":
                nested = quality_selector.get("quality_selector")
                previews = (
                    nested.get("previews")
                    if isinstance(nested, Mapping)
                    else None
                )
            expected = (
                previews.get(selector_view)
                if isinstance(previews, Mapping) and selector_view is not None
                else None
            )
            if mode == "auto_exact_preview_legacy" and not isinstance(
                expected, Mapping
            ):
                raise NativeConflict(
                    "selected AUTO representation lacks an exact preview identity",
                    status=2,
                    native_code="SELECTED_PROMPT_PREVIEW_MISSING",
                    details={"selected_view": selector_view},
                )
            if isinstance(expected, Mapping):
                mismatches = {
                    field: {"preview": expected.get(field), "infer": result.get(field)}
                    for field in (
                        "prompt_tokens",
                        "prompt_token_ids_sha256",
                        "renderer_version",
                    )
                    if expected.get(field) != result.get(field)
                }
                if mismatches:
                    raise NativeConflict(
                        "selected prompt differs between preview and inference",
                        status=2,
                        native_code="SELECTED_PROMPT_IDENTITY_CHANGED",
                        details={
                            "selected_view": selector_view,
                            "mismatches": mismatches,
                        },
                    )
            quality_selector["selected_prompt_identity_verified"] = (
                mode == "auto_shadow_apc_v39"
                or isinstance(expected, Mapping)
            )
            quality_selector["selected_runtime_prompt_identity"] = {
                field: result.get(field)
                for field in (
                    "prompt_tokens",
                    "prompt_token_ids_sha256",
                    "renderer_version",
                )
            }
            quality_selector["selected_prompt_preparation"] = result.get(
                "prompt_preparation"
            )
        if joint_policy is not None:
            joint_policy["view"]["observed_after_selection"] = {
                "selected_representation": {
                    "ordered": "ORDERED",
                    "latest_blocks": "LATEST_BLOCKS",
                    "folded": "FOLDED_UPDATES_V2",
                    "full_latest": "FULL_LATEST",
                }[selected],
                "latency_ms": result.get("latency_ms"),
                "ttft_ms": result.get("ttft_ms"),
                "prompt_tokens": result.get("prompt_tokens"),
                "completion_tokens": result.get("completion_tokens"),
                "cache_hits": result.get("cache_hits"),
                "used_for_pre_execution_selection": False,
            }
        comparison: dict[str, Any] | None = None
        if compare_full:
            alternate = "ordered" if selected == "full_latest" else "full_latest"
            (
                alternate_identity,
                alternate_result,
                alternate_transition,
            ) = execute(alternate)
            legacy_comparison_labels = mode in {"auto", "delta", "full"}
            selected_label = (
                {"ordered": "delta", "full_latest": "full"}.get(
                    selected, selected
                )
                if legacy_comparison_labels
                else selected
            )
            alternate_label = (
                {"ordered": "delta", "full_latest": "full"}.get(
                    alternate, alternate
                )
                if legacy_comparison_labels
                else alternate
            )
            comparison = {
                selected_label: {
                    "owner": identity.to_owner(),
                    "cache_identity": self._cache_identity_metadata(identity),
                    "incarnation_transition": incarnation_transition,
                    "result": result,
                },
                alternate_label: {
                    "owner": alternate_identity.to_owner(),
                    "cache_identity": self._cache_identity_metadata(
                        alternate_identity
                    ),
                    "incarnation_transition": alternate_transition,
                    "result": alternate_result,
                },
            }
        if (
            runtime_context_guard is not None
            and runtime_context_guard["status"] == "FULL_FALLBACK_APPLIED"
        ):
            safety_fallback: dict[str, Any] | None = {
                "applied": True,
                "from": str(
                    runtime_context_guard["original_selected_view"]
                ).upper(),
                "to": "FULL_MATERIALIZED_REVISION",
                "reasons": ["RUNTIME_CONTEXT_LIMIT_EXCEEDED"],
                "details": runtime_context_guard,
                "performance_claim": "NONE_CORRECTNESS_FALLBACK",
            }
        elif latest_blocks_fallback is not None:
            safety_fallback: dict[str, Any] | None = {
                "applied": True,
                "from": "LATEST_BLOCKS",
                "to": "FULL_MATERIALIZED_REVISION",
                "reasons": [
                    str(
                        latest_blocks_fallback.get(
                            "reason_code", "LATEST_BLOCKS_UNSUPPORTED"
                        )
                    )
                ],
                "details": latest_blocks_fallback,
                "performance_claim": "NONE_CORRECTNESS_FALLBACK",
            }
        elif folded_v2_fallback is not None:
            safety_fallback = {
                "applied": True,
                "from": "FOLDED_UPDATES_V2",
                "to": "FULL_MATERIALIZED_REVISION",
                "reasons": [
                    str(
                        folded_v2_fallback.get(
                            "reason_code", "FOLDED_V2_UNSUPPORTED"
                        )
                    )
                ],
                "details": folded_v2_fallback,
                "performance_claim": "NONE_CORRECTNESS_FALLBACK",
            }
        elif auto_full_fallback:
            safety_fallback = {
                "applied": True,
                "from": "DELTA_BASE_PLUS_ORDERED_PATCHES",
                "to": "FULL_MATERIALIZED_REVISION",
                "reasons": verified_risk_reasons,
                "performance_claim": "NONE_CORRECTNESS_FALLBACK",
            }
        else:
            safety_fallback = None
        mode_name = {
            "ordered": "DELTA_BASE_PLUS_ORDERED_PATCHES",
            "latest_blocks": "BASE_PLUS_LATEST_AFFECTED_BLOCKS",
            "folded": "BASE_PLUS_FOLDED_CURRENT_EFFECTIVE_UPDATES_V2",
            "full_latest": "FULL_MATERIALIZED_REVISION",
        }[selected]
        return {
            **result,
            "schema": "rockskv.native.analysis.v2",
            "requested_mode": mode.upper(),
            "requested_view": requested_view,
            "selected_view": {
                "ordered": "ORDERED",
                "latest_blocks": "LATEST_BLOCKS",
                "folded": "FOLDED_UPDATES_V2",
                "full_latest": "FULL_LATEST",
            }[selected],
            "mode": mode_name,
            "owner": identity.to_owner(),
            "cache_identity": self._cache_identity_metadata(identity),
            "incarnation_transition": incarnation_transition,
            "safety_fallback": safety_fallback,
            "compare_full_requested": bool(compare_full),
            "compare_full_executed": bool(compare_full),
            "cache_control": self._cache_control_label(
                result.get("external_cache_admission")
            ),
            "comparison": comparison,
            "joint_policy": joint_policy,
            "representation_selector": quality_selector,
            "cost_aware_shadow": cost_aware_shadow,
            "question_contract": question_contract,
            "generation_parameters": {
                **self._ANALYSIS_GENERATION_PARAMETERS,
                **(
                    {"max_tokens": max_completion_tokens}
                    if max_completion_tokens is not None
                    else {}
                ),
                **(
                    {"cache_salt": apc_cache_salt}
                    if apc_cache_salt is not None
                    else {}
                ),
            },
            "apc_cache_salt_applied": apc_cache_salt is not None,
            "prompt_token_ids_exported": return_prompt_token_ids,
            "projection": {
                "read_path": projection_read_path,
                "bundle_schema": bundle.get("schema") if bundle is not None else None,
                "work_counters": (
                    dict(bundle["work_counters"])
                    if bundle is not None
                    and isinstance(bundle.get("work_counters"), Mapping)
                    else None
                ),
            },
            "document": {
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "epoch": identity.epoch,
                "generation": identity.generation,
                "revision": int(view["revision"]),
                "sha256": str(view["sha256"]),
                "ordered_patch_count": len(view.get("ordered_patches", [])),
            },
        }

    def _warm_operation(
        self,
        tenant_id: str,
        doc_id: str,
        source: Mapping[str, Any],
        identity: CacheTaskIdentity,
        base_text: str,
        patches_text: str,
    ) -> Mapping[str, Any]:
        with self._external_inference_lease(tenant_id, doc_id) as leased_view:
            if leased_view is not None:
                leased_epoch_generation = (
                    int(leased_view["document_epoch"]),
                    int(leased_view["generation"]),
                )
                expected_epoch_generation = (identity.epoch, identity.generation)
                leased_revision = int(leased_view["revision"])
                source_revision = int(source["revision"])
                if (
                    leased_epoch_generation != expected_epoch_generation
                    or leased_revision < source_revision
                    or (
                        leased_revision == source_revision
                        and str(leased_view["sha256"]) != str(source["sha256"])
                    )
                ):
                    raise NativeConflict(
                        "document changed before the cache warm lease was acquired",
                        status=2,
                        native_code="CACHE_WARM_LEASE_IDENTITY_CHANGED",
                        details={
                            "leased_epoch_generation": list(
                                leased_epoch_generation
                            ),
                            "expected_epoch_generation": list(
                                expected_epoch_generation
                            ),
                            "leased_revision": leased_revision,
                            "source_revision": source_revision,
                        },
                    )
            result = self._require_daser().infer(
                owner=identity.to_owner(),
                base_text=base_text,
                ordered_patches_text=patches_text,
                question="Warm this stable document prefix. Reply OK.",
                store_prefix=True,
                wait_for_store=True,
                use_kv_cache=True,
                generation_parameters={
                    "max_tokens": 1,
                    "temperature": 0.0,
                    **(
                        {"cache_salt": self.eager_cache_salt}
                        if self.eager_cache_salt is not None
                        else {}
                    ),
                },
            )
            return result

    def _publish_cache_observation(
        self,
        tenant_id: str,
        doc_id: str,
        identity: CacheTaskIdentity,
        result: Mapping[str, Any],
        source: Mapping[str, Any],
    ) -> None:
        """Publish a READY task result while the native handle is leased."""

        with self._external_inference_lease(tenant_id, doc_id):
            self._record_cache_observation(identity, result, source)

    def _record_cache_observation(
        self,
        identity: CacheTaskIdentity,
        result: Mapping[str, Any],
        source: Mapping[str, Any],
    ) -> bool:
        with self._lease_condition:
            if self._closed:
                return False
        source_identity = self._retirement_source_identity(source)
        owner_status = result.get("owner_status")
        with self._observation_lock:
            current = self._cache_observations.get(identity)
            if current is not None:
                current_source = current.get("source_identity")
                if isinstance(current_source, Mapping):
                    current_revision = int(current_source.get("revision", 0))
                    candidate_revision = int(source_identity["revision"])
                    if candidate_revision < current_revision:
                        return False
                    if candidate_revision == current_revision:
                        if str(source_identity["sha256"]) != str(
                            current_source.get("sha256")
                        ):
                            return False
                        current_status = current.get("owner_status")
                        current_covered = (
                            current_status.get("covered_tokens")
                            if isinstance(current_status, Mapping)
                            else None
                        )
                        candidate_covered = (
                            owner_status.get("covered_tokens")
                            if isinstance(owner_status, Mapping)
                            else None
                        )
                        if (
                            isinstance(current_covered, int)
                            and not isinstance(current_covered, bool)
                            and current_covered >= 0
                            and (
                                not isinstance(candidate_covered, int)
                                or isinstance(candidate_covered, bool)
                                or candidate_covered < current_covered
                            )
                        ):
                            return False
            if isinstance(owner_status, Mapping):
                ledger_record = self.owner_ledger.record_remote(
                    identity, owner_status, source="infer-owner-status"
                )
                remote_audit = (
                    ledger_record.get("last_remote_status")
                    if isinstance(ledger_record, Mapping)
                    else None
                )
                if not isinstance(remote_audit, Mapping) or not remote_audit.get(
                    "authoritative_transition_applied", False
                ):
                    # A late ACTIVE response must not resurrect a RELEASED
                    # owner (or overwrite a newer backend/fence) in the
                    # in-memory policy observation after the durable ledger
                    # rejected that transition.
                    return False
            self._cache_observations[identity] = {
                "observed_ns": time.time_ns(),
                "source_identity": source_identity,
                "owner_status": result.get("owner_status"),
                "cache_hits": result.get("cache_hits", []),
                "stable_prefix_tokens": result.get("stable_prefix_tokens"),
            }
        return True

    def _schedule_cache_task(
        self,
        identity: CacheTaskIdentity,
        work_artifact: str,
        tenant_id: str,
        doc_id: str,
        source: Mapping[str, Any],
        operation: Callable[[], Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Admit optional Eager work without changing a durable CPU outcome."""

        try:
            task = self.tasks.schedule(
                identity,
                operation,
                work_artifact=work_artifact,
                on_ready=lambda result: self._publish_cache_observation(
                    tenant_id, doc_id, identity, result, source
                ),
            )
        except (NativeBusy, NativeStoreClosed) as exc:
            return {
                "schema": "revkv.native.cache-task-admission.v1",
                "identity": identity.to_owner(),
                "state": "DEFERRED",
                "admitted": False,
                "reason": str(exc.code),
                "error": exc.to_dict(),
            }
        admitted = dict(task)
        admitted["admitted"] = True
        return admitted

    def prepare_cache(
        self, tenant_id: str, doc_id: str, force_rebuild: bool = False
    ) -> dict[str, Any]:
        self._require_daser()
        view = self.store.get_inference_view(tenant_id, doc_id)
        identity, transition, remote, remote_error = (
            self._ensure_cache_identity_for_build(
                view,
                "DELTA",
                force_rebuild=force_rebuild,
            )
        )
        base_text, patches_text = self._model_material(view)
        work_artifact = self._cache_work_artifact(
            view, "DELTA", base_text, patches_text, self.eager_cache_salt
        )
        stale = self.tasks.cancel_stale(
            identity, work_artifact=work_artifact
        )
        invalidated: dict[str, Any] | None = None
        remote_ready = (
            isinstance(remote, Mapping)
            and str(remote.get("state", "")).upper() == "ACTIVE"
            and not remote.get("missing_chunk_keys")
        )
        local_task = self.tasks.status(identity, work_artifact=work_artifact)
        if (
            not remote_ready
            and isinstance(local_task, Mapping)
            and local_task.get("state") == "READY"
        ):
            invalidated = self.tasks.invalidate(
                identity, work_artifact=work_artifact
            )
        task = self._schedule_cache_task(
            identity,
            work_artifact,
            tenant_id,
            doc_id,
            view,
            lambda: self._warm_operation(
                tenant_id,
                doc_id,
                view,
                identity,
                base_text,
                patches_text,
            ),
        )
        return {
            "schema": "revkv.native.cache-prepare.v1",
            "policy": "EAGER_EXPLICIT" if self.rebuild_policy == "lazy" else "EAGER",
            "cache_identity": self._cache_identity_metadata(identity),
            "incarnation_transition": transition,
            "task": task,
            "work_artifact": work_artifact,
            "stale_tasks": stale,
            "invalidated_task": (
                transition.get("invalidated_task")
                if transition is not None
                else invalidated
            ),
            "remote_status_before_schedule": remote,
            "remote_status_error": remote_error,
        }

    @staticmethod
    def _accepted_durable_remote_status(
        durable_record: Mapping[str, Any] | None,
        remote_observation: Mapping[str, Any] | None,
        *,
        transition_applied: bool,
    ) -> dict[str, Any] | None:
        """Project only lifecycle evidence accepted by OwnerLedger.

        A rejected live response remains useful audit evidence, but its state,
        fence, backend epoch, and coverage cannot drive product decisions.
        OwnerLedger's monotonic row is the authority after every observation.
        """

        if not isinstance(durable_record, Mapping):
            return None
        if transition_applied and isinstance(remote_observation, Mapping):
            return dict(remote_observation)
        state = str(durable_record.get("lifecycle_state", "")).upper()
        if not state:
            return None
        accepted: dict[str, Any] = {"state": state}
        fence = durable_record.get("fence")
        if isinstance(fence, int) and not isinstance(fence, bool) and fence >= 0:
            accepted["fence"] = fence
        backend_epoch = durable_record.get("backend_epoch")
        if isinstance(backend_epoch, str) and backend_epoch:
            accepted["backend_epoch"] = backend_epoch
        return accepted

    def cache_status(
        self,
        tenant_id: str,
        doc_id: str,
        *,
        representation: str = "DELTA",
    ) -> dict[str, Any]:
        daser = self._require_daser()
        view = self.store.get_inference_view(tenant_id, doc_id)
        normalized = representation.upper()
        identity_builders = {
            "DELTA": self._cache_identity,
            "FULL": self._full_cache_identity,
            "LATEST_BLOCKS": self._latest_blocks_cache_identity,
            "FOLDED": self._folded_v2_cache_identity,
            self._FOLDED_STABLE_BASE_REPRESENTATION: (
                self._folded_stable_base_identity
            ),
        }
        if normalized not in identity_builders:
            raise TypeError(
                "representation must be DELTA, FULL, LATEST_BLOCKS, FOLDED, "
                "or STABLE_BASE_FOLDED"
            )
        identity = identity_builders[normalized](view)
        self._track_owner(view, identity, normalized)
        task = self.tasks.status(identity)
        remote: dict[str, Any] | None = None
        accepted_remote: dict[str, Any] | None = None
        transition_applied = False
        remote_state = "MISSING"
        try:
            remote = daser.status(identity.to_owner())
            durable_record = self.owner_ledger.record_remote(
                identity, remote, source="cache-status"
            )
            audit = (
                durable_record.get("last_remote_status")
                if isinstance(durable_record, Mapping)
                else None
            )
            transition_applied = bool(
                isinstance(audit, Mapping)
                and audit.get("authoritative_transition_applied", False)
            )
            accepted_remote = self._accepted_durable_remote_status(
                durable_record,
                remote,
                transition_applied=transition_applied,
            )
        except DaseRError as exc:
            if exc.details.get("status_code") != 404:
                remote = {"error": exc.to_dict()}
                durable_record = self.owner_ledger.record_unavailable(
                    identity, exc.to_dict(), source="cache-status"
                )
            else:
                durable_record = self.owner_ledger.record_missing(
                    identity, exc.to_dict(), source="cache-status"
                )
            accepted_remote = self._accepted_durable_remote_status(
                durable_record,
                None,
                transition_applied=False,
            )
        if accepted_remote is not None:
            remote_state = str(accepted_remote.get("state", "UNKNOWN")).upper()
        return {
            "schema": "revkv.native.cache-status.v1",
            "identity": identity.to_owner(),
            "cache_identity": self._cache_identity_metadata(identity),
            "policy": self.rebuild_policy.upper(),
            "representation": normalized,
            "state": remote_state,
            "owner": remote,
            "accepted_owner": accepted_remote,
            "remote_transition_applied": transition_applied,
            "task": task,
            "last_observation": self._cache_observation(identity),
        }

    def _cache_observation(
        self, identity: CacheTaskIdentity
    ) -> dict[str, Any] | None:
        with self._observation_lock:
            value = self._cache_observations.get(identity)
            return None if value is None else dict(value)

    @staticmethod
    def _retirement_error(exc: Exception) -> dict[str, Any]:
        if hasattr(exc, "to_dict") and callable(exc.to_dict):
            value = exc.to_dict()
            if isinstance(value, Mapping):
                return dict(value)
        return {
            "error": str(getattr(exc, "code", type(exc).__name__)),
            "message": str(exc),
        }

    @staticmethod
    def _retirement_missing(exc: Exception) -> bool:
        return isinstance(exc, DaseRError) and exc.details.get("status_code") == 404

    def _retirement_record_remote(
        self,
        identity: CacheTaskIdentity,
        status: Mapping[str, Any],
        *,
        source: str,
    ) -> dict[str, Any] | None:
        """Persist worker evidence only while the native handle is available."""

        with self._retirement_persistence_lock:
            if not self._retirement_persistence_open:
                return None
            record = self.owner_ledger.record_remote(
                identity, status, source=source
            )
            return None if record is None else dict(record)

    @staticmethod
    def _durable_retirement_state(
        record: Mapping[str, Any] | None,
        *,
        source: str,
    ) -> str:
        """Return only the lifecycle accepted by the monotonic owner ledger."""

        if not isinstance(record, Mapping):
            raise NativeStoreClosed(
                "owner retirement evidence could not be persisted"
            )
        state = str(record.get("lifecycle_state", "")).upper()
        if state not in {"ACTIVE", "RECOVERED", "RETIRING", "RETIRED", "RELEASED"}:
            raise DaseRError(
                "durable owner ledger has no actionable retirement state",
                source=source,
                durable_state=state or "MISSING",
            )
        return state

    @staticmethod
    def _durable_retirement_fence(record: Mapping[str, Any]) -> int:
        fence = record.get("fence")
        if isinstance(fence, bool) or not isinstance(fence, int) or fence < 0:
            raise DaseRError(
                "durable active owner is missing a valid retirement fence",
                durable_state=str(record.get("lifecycle_state", "")).upper(),
            )
        return fence

    def _retirement_record_error(
        self,
        identity: CacheTaskIdentity,
        error: Mapping[str, Any],
        *,
        source: str,
        missing: bool,
    ) -> bool:
        with self._retirement_persistence_lock:
            if not self._retirement_persistence_open:
                return False
            if missing:
                self.owner_ledger.record_missing(identity, error, source=source)
            else:
                self.owner_ledger.record_unavailable(identity, error, source=source)
            return True

    def _retirement_finalize_outboxes(self) -> int:
        with self._retirement_persistence_lock:
            if not self._retirement_persistence_open:
                return 0
            return self._finalize_ready_outboxes()

    def _retirement_attempt(self, identity: CacheTaskIdentity) -> dict[str, Any]:
        """Advance one exact owner as far as its current claims permit."""

        daser = self._require_daser()
        owner = identity.to_owner()
        retired: dict[str, Any] | None = None
        drained: dict[str, Any] | None = None
        released: dict[str, Any] | None = None
        missing_owner_fenced = False
        try:
            status = daser.status(owner)
        except DaseRError as exc:
            if not self._retirement_missing(exc):
                raise
            # DaseR registry v3 accepts retire for an absent exact identity and
            # persists a terminal tombstone.  This closes the crash window in
            # which a store was admitted before RevKV committed retirement but
            # had not attached its owner before DaseR restarted.  A 404 must
            # therefore not remain an indefinitely revivable pending state.
            # A just-late attach in this cold registry starts at fence 1.  Do
            # not reuse a fence observed under an older backend epoch.
            retired = daser.retire(owner, 1)
            durable = self._retirement_record_remote(
                identity, retired, source="retirement-retire-missing-owner"
            )
            state = self._durable_retirement_state(
                durable, source="retirement-retire-missing-owner"
            )
            missing_owner_fenced = True
        else:
            durable = self._retirement_record_remote(
                identity, status, source="retirement-status"
            )
            state = self._durable_retirement_state(
                durable, source="retirement-status"
            )

        if state in {"ACTIVE", "RECOVERED"}:
            assert durable is not None
            retired = daser.retire(
                owner, self._durable_retirement_fence(durable)
            )
            durable = self._retirement_record_remote(
                identity, retired, source="retirement-retire"
            )
            state = self._durable_retirement_state(
                durable, source="retirement-retire"
            )
        if state == "RETIRING":
            drained = daser.drain(owner)
            durable = self._retirement_record_remote(
                identity, drained, source="retirement-drain"
            )
            state = self._durable_retirement_state(
                durable, source="retirement-drain"
            )
        if state == "RETIRED":
            released = daser.release(owner)
            durable = self._retirement_record_remote(
                identity, released, source="retirement-release"
            )
            state = self._durable_retirement_state(
                durable, source="retirement-release"
            )
        elif state == "RELEASED":
            release_evidence = (
                durable.get("release_evidence")
                if isinstance(durable, Mapping)
                else None
            )
            released = (
                dict(release_evidence)
                if isinstance(release_evidence, Mapping)
                else released
            )
        if state not in {"RETIRING", "RELEASED"}:
            raise DaseRError(
                "DaseR returned an unsupported owner retirement state",
                state=state or "MISSING",
            )
        return {
            "retired": retired,
            "drained": drained,
            "released": released,
            "last_state": state,
            "complete": state == "RELEASED",
            "missing_owner_fenced": missing_owner_fenced,
        }

    @staticmethod
    def _merge_retirement_outcome(
        event: dict[str, Any], outcome: Mapping[str, Any]
    ) -> None:
        for field in ("retired", "drained", "released"):
            value = outcome.get(field)
            if value is not None:
                event[field] = value
        event["last_state"] = outcome.get("last_state")

    def _ensure_retirement_thread_locked(self) -> None:
        if self._retirement_thread is not None and self._retirement_thread.is_alive():
            return
        thread = threading.Thread(
            target=self._retirement_loop,
            name="revkv-owner-retirement",
            daemon=True,
        )
        self._retirement_thread = thread
        thread.start()

    def _queue_retirement(
        self, identity: CacheTaskIdentity, event: dict[str, Any]
    ) -> bool:
        with self._retirement_condition:
            if self._retirement_stop:
                event["compensation"] = {
                    "state": "SERVICE_CLOSING",
                    "attempts": 0,
                }
                return False
            existing = self._pending_retirements.get(identity)
            if existing is not None:
                event["compensation"] = {
                    "state": "DEDUPLICATED_PENDING",
                    "attempts": int(
                        existing["event"].get("compensation", {}).get("attempts", 0)
                    ),
                }
                return False
            event["compensation"] = {"state": "PENDING", "attempts": 0}
            self._pending_retirements[identity] = {
                "event": event,
                "delay_seconds": self._RETIREMENT_INITIAL_RETRY_SECONDS,
                "next_attempt": time.monotonic()
                + self._RETIREMENT_INITIAL_RETRY_SECONDS,
            }
            self._ensure_retirement_thread_locked()
            self._retirement_condition.notify_all()
            return True

    def _claim_pending_retirement_for_gc(
        self, identity: CacheTaskIdentity
    ) -> dict[str, Any]:
        """Atomically transfer a retry-window retirement to product GC.

        The worker owns an identity from the instant it selects a due record
        until it has recorded the outcome.  Product GC may claim only a
        queued, non-in-flight record.  This makes the executor visible and
        prevents an idempotent remote API from hiding two concurrent callers.
        """

        with self._retirement_condition:
            record = self._pending_retirements.get(identity)
            if identity in self._retirement_inflight:
                attempts = 0
                if record is not None:
                    attempts = int(
                        record["event"].get("compensation", {}).get(
                            "attempts", 0
                        )
                    )
                return {
                    "state": "BACKGROUND_IN_FLIGHT",
                    "claimed": False,
                    "prior_attempts": attempts,
                    "executor": "BACKGROUND_COMPENSATION",
                }
            if record is None:
                return {
                    "state": "NO_PENDING_RETRY",
                    "claimed": False,
                    "prior_attempts": 0,
                    "executor": None,
                }

            self._pending_retirements.pop(identity, None)
            event = record["event"]
            compensation = event.setdefault("compensation", {})
            attempts = int(compensation.get("attempts", 0))
            claimed_at_ns = time.time_ns()
            compensation.update(
                {
                    "state": "CLAIMED_BY_PRODUCT_GC",
                    "claimed_at_ns": claimed_at_ns,
                    "claimed_by": "PRODUCT_GC_FOREGROUND",
                }
            )
            self._retirement_condition.notify_all()
            return {
                "state": "CLAIMED_PENDING_RETRY",
                "claimed": True,
                "prior_attempts": attempts,
                "claimed_at_ns": claimed_at_ns,
                "executor": "PRODUCT_GC_FOREGROUND",
            }

    @profiled("service.wait_for_retirement_settlement")
    def wait_for_retirement_settlement(
        self, *, timeout_seconds: float = 30.0
    ) -> dict[str, Any]:
        """Wait for owned background retirements without issuing remote work.

        This is an observability/closeout barrier, not part of Rebase's
        foreground durability contract.  The worker remains the sole remote
        executor; callers merely wait on its condition and receive an explicit
        incomplete result at the deadline.
        """

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or float(timeout_seconds) < 0
        ):
            raise TypeError("timeout_seconds must be finite and nonnegative")
        self._require_open()
        started = time.monotonic()
        deadline = started + float(timeout_seconds)
        with self._retirement_condition:
            initial_pending = len(self._pending_retirements)
            initial_inflight = len(self._retirement_inflight)
            while self._pending_retirements or self._retirement_inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._retirement_condition.wait(timeout=remaining)
            pending = [
                identity.to_owner() for identity in self._pending_retirements
            ]
            inflight = [
                identity.to_owner() for identity in self._retirement_inflight
            ]
        return {
            "schema": "revkv.native.retirement-settlement.v1",
            "settled": not pending and not inflight,
            "wait_ms": (time.monotonic() - started) * 1000.0,
            "initial_pending": initial_pending,
            "initial_inflight": initial_inflight,
            "pending": pending,
            "inflight": inflight,
        }

    def _retirement_loop(self) -> None:
        """Retry exact owner drain/release without sharing the Eager lane."""

        while True:
            with self._retirement_condition:
                while not self._retirement_stop and not self._pending_retirements:
                    self._retirement_condition.wait()
                if self._retirement_stop:
                    return
                identity, record = min(
                    self._pending_retirements.items(),
                    key=lambda item: float(item[1]["next_attempt"]),
                )
                wait_seconds = float(record["next_attempt"]) - time.monotonic()
                if wait_seconds > 0:
                    self._retirement_condition.wait(timeout=wait_seconds)
                    continue
                self._retirement_inflight.add(identity)

            outcome: dict[str, Any] | None = None
            error: Exception | None = None
            finalize_outboxes = False
            try:
                outcome = self._retirement_attempt(identity)
            except Exception as exc:  # noqa: BLE001 - recorded retry state
                error = exc

            with self._retirement_condition:
                self._retirement_inflight.discard(identity)
                current = self._pending_retirements.get(identity)
                if current is not record:
                    self._retirement_condition.notify_all()
                    continue
                event = record["event"]
                compensation = event.setdefault("compensation", {})
                compensation["attempts"] = int(compensation.get("attempts", 0)) + 1
                compensation["last_attempt_ns"] = time.time_ns()
                if error is not None and self._retirement_missing(error):
                    event["status"] = "RETIREMENT_PENDING_MISSING_FENCE"
                    event["error"] = self._retirement_error(error)
                    self._retirement_record_error(
                        identity,
                        event["error"],
                        source="retirement-compensation",
                        missing=True,
                    )
                    compensation["state"] = "RETRY_WAIT_MISSING_FENCE"
                elif error is not None:
                    event["error"] = self._retirement_error(error)
                    self._retirement_record_error(
                        identity,
                        event["error"],
                        source="retirement-compensation",
                        missing=False,
                    )
                    compensation["state"] = "RETRY_WAIT"
                else:
                    assert outcome is not None
                    self._merge_retirement_outcome(event, outcome)
                    event.pop("error", None)
                    if bool(outcome.get("complete")):
                        event["status"] = "RELEASED"
                        compensation["state"] = "COMPLETE_RELEASED"
                        self._pending_retirements.pop(identity, None)
                        finalize_outboxes = True
                    else:
                        compensation["state"] = "RETRY_WAIT"
                if identity in self._pending_retirements:
                    delay = min(
                        self._RETIREMENT_MAX_RETRY_SECONDS,
                        float(record["delay_seconds"]) * 2,
                    )
                    record["delay_seconds"] = delay
                    record["next_attempt"] = time.monotonic() + delay
                self._retirement_condition.notify_all()
            if finalize_outboxes:
                with suppress(Exception):
                    self._retirement_finalize_outboxes()

    @profiled("service.retire_owner_if_present")
    def _retire_owner_if_present(
        self,
        identity: CacheTaskIdentity,
        *,
        reason: str = "SERVICE_LIFECYCLE",
        retirement_executor: str = "SYNCHRONOUS_LIFECYCLE_CALLER",
        foreground_claim: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.owner_ledger.request_retirement(identity, reason=reason)
        event: dict[str, Any] = {
            "identity": identity.to_owner(),
            "status": "RETIREMENT_ATTEMPTED",
            "retired": None,
            "drained": None,
            "released": None,
            "reason": reason,
            "retirement_executor": retirement_executor,
        }
        if foreground_claim is not None:
            event["foreground_claim"] = copy.deepcopy(dict(foreground_claim))
        retry = False
        try:
            outcome = self._retirement_attempt(identity)
            self._merge_retirement_outcome(event, outcome)
            if bool(outcome.get("complete")):
                event["status"] = "RELEASED"
            else:
                event["status"] = "RETIREMENT_PENDING"
                retry = True
        except Exception as exc:  # noqa: BLE001 - KV is optional after CPU publish
            event["error"] = self._retirement_error(exc)
            if self._retirement_missing(exc):
                event["status"] = "RETIREMENT_PENDING_MISSING_FENCE"
                retry = True
                self._retirement_record_error(
                    identity,
                    event["error"],
                    source="retirement-attempt",
                    missing=True,
                )
            else:
                event["status"] = "RETIREMENT_PENDING"
                retry = True
                self._retirement_record_error(
                    identity,
                    event["error"],
                    source="retirement-attempt",
                    missing=False,
                )
        with self._observation_lock:
            self._cache_observations.pop(identity, None)
        with self._retirement_condition:
            self._retirement_events.append(event)
        if retry:
            self._queue_retirement(identity, event)
        with self._retirement_persistence_lock:
            event["ledger_record"] = (
                self.owner_ledger.record(identity)
                if self._retirement_persistence_open
                else None
            )
        return copy.deepcopy(event)

    @profiled("service.defer_owner_retirement")
    def _defer_committed_owner_retirement(
        self,
        identity: CacheTaskIdentity,
        *,
        reason: str,
    ) -> dict[str, Any]:
        """Settle a durably committed generation retirement off-path.

        ``_resolve_owner_retirement_intents`` has already persisted COMMITTED
        against the exact old Generation before this method is called.  That
        row is the product reuse fence: new requests select the newly published
        Generation, and a reopen resumes this exact owner even if the process
        exits before the remote RPC.  DaseR's retire/drain/release then installs
        the remote fence and reclaims reference-counted chunks in the existing
        compensation worker.  No durability acknowledgement is moved behind
        the API response; only idempotent external settlement is deferred.
        """

        event: dict[str, Any] = {
            "identity": identity.to_owner(),
            "status": "RETIREMENT_QUEUED",
            "retired": None,
            "drained": None,
            "released": None,
            "reason": reason,
            "retirement_executor": "BACKGROUND_COMPENSATION",
            "durable_intent_state": "COMMITTED",
            "reuse_fence": "OLD_GENERATION_DURABLY_COMMITTED_STALE",
        }
        with self._observation_lock:
            self._cache_observations.pop(identity, None)
        with self._retirement_condition:
            self._retirement_events.append(event)
        queued = self._queue_retirement(identity, event)
        event["queued"] = queued
        return copy.deepcopy(event)

    def _close_retirement_compensation(self) -> dict[str, Any]:
        with self._retirement_condition:
            self._retirement_stop = True
            self._retirement_condition.notify_all()
            thread = self._retirement_thread
        if thread is not None:
            thread.join(timeout=self._RETIREMENT_CLOSE_WAIT_SECONDS)
        # An in-flight remote RPC may outlive the bounded close wait.  Fence
        # every worker persistence site under the same lock before the caller
        # closes RocksDB; the detached worker may finish its idempotent DaseR
        # operation, but cannot touch the native owner ledger afterwards.
        with self._retirement_persistence_lock:
            self._retirement_persistence_open = False
        with self._retirement_condition:
            pending = [identity.to_owner() for identity in self._pending_retirements]
            worker_alive = bool(thread is not None and thread.is_alive())
        return {
            "closed": True,
            "worker_alive_after_bounded_join": worker_alive,
            "worker_joined_before_store_close": not worker_alive,
            "worker_persistence_fenced_before_store_close": True,
            "pending_count": len(pending),
            "pending_identities": pending,
        }

    def _cpu_rebase(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        expectations: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist CPU Base first, then independently retire/rebuild KV."""

        rebase_started_ns = time.perf_counter_ns()
        self._require_open()
        expected_epoch = expectations.get("expected_epoch")
        if (
            isinstance(expected_epoch, bool)
            or not isinstance(expected_epoch, int)
            or expected_epoch < 1
        ):
            raise NativeInvalidArgument(
                "CPU rebase requires an explicit positive expected_epoch",
                status=1,
                native_code="DOCUMENT_EPOCH_REQUIRED",
                details={"expected_epoch": expected_epoch},
            )
        replay_started_ns = time.perf_counter_ns()
        replayed = self._cpu_rebase_replay(
            tenant_id, doc_id, request_id, expectations=expectations
        )
        replay_lookup_ms = (time.perf_counter_ns() - replay_started_ns) / 1e6
        if replayed is not None:
            return replayed
        source_read_started_ns = time.perf_counter_ns()
        before = self.store.get_inference_view(tenant_id, doc_id)
        source_read_ms = (time.perf_counter_ns() - source_read_started_ns) / 1e6
        source_validation_started_ns = time.perf_counter_ns()
        current_identity = {
            "expected_revision": int(before["revision"]),
            "expected_epoch": int(before["document_epoch"]),
            "expected_generation": int(before["generation"]),
        }
        for field, current in current_identity.items():
            if field not in expectations:
                continue
            expected = expectations[field]
            if (
                isinstance(expected, bool)
                or not isinstance(expected, int)
                or expected < 1
            ):
                raise NativeInvalidArgument(
                    f"{field} must be a positive integer",
                    status=1,
                    native_code="INVALID_REBASE_SOURCE_IDENTITY",
                    details={"field": field, "value": expected},
                )
            if expected != current:
                replayed = self._cpu_rebase_replay(
                    tenant_id, doc_id, request_id, expectations=expectations
                )
                if replayed is not None:
                    return replayed
                raise NativeConflict(
                    "rebase source identity is no longer current",
                    status=2,
                    native_code="REBASE_SOURCE_CONFLICT",
                    details={
                        **current_identity,
                        field: expected,
                        "conflicting_field": field,
                        "current_value": current,
                    },
                )
        native_expectations: dict[str, Any] = {
            **current_identity,
            "expected_content_sha256": str(before["sha256"]),
            "reason": "product-cpu-rebase",
        }
        native_expectations.update(dict(expectations))
        source_validation_ms = (
            time.perf_counter_ns() - source_validation_started_ns
        ) / 1e6
        old_identity: CacheTaskIdentity | None = None
        old_full_identity: CacheTaskIdentity | None = None
        old_latest_blocks_identity: CacheTaskIdentity | None = None
        old_folded_identity: CacheTaskIdentity | None = None
        old_folded_stable_base_identity: CacheTaskIdentity | None = None
        prepared: list[CacheTaskIdentity] = []
        owner_prepare_started_ns = time.perf_counter_ns()
        if self.daser is not None:
            recorded = self._recorded_owner_identities(
                before,
                (
                    "DELTA",
                    "FULL",
                    "LATEST_BLOCKS",
                    "FOLDED",
                    self._FOLDED_STABLE_BASE_REPRESENTATION,
                ),
            )
            old_identity = recorded.get("DELTA")
            old_full_identity = recorded.get("FULL")
            old_latest_blocks_identity = recorded.get("LATEST_BLOCKS")
            old_folded_identity = recorded.get("FOLDED")
            old_folded_stable_base_identity = recorded.get(
                self._FOLDED_STABLE_BASE_REPRESENTATION
            )
            for representation, recorded_identity in recorded.items():
                self._prepare_owner_retirement(
                    before,
                    recorded_identity,
                    representation,
                    reason="DOCUMENT_GENERATION_PUBLICATION_PREPARED",
                )
                prepared.append(recorded_identity)
        owner_prepare_ms = (time.perf_counter_ns() - owner_prepare_started_ns) / 1e6
        native_publish_started_ns = time.perf_counter_ns()
        try:
            with self.profiler.span(
                "native.rebase_document",
                {
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "source_revision": current_identity["expected_revision"],
                    "source_generation": current_identity["expected_generation"],
                },
            ):
                rebased = self.store.rebase_document(
                    tenant_id,
                    doc_id,
                    request_id,
                    **native_expectations,
                )
        except Exception:
            if prepared:
                self._resolve_owner_retirement_intents(
                    prepared,
                    committed_reason="DOCUMENT_GENERATION_SUPERSEDED_AFTER_ERROR",
                    abort_reason="REBASE_PUBLICATION_FAILED_OWNER_STILL_CURRENT",
                )
            raise
        native_publish_ms = (
            time.perf_counter_ns() - native_publish_started_ns
        ) / 1e6
        post_read_started_ns = time.perf_counter_ns()
        after = self.store.get_inference_view(tenant_id, doc_id)
        post_read_ms = (time.perf_counter_ns() - post_read_started_ns) / 1e6
        generation_changed = int(after["generation"]) != int(before["generation"])
        owner_resolution_started_ns = time.perf_counter_ns()
        resolutions = (
            self._resolve_owner_retirement_intents(
                prepared,
                committed_reason="DOCUMENT_GENERATION_SUPERSEDED",
                abort_reason="REBASE_IDEMPOTENT_OWNER_STILL_CURRENT",
            )
            if prepared
            else {}
        )
        owner_resolution_ms = (
            time.perf_counter_ns() - owner_resolution_started_ns
        ) / 1e6
        result: dict[str, Any] = {
            **rebased,
            "schema": "revkv.native.compact.v1",
            "cpu_base_published": generation_changed,
            "old_generation": int(before["generation"]),
            "new_generation": int(after["generation"]),
            "after_identity": {
                "document_epoch": int(after["document_epoch"]),
                "revision": int(after["revision"]),
                "generation": int(after["generation"]),
                "sha256": str(after["sha256"]),
            },
            "kv_policy": self.rebuild_policy.upper(),
            "cache_retirement": None,
            "full_cache_retirement": None,
            "latest_blocks_cache_retirement": None,
            "folded_cache_retirement": None,
            "folded_stable_base_cache_retirement": None,
            "cache_task": None,
            "owner_intent_resolution": {
                identity.key: outcome for identity, outcome in resolutions.items()
            },
        }
        lifecycle_started_ns = time.perf_counter_ns()
        if generation_changed and self.daser is not None:
            new_identity = self._cache_identity(after)
            self.tasks.cancel_stale(new_identity)
            if resolutions.get(old_identity) == "COMMITTED_STALE":
                result["cache_retirement"] = self._defer_committed_owner_retirement(
                    old_identity,
                    reason="DOCUMENT_GENERATION_SUPERSEDED",
                )
            if resolutions.get(old_full_identity) == "COMMITTED_STALE":
                result["full_cache_retirement"] = (
                    self._defer_committed_owner_retirement(
                        old_full_identity,
                        reason="DOCUMENT_GENERATION_SUPERSEDED",
                    )
                )
            if (
                old_latest_blocks_identity is not None
                and resolutions.get(old_latest_blocks_identity)
                == "COMMITTED_STALE"
            ):
                result["latest_blocks_cache_retirement"] = (
                    self._defer_committed_owner_retirement(
                        old_latest_blocks_identity,
                        reason="DOCUMENT_GENERATION_SUPERSEDED",
                    )
                )
            if (
                old_folded_identity is not None
                and resolutions.get(old_folded_identity) == "COMMITTED_STALE"
            ):
                result["folded_cache_retirement"] = (
                    self._defer_committed_owner_retirement(
                        old_folded_identity,
                        reason="DOCUMENT_GENERATION_SUPERSEDED",
                    )
                )
            if (
                old_folded_stable_base_identity is not None
                and resolutions.get(old_folded_stable_base_identity)
                == "COMMITTED_STALE"
            ):
                result["folded_stable_base_cache_retirement"] = (
                    self._defer_committed_owner_retirement(
                        old_folded_stable_base_identity,
                        reason="DOCUMENT_GENERATION_SUPERSEDED",
                    )
                )
            result["retirement_settlement"] = (
                "BACKGROUND_AFTER_DURABLE_COMMITTED_OWNER_FENCE"
            )
            if self.rebuild_policy == "eager":
                self._track_owner(after, new_identity, "DELTA")
                base_text, patches_text = self._model_material(after)
                work_artifact = self._cache_work_artifact(
                    after, "DELTA", base_text, patches_text, self.eager_cache_salt
                )
                result["cache_task"] = self._schedule_cache_task(
                    new_identity,
                    work_artifact,
                    tenant_id,
                    doc_id,
                    after,
                    lambda: self._warm_operation(
                        tenant_id,
                        doc_id,
                        after,
                        new_identity,
                        base_text,
                        patches_text,
                    ),
                )
        lifecycle_ms = (time.perf_counter_ns() - lifecycle_started_ns) / 1e6
        result["timing_ms"] = {
            "replay_lookup": replay_lookup_ms,
            "source_read": source_read_ms,
            "source_validation": source_validation_ms,
            "owner_prepare": owner_prepare_ms,
            "native_durable_publish": native_publish_ms,
            "post_publish_read": post_read_ms,
            "owner_intent_resolution": owner_resolution_ms,
            "retirement_and_eager_admission": lifecycle_ms,
            "total": (time.perf_counter_ns() - rebase_started_ns) / 1e6,
            "accounting": "DISJOINT_SEGMENTS_EXCEPT_TOTAL_ENVELOPE",
        }
        return result

    def _cpu_rebase_replay(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        expectations: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        expected_epoch = expectations.get("expected_epoch")
        if (
            isinstance(expected_epoch, bool)
            or not isinstance(expected_epoch, int)
            or expected_epoch < 1
        ):
            return None
        replay = self.store.mutation_replay(
            tenant_id, doc_id, expected_epoch, request_id
        )
        if replay.get("found") is False:
            return None
        source = replay.get("source")
        native_expectations: dict[str, Any] = {"reason": "product-cpu-rebase"}
        if isinstance(source, Mapping):
            native_expectations.update(
                {
                    "expected_revision": int(source["revision"]),
                    "expected_epoch": int(source["document_epoch"]),
                    "expected_generation": int(source["generation"]),
                    "expected_content_sha256": str(source["sha256"]),
                }
            )
        native_expectations.update(dict(expectations))
        rebased = self.store.rebase_document(
            tenant_id,
            doc_id,
            request_id,
            **native_expectations,
        )
        target = replay.get("target")
        source_generation = (
            int(source["generation"])
            if isinstance(source, Mapping)
            else int(rebased["generation"])
        )
        target_generation = (
            int(target["generation"])
            if isinstance(target, Mapping)
            else int(rebased["generation"])
        )
        return {
            **rebased,
            "schema": "revkv.native.compact.v1",
            "cpu_base_published": False,
            "old_generation": source_generation,
            "new_generation": target_generation,
            "original_publication": {
                "source": dict(source) if isinstance(source, Mapping) else None,
                "target": dict(target) if isinstance(target, Mapping) else None,
            },
            "kv_policy": self.rebuild_policy.upper(),
            "cache_retirement": None,
            "full_cache_retirement": None,
            "cache_task": None,
            "owner_intent_resolution": {},
        }

    @profiled("service.compact")
    def compact(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        expected_revision: int | None = None,
        *,
        expected_epoch: int | None = None,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        """Publish a CPU Base through the lifecycle-safe compatibility API."""

        expectations = {
            "expected_epoch": expected_epoch,
            "expected_revision": expected_revision,
            "expected_generation": expected_generation,
        }
        missing = [field for field, value in expectations.items() if value is None]
        if missing:
            raise NativeInvalidArgument(
                "manual compaction requires the complete source identity",
                status=1,
                native_code="COMPACT_SOURCE_IDENTITY_REQUIRED",
                details={"missing_fields": missing},
            )
        return self._cpu_rebase(
            tenant_id,
            doc_id,
            request_id,
            expectations=expectations,
        )

    @profiled("service.generalized_policy_apply_experimental")
    def generalized_policy_apply_experimental(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        calculation: Mapping[str, Any],
        current_revision_age: int,
        mode: str,
        gates: GeneralizedDecisionGates,
        selector_compresses_history: bool,
        recent_marginal_growth_observed: bool | None,
    ) -> dict[str, Any]:
        """Apply a qualified V9 decision through the normal CPU-first path.

        The generalized model remains a research mode.  Shadow and every
        fail-closed decision return without mutating the Generation.  The only
        executable action uses the current Native identity and ``_cpu_rebase``
        performs its second CAS before durable publication; Eager KV work is
        scheduled by the existing lifecycle rather than a benchmark shortcut.
        """

        if calculation.get("schema") != GENERALIZED_REBASE_SCHEMA:
            raise TypeError("generalized calculation has an unsupported schema")
        if not isinstance(gates, GeneralizedDecisionGates):
            raise TypeError("gates must be a GeneralizedDecisionGates instance")
        self._require_open()
        with self._unified_policy_lock:
            before = self.store.get_inference_view(tenant_id, doc_id)
            decision = generalized_policy_decision(
                calculation=calculation,
                current_revision_age=current_revision_age,
                mode=mode,
                gates=gates,
                selector_compresses_history=selector_compresses_history,
                recent_marginal_growth_observed=recent_marginal_growth_observed,
            )
            response: dict[str, Any] = {
                "schema": "rockskv.industrial.workload-v9.generalized-apply.v1",
                "decision": decision,
                "source_identity": {
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "document_epoch": int(before["document_epoch"]),
                    "revision": int(before["revision"]),
                    "generation": int(before["generation"]),
                    "sha256": str(before["sha256"]),
                },
                "execution": {
                    "status": "NOT_EXECUTED",
                    "mutated_generation": False,
                    "native_cpu_rebase_called": False,
                    "eager_task_admitted": False,
                },
            }
            if decision["action"] != "REBASE_EXECUTE_EXPERIMENTAL":
                return response
            if self.rebuild_policy != "eager":
                raise NativeUnsupported(
                    "generalized experimental execution requires Eager lifecycle",
                    status=7,
                    native_code="GENERALIZED_REBASE_REQUIRES_EAGER",
                    details={"rebuild_policy": self.rebuild_policy},
                )
            compact = self._cpu_rebase(
                tenant_id,
                doc_id,
                request_id,
                expectations={
                    "expected_epoch": int(before["document_epoch"]),
                    "expected_revision": int(before["revision"]),
                    "expected_generation": int(before["generation"]),
                },
            )
            after = self.store.get_inference_view(tenant_id, doc_id)
            admitted = bool((compact.get("cache_task") or {}).get("admitted"))
            if (
                compact.get("cpu_base_published") is not True
                or compact.get("kv_policy") != "EAGER"
                or int(after["document_epoch"]) != int(before["document_epoch"])
                or int(after["revision"]) != int(before["revision"])
                or int(after["generation"]) != int(before["generation"]) + 1
                or str(after["sha256"]) != str(before["sha256"])
                or (self.daser is not None and not admitted)
            ):
                raise NativeConflict(
                    "generalized experimental Rebase lifecycle did not publish the exact source",
                    status=2,
                    native_code="GENERALIZED_REBASE_EXECUTION_MISMATCH",
                    details={"before": before, "after": after, "compact": compact},
                )
            response["compact"] = compact
            response["after_identity"] = {
                "document_epoch": int(after["document_epoch"]),
                "revision": int(after["revision"]),
                "generation": int(after["generation"]),
                "sha256": str(after["sha256"]),
            }
            response["execution"] = {
                "status": "CPU_DURABLE_PUBLISHED_EAGER_ADMITTED",
                "mutated_generation": True,
                "native_cpu_rebase_called": True,
                "eager_task_admitted": admitted,
                "ready_requires_normal_task_settlement": True,
            }
            return response

    @profiled("service.generalized_bounded_gain_apply_experimental")
    def generalized_bounded_gain_apply_experimental(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        calculation: Mapping[str, Any],
        config: BoundedGainConfig,
        gates: GeneralizedDecisionGates,
        last_completed_selected_view: str,
        cache_tier: str,
    ) -> dict[str, Any]:
        """Apply V10 bounded gain using current Native structure and READY state.

        Revision age, Generation, Patch count, Folded span count, and local
        Eager READY are observed inside the service at the decision point.
        The caller may supply past-only cost evidence and the last completed
        request's view/tier, but cannot supply prewritten structure booleans.
        Publication still uses the normal source-bound CPU-first CAS path.
        """

        if calculation.get("schema") != GENERALIZED_REBASE_SCHEMA:
            raise TypeError("generalized calculation has an unsupported schema")
        if not isinstance(config, BoundedGainConfig):
            raise TypeError("config must be a BoundedGainConfig instance")
        if not isinstance(gates, GeneralizedDecisionGates):
            raise TypeError("gates must be a GeneralizedDecisionGates instance")
        if not isinstance(last_completed_selected_view, str) or not last_completed_selected_view:
            raise TypeError("last_completed_selected_view must be non-empty")
        if not isinstance(cache_tier, str) or not cache_tier:
            raise TypeError("cache_tier must be non-empty")
        self._require_open()
        with self._unified_policy_lock:
            bundle = self.store.get_projection_bundle(tenant_id, doc_id)
            ordered, _, folded, _, source = self._projection_material(bundle)
            before = dict(ordered)
            revision = int(source["revision"])
            base_revision = int(source["base_revision"])
            generation = int(source["generation"])
            if revision < base_revision:
                raise NativeConflict(
                    "native revision precedes Base revision",
                    status=2,
                    native_code="GENERALIZED_RUNTIME_AGE_INVALID",
                    details={"revision": revision, "base_revision": base_revision},
                )
            patches = ordered.get("ordered_patches")
            effective = folded.get("effective_updates")
            if not isinstance(patches, list) or not isinstance(effective, list):
                raise NativeConflict(
                    "native projection lacks runtime structure counts",
                    status=2,
                    native_code="GENERALIZED_RUNTIME_STRUCTURE_INVALID",
                )
            cache_identity = self._cache_identity(before)
            task = self.tasks.status(cache_identity)
            ready_state = str(task.get("state", "UNKNOWN")).upper()
            runtime_gates = GeneralizedDecisionGates(
                native_owner_generation_legal=(
                    gates.native_owner_generation_legal is True
                    and int(before["document_epoch"]) >= 1
                    and revision >= 1
                    and generation >= 1
                    and bool(before.get("sha256"))
                ),
                quality_qualified=gates.quality_qualified,
                resource_capacity_qualified=gates.resource_capacity_qualified,
                eager_ready_path_qualified=(
                    gates.eager_ready_path_qualified is True
                    and ready_state == "READY"
                ),
                selector_identity_matches=gates.selector_identity_matches,
                maintenance_opportunity_eligible=gates.maintenance_opportunity_eligible,
                experimental_execution_enabled=gates.experimental_execution_enabled,
            )
            runtime_state = {
                "revision": revision,
                "generation": generation,
                "current_revision_age": revision - base_revision,
                "ordered_patch_count": len(patches),
                "folded_effective_span_count": len(effective),
                "selected_view": last_completed_selected_view,
                "cache_tier": cache_tier,
                "ready_state": ready_state,
            }
            decision = generalized_bounded_gain_decision(
                calculation=calculation,
                config=config,
                gates=runtime_gates,
                runtime_state=runtime_state,
            )
            response: dict[str, Any] = {
                "schema": "rockskv.industrial.workload-v10.bounded-gain-apply.v1",
                "decision": decision,
                "source_identity": {
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "document_epoch": int(before["document_epoch"]),
                    "revision": revision,
                    "generation": generation,
                    "sha256": str(before["sha256"]),
                },
                "runtime_native_state": runtime_state,
                "execution": {
                    "status": "NOT_EXECUTED",
                    "mutated_generation": False,
                    "native_cpu_rebase_called": False,
                    "eager_task_admitted": False,
                },
            }
            if decision["action"] != "REBASE_CANDIDATE":
                return response
            if self.rebuild_policy != "eager":
                raise NativeUnsupported(
                    "bounded-gain experimental execution requires Eager lifecycle",
                    status=7,
                    native_code="GENERALIZED_REBASE_REQUIRES_EAGER",
                    details={"rebuild_policy": self.rebuild_policy},
                )
            compact = self._cpu_rebase(
                tenant_id,
                doc_id,
                request_id,
                expectations={
                    "expected_epoch": int(before["document_epoch"]),
                    "expected_revision": revision,
                    "expected_generation": generation,
                },
            )
            # Reuse the exact post-publication identity read and verified by
            # _cpu_rebase.  A second storage read can contend with the newly
            # admitted Eager task and is not a stronger source-CAS proof.
            after = compact.get("after_identity")
            if not isinstance(after, Mapping):
                raise NativeConflict(
                    "bounded-gain Rebase omitted its durable postcondition",
                    status=2,
                    native_code="GENERALIZED_REBASE_POSTCONDITION_MISSING",
                    details={"compact": compact},
                )
            admitted = bool((compact.get("cache_task") or {}).get("admitted"))
            if (
                compact.get("cpu_base_published") is not True
                or compact.get("kv_policy") != "EAGER"
                or int(after["document_epoch"]) != int(before["document_epoch"])
                or int(after["revision"]) != revision
                or int(after["generation"]) != generation + 1
                or str(after["sha256"]) != str(before["sha256"])
                or (self.daser is not None and not admitted)
            ):
                raise NativeConflict(
                    "bounded-gain Rebase did not publish the exact source",
                    status=2,
                    native_code="GENERALIZED_REBASE_EXECUTION_MISMATCH",
                    details={"before": before, "after": after, "compact": compact},
                )
            response["compact"] = compact
            response["after_identity"] = {
                "document_epoch": int(after["document_epoch"]),
                "revision": int(after["revision"]),
                "generation": int(after["generation"]),
                "sha256": str(after["sha256"]),
            }
            response["execution"] = {
                "status": "CPU_DURABLE_PUBLISHED_EAGER_ADMITTED",
                "mutated_generation": True,
                "native_cpu_rebase_called": True,
                "eager_task_admitted": admitted,
                "ready_requires_normal_task_settlement": True,
            }
            return response

    @profiled("service.generalized_renewal_period_apply_experimental")
    def generalized_renewal_period_apply_experimental(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        plan: Mapping[str, Any],
        gates: GeneralizedDecisionGates,
    ) -> dict[str, Any]:
        """Apply one locked V11 renewable-period plan through CPU-first CAS.

        The plan was created from completed calibration cycles and is bound to
        one Document Epoch, Generation, Base revision and renderer identity.
        This method observes Native age and Eager READY locally; it does not
        tokenize candidates, call the cost model per request, move the planned
        age, or accept future workload events from the runner.
        """

        if plan.get("schema") != RENEWAL_PLAN_SCHEMA:
            raise TypeError("renewal plan has an unsupported schema")
        if not isinstance(gates, GeneralizedDecisionGates):
            raise TypeError("gates must be a GeneralizedDecisionGates instance")
        self._require_open()
        with self._unified_policy_lock:
            cheap_started_ns = time.perf_counter_ns()
            metadata = self.store.get_policy_metadata(tenant_id, doc_id)
            cheap_metadata_ms = (time.perf_counter_ns() - cheap_started_ns) / 1e6
            revision = int(metadata["revision"])
            base_revision = int(metadata["base_revision"])
            generation = int(metadata["generation"])
            epoch = int(metadata["document_epoch"])
            if revision < base_revision:
                raise NativeConflict(
                    "native revision precedes Base revision",
                    status=2,
                    native_code="GENERALIZED_RUNTIME_AGE_INVALID",
                    details={"revision": revision, "base_revision": base_revision},
                )
            planned = plan.get("planned_renewal_age")
            due = isinstance(planned, int) and not isinstance(planned, bool) and (
                revision - base_revision >= planned
            )
            ready_state = "NOT_CHECKED_BEFORE_DUE"
            runtime_gates = GeneralizedDecisionGates(
                native_owner_generation_legal=(
                    gates.native_owner_generation_legal is True
                    and epoch >= 1
                    and revision >= 1
                    and generation >= 1
                    and bool(metadata.get("sha256"))
                ),
                quality_qualified=gates.quality_qualified,
                resource_capacity_qualified=gates.resource_capacity_qualified,
                # READY is an execution-only observation.  Preserve the
                # caller's frozen qualification for the cheap eligibility
                # decision, then read the live task state only at a due age.
                eager_ready_path_qualified=gates.eager_ready_path_qualified,
                selector_identity_matches=gates.selector_identity_matches,
                maintenance_opportunity_eligible=gates.maintenance_opportunity_eligible,
                experimental_execution_enabled=gates.experimental_execution_enabled,
            )
            runtime_identity = {
                "document_epoch": epoch,
                "generation": generation,
                "revision": revision,
                "base_revision": base_revision,
                "sha256": str(metadata["sha256"]),
            }
            runtime_state = {
                **runtime_identity,
                "current_revision_age": revision - base_revision,
                "ordered_patch_count": int(metadata["hunk_count"]),
                "logical_revision_count": int(metadata["logical_revision_count"]),
                "folded_effective_span_count": None,
                "ready_state": ready_state,
            }
            decision_started_ns = time.perf_counter_ns()
            decision = generalized_renewal_plan_decision(
                plan=plan,
                runtime_identity=runtime_identity,
                current_revision_age=revision - base_revision,
                gates=runtime_gates,
            )
            cheap_decision_ms = (time.perf_counter_ns() - decision_started_ns) / 1e6
            qualification_ms = 0.0
            before: dict[str, Any] = dict(metadata)
            execution_qualified = False
            if due and decision["action"] == "REBASE_CANDIDATE":
                execution_qualified = True
                qualification_started_ns = time.perf_counter_ns()
                # The native metadata row is already bound to the exact
                # document epoch/generation/revision/content SHA.  Building
                # ORDERED and Folded projections here replayed the whole Patch
                # chain only to recover counts that are present in metadata,
                # then _cpu_rebase replayed and source-CAS checked it again.
                # Use metadata to identify the currently admitted DELTA owner;
                # _cpu_rebase remains the authority that materializes Latest
                # and atomically rejects a source change before publication.
                before = dict(metadata)
                cache_identity = self._cache_identity(before)
                task = self.tasks.status(cache_identity)
                ready_state = str(task.get("state", "UNKNOWN")).upper()
                runtime_state.update(
                    ready_state=ready_state,
                )
                runtime_gates = GeneralizedDecisionGates(
                    native_owner_generation_legal=runtime_gates.native_owner_generation_legal,
                    quality_qualified=runtime_gates.quality_qualified,
                    resource_capacity_qualified=runtime_gates.resource_capacity_qualified,
                    eager_ready_path_qualified=(
                        gates.eager_ready_path_qualified is True
                        and ready_state == "READY"
                    ),
                    selector_identity_matches=runtime_gates.selector_identity_matches,
                    maintenance_opportunity_eligible=(
                        gates.maintenance_opportunity_eligible is True
                    ),
                    experimental_execution_enabled=(
                        gates.experimental_execution_enabled is True
                    ),
                )
                decision = generalized_renewal_plan_decision(
                    plan=plan,
                    runtime_identity=runtime_identity,
                    current_revision_age=revision - base_revision,
                    gates=runtime_gates,
                )
                qualification_ms = (
                    time.perf_counter_ns() - qualification_started_ns
                ) / 1e6
            response: dict[str, Any] = {
                "schema": "rockskv.industrial.workload-v11.renewal-period-apply.v1",
                "plan_id": plan.get("plan_id"),
                "decision": decision,
                "source_identity": {
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    **runtime_identity,
                },
                "runtime_native_state": runtime_state,
                "policy_timing_ms": {
                    "cheap_native_metadata": cheap_metadata_ms,
                    "cheap_decision": cheap_decision_ms,
                    "execution_qualification": qualification_ms,
                    "full_projection_built": False,
                    "source_cas_deferred_to_cpu_rebase": execution_qualified,
                },
                "execution": {
                    "status": "NOT_EXECUTED",
                    "mutated_generation": False,
                    "native_cpu_rebase_called": False,
                    "eager_task_admitted": False,
                },
            }
            if decision["action"] != "REBASE_CANDIDATE":
                return response
            if gates.experimental_execution_enabled is not True:
                response["execution"]["status"] = "SHADOW_CANDIDATE_NOT_EXECUTED"
                return response
            if self.rebuild_policy != "eager":
                raise NativeUnsupported(
                    "renewal-period experimental execution requires Eager lifecycle",
                    status=7,
                    native_code="GENERALIZED_REBASE_REQUIRES_EAGER",
                    details={"rebuild_policy": self.rebuild_policy},
                )
            compact = self._cpu_rebase(
                tenant_id,
                doc_id,
                request_id,
                expectations={
                    "expected_epoch": epoch,
                    "expected_revision": revision,
                    "expected_generation": generation,
                },
            )
            after = compact.get("after_identity")
            if not isinstance(after, Mapping):
                raise NativeConflict(
                    "renewal-period Rebase omitted its durable postcondition",
                    status=2,
                    native_code="GENERALIZED_REBASE_POSTCONDITION_MISSING",
                    details={"compact": compact},
                )
            admitted = bool((compact.get("cache_task") or {}).get("admitted"))
            if (
                compact.get("cpu_base_published") is not True
                or compact.get("kv_policy") != "EAGER"
                or int(after["document_epoch"]) != epoch
                or int(after["revision"]) != revision
                or int(after["generation"]) != generation + 1
                or str(after["sha256"]) != str(before["sha256"])
                or (self.daser is not None and not admitted)
            ):
                raise NativeConflict(
                    "renewal-period Rebase did not publish the exact source",
                    status=2,
                    native_code="GENERALIZED_REBASE_EXECUTION_MISMATCH",
                    details={"before": before, "after": after, "compact": compact},
                )
            response["compact"] = compact
            response["after_identity"] = {
                "document_epoch": int(after["document_epoch"]),
                "revision": int(after["revision"]),
                "generation": int(after["generation"]),
                "sha256": str(after["sha256"]),
            }
            response["execution"] = {
                "status": "CPU_DURABLE_PUBLISHED_EAGER_ADMITTED",
                "mutated_generation": True,
                "native_cpu_rebase_called": True,
                "eager_task_admitted": admitted,
                "ready_requires_normal_task_settlement": True,
                "next_generation_requires_new_plan": True,
            }
            return response

    @profiled("service.unified_policy_apply")
    def unified_policy_apply(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        strategy: str,
        estimates: Mapping[str, LiveActionEstimate],
        pending_requests: int,
        query_rate_per_second: float | None,
        update_rate_per_second: float | None,
        hbm_budget_bytes: int,
        dram_budget_bytes: int,
        nvme_budget_bytes: int,
        horizon_seconds: float = 60.0,
        epsilon: float = 0.05,
        rent_state: QRentState | None = None,
        cost_epoch: str | None = None,
        qstop2_calibration: QStop2Calibration | None = None,
    ) -> dict[str, Any]:
        """Plan against the current native identity and execute a qualified Rebase.

        This is the source-bound bridge from the EC13 formula implementation to
        the existing CPU-first lifecycle.  The method obtains revision, epoch,
        generation and content SHA from the native store itself, computes the
        decision, then lets ``_cpu_rebase`` perform the second CAS check before
        publication.  KEEP/FULL decisions never mutate the generation.

        ``estimates`` must originate from a frozen calibration profile; their
        measurement source and empirical risk method are fail-closed by the
        policy module.  A later estimator can replace their producer without
        changing this execution or lifecycle boundary.
        """

        self._require_open()
        with self._unified_policy_lock:
            return self._unified_policy_apply_locked(
                tenant_id,
                doc_id,
                request_id,
                strategy=strategy,
                estimates=estimates,
                pending_requests=pending_requests,
                query_rate_per_second=query_rate_per_second,
                update_rate_per_second=update_rate_per_second,
                hbm_budget_bytes=hbm_budget_bytes,
                dram_budget_bytes=dram_budget_bytes,
                nvme_budget_bytes=nvme_budget_bytes,
                horizon_seconds=horizon_seconds,
                epsilon=epsilon,
                rent_state=rent_state,
                cost_epoch=cost_epoch,
                qstop2_calibration=qstop2_calibration,
            )

    def _unified_policy_apply_locked(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        strategy: str,
        estimates: Mapping[str, LiveActionEstimate],
        pending_requests: int,
        query_rate_per_second: float | None,
        update_rate_per_second: float | None,
        hbm_budget_bytes: int,
        dram_budget_bytes: int,
        nvme_budget_bytes: int,
        horizon_seconds: float,
        epsilon: float,
        rent_state: QRentState | None,
        cost_epoch: str | None,
        qstop2_calibration: QStop2Calibration | None,
    ) -> dict[str, Any]:
        normalized_strategy = strategy.upper()
        if normalized_strategy not in {"QAR", "QRENT", "QSTOP2"}:
            raise TypeError("strategy must be QAR, QRENT or QSTOP2")
        before = self.store.get_inference_view(tenant_id, doc_id)
        state = QARState(
            document_id=doc_id,
            document_epoch=int(before["document_epoch"]),
            revision=int(before["revision"]),
            generation=int(before["generation"]),
            content_sha256=str(before["sha256"]),
            pending_requests=pending_requests,
            query_rate_per_second=query_rate_per_second,
            update_rate_per_second=update_rate_per_second,
            horizon_seconds=horizon_seconds,
            epsilon=epsilon,
            hbm_budget_bytes=hbm_budget_bytes,
            dram_budget_bytes=dram_budget_bytes,
            nvme_budget_bytes=nvme_budget_bytes,
        )
        next_rent: QRentState | None = None
        durable_rent: dict[str, Any] | None = None
        replay: dict[str, Any] | None = None
        if normalized_strategy == "QAR":
            decision = qar_decide(state, estimates)
        elif normalized_strategy == "QSTOP2":
            if qstop2_calibration is None:
                raise TypeError("QSTOP2 requires a frozen past-only calibration")
            decision = qstop2_decide(state, estimates, qstop2_calibration)
        else:
            resolved_cost_epoch = self._qrent_cost_epoch(state, estimates, cost_epoch)
            durable_rent = self._load_qrent_state(tenant_id, doc_id, state)
            replay = self._qrent_replay(durable_rent, request_id, state)
            if replay is not None:
                return replay
            if rent_state is None:
                rent_state = QRentState(
                    str(durable_rent.get("cost_epoch", resolved_cost_epoch)),
                    float(durable_rent.get("debt_ms", 0.0)),
                )
            decision, next_rent = qrent_decide(
                state, estimates, rent_state, cost_epoch=resolved_cost_epoch
            )
        chosen = decision["chosen_action"]
        action_result: dict[str, Any] | None = None
        if chosen == "REBASE_LAZY":
            # Bind execution to the exact snapshot used above.  _cpu_rebase reads
            # current state again and fails on any intervening patch/generation.
            action_result = self._cpu_rebase(
                tenant_id,
                doc_id,
                request_id,
                expectations={
                    "expected_epoch": state.document_epoch,
                    "expected_revision": state.revision,
                    "expected_generation": state.generation,
                    "expected_content_sha256": state.content_sha256,
                    "reason": f"ec13-{normalized_strategy.lower()}-rebase-lazy",
                },
            )
        after = self.store.get_inference_view(tenant_id, doc_id)
        execution = {
            "schema": "rockskv.ec13.native-policy-execution.v1",
            "strategy": normalized_strategy,
            "decision": decision,
            "action_executed": chosen,
            "action_result": action_result,
            "source_identity": {
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "document_epoch": state.document_epoch,
                "revision": state.revision,
                "generation": state.generation,
                "sha256": state.content_sha256,
            },
            "result_identity": {
                "tenant_id": tenant_id,
                "doc_id": doc_id,
                "document_epoch": int(after["document_epoch"]),
                "revision": int(after["revision"]),
                "generation": int(after["generation"]),
                "sha256": str(after["sha256"]),
            },
            "cpu_base_published": bool(
                action_result is not None
                and action_result.get("cpu_base_published") is True
            ),
            "gpu_build_policy": "LAZY_ON_FIRST_REAL_QUERY",
            "next_rent_state": (
                None
                if next_rent is None
                else {"epoch": next_rent.epoch, "debt_ms": next_rent.debt_ms}
            ),
        }
        if normalized_strategy == "QRENT":
            assert next_rent is not None
            persisted = self._persist_qrent_state(
                tenant_id,
                doc_id,
                request_id,
                previous=durable_rent,
                next_rent=next_rent,
                execution=execution,
                source_identity=execution["source_identity"],
                result_identity=execution["result_identity"],
            )
            execution["qrent_persistence"] = persisted
            execution["schema"] = "rockskv.ec14.native-policy-execution.v1"
        return execution

    def _qrent_state_doc_id(self, tenant_id: str, doc_id: str) -> str:
        encoded = json.dumps(
            [self.database_id, tenant_id, doc_id],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return "qrent-" + hashlib.sha256(encoded).hexdigest()

    def _qrent_cost_epoch(
        self,
        state: QARState,
        estimates: Mapping[str, LiveActionEstimate],
        supplied: str | None,
    ) -> str:
        if supplied is not None:
            if not isinstance(supplied, str) or not supplied or "\x00" in supplied:
                raise TypeError("cost_epoch must be non-empty NUL-free text")
            return supplied
        # An economic epoch identifies the compatible *method/calibration*, not
        # the current point estimate.  Prompt length, chain length and cache
        # heat legitimately change every request under the EC20 state-aware
        # provider; hashing those values here would erase rent on every state
        # transition and make QRENT unable to buy across ordinary Patch calls.
        measured_profile_identity = {
            action: {
                "source": estimate.source,
                "risk_method": estimate.risk_method,
            }
            for action, estimate in sorted(estimates.items())
        }
        encoded = json.dumps(
            {
                "document_epoch": state.document_epoch,
                "generation": state.generation,
                "compute_signature": self.compute_signature or "CPU_ONLY",
                "ordered_renderer": "rockskv.ordered.native.v1",
                "folded_renderer": self._FOLDED_V2_RENDERER_VERSION,
                "profile_identity": measured_profile_identity,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return "ec14-auto-" + hashlib.sha256(encoded).hexdigest()

    def _load_qrent_state(
        self, tenant_id: str, doc_id: str, state: QARState
    ) -> dict[str, Any]:
        state_doc = self._qrent_state_doc_id(tenant_id, doc_id)
        empty = {
            "schema": self._QRENT_STATE_SCHEMA,
            "target": {
                "database_id": self.database_id,
                "tenant_id": tenant_id,
                "doc_id": doc_id,
            },
            "sequence": 0,
            "cost_epoch": "",
            "debt_ms": 0.0,
            "record_exists": False,
            "state_doc_id": state_doc,
        }
        try:
            latest = self.store.get_latest(self._QRENT_STATE_TENANT, state_doc)
        except NativeNotFound:
            return empty
        raw = _decode_base64(latest.get("content_base64"), "qrent content")
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NativeConflict(
                "durable QRENT state is malformed",
                status=2,
                native_code="QRENT_STATE_MALFORMED",
            ) from exc
        expected_target = empty["target"]
        schema = value.get("schema") if isinstance(value, dict) else None
        if (
            not isinstance(value, dict)
            or schema
            not in {self._QRENT_STATE_SCHEMA, *self._QRENT_LEGACY_STATE_SCHEMAS}
            or value.get("target") != expected_target
            or not isinstance(value.get("sequence"), int)
            or isinstance(value.get("sequence"), bool)
            or value["sequence"] < 1
            or not isinstance(value.get("cost_epoch"), str)
            or not value["cost_epoch"]
            or not isinstance(value.get("debt_ms"), (int, float))
            or isinstance(value.get("debt_ms"), bool)
            or not math.isfinite(float(value["debt_ms"]))
            or value["debt_ms"] < 0
        ):
            raise NativeConflict(
                "durable QRENT state failed validation",
                status=2,
                native_code="QRENT_STATE_INVALID",
            )
        value = dict(value)
        value.update(
            {
                "record_exists": True,
                "state_doc_id": state_doc,
                "native_revision": int(latest["revision"]),
                "native_epoch": int(latest["document_epoch"]),
                "native_sha256": str(latest["sha256"]),
                "native_content": raw,
            }
        )
        current = {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "document_epoch": state.document_epoch,
            "revision": state.revision,
            "generation": state.generation,
            "sha256": state.content_sha256,
        }
        persisted_result = value.get("result_identity")
        economic_identity = value.get("economic_identity")
        if not isinstance(economic_identity, Mapping) and isinstance(
            persisted_result, Mapping
        ):
            # Bounded migration for the EC14 record: revision/SHA were formerly
            # overloaded as both replay CAS and rent epoch.  Only doc epoch and
            # generation are economically relevant across an ordinary Patch.
            economic_identity = {
                "document_epoch": persisted_result.get("document_epoch"),
                "generation": persisted_result.get("generation"),
            }
            value["schema_migration"] = "EC14_V1_TO_EC20_V2_ON_NEXT_WRITE"
        current_economic = {
            "document_epoch": state.document_epoch,
            "generation": state.generation,
        }
        if economic_identity != current_economic:
            value["debt_ms"] = 0.0
            value["identity_reset"] = "ECONOMIC_IDENTITY_CHANGED"
        elif persisted_result != current:
            value["identity_migration"] = (
                "ORDINARY_PATCH_PRESERVED_RENT_STRICT_REPLAY_CAS_UNCHANGED"
            )
        return value

    def _qrent_replay(
        self, persisted: Mapping[str, Any], request_id: str, state: QARState
    ) -> dict[str, Any] | None:
        if persisted.get("last_request_id") != request_id:
            return None
        current = {
            "tenant_id": persisted.get("target", {}).get("tenant_id"),
            "doc_id": state.document_id,
            "document_epoch": state.document_epoch,
            "revision": state.revision,
            "generation": state.generation,
            "sha256": state.content_sha256,
        }
        if persisted.get("result_identity") != current:
            raise NativeConflict(
                "QRENT request id was reused for a different target identity",
                status=2,
                native_code="QRENT_REQUEST_ID_REUSED",
            )
        saved = persisted.get("execution")
        if not isinstance(saved, Mapping):
            raise NativeConflict(
                "QRENT replay record has no execution result",
                status=2,
                native_code="QRENT_REPLAY_MALFORMED",
            )
        replay = copy.deepcopy(dict(saved))
        replay["idempotent_replay"] = True
        replay["qrent_persistence"] = {
            "authority": "ROCKSDB_DOCUMENT_CAS",
            "state_doc_id": persisted["state_doc_id"],
            "sequence": persisted["sequence"],
            "replayed": True,
        }
        return replay

    def _persist_qrent_state(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        previous: Mapping[str, Any] | None,
        next_rent: QRentState,
        execution: Mapping[str, Any],
        source_identity: Mapping[str, Any],
        result_identity: Mapping[str, Any],
    ) -> dict[str, Any]:
        prior = dict(previous or {})
        state_doc = self._qrent_state_doc_id(tenant_id, doc_id)
        sequence = int(prior.get("sequence", 0)) + 1
        persisted_execution = copy.deepcopy(dict(execution))
        persisted_execution["schema"] = "rockskv.ec14.native-policy-execution.v1"
        record = {
            "schema": self._QRENT_STATE_SCHEMA,
            "target": {
                "database_id": self.database_id,
                "tenant_id": tenant_id,
                "doc_id": doc_id,
            },
            "sequence": sequence,
            "cost_epoch": next_rent.epoch,
            "debt_ms": next_rent.debt_ms,
            "economic_identity": {
                "document_epoch": result_identity["document_epoch"],
                "generation": result_identity["generation"],
            },
            "source_identity": copy.deepcopy(dict(source_identity)),
            "result_identity": copy.deepcopy(dict(result_identity)),
            "last_request_id": request_id,
            "execution": persisted_execution,
        }
        raw = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        mutation_id = "qrent-state-" + hashlib.sha256(request_id.encode("utf-8")).hexdigest()
        if prior.get("record_exists"):
            result = self.store.patch_document(
                self._QRENT_STATE_TENANT,
                state_doc,
                int(prior["native_revision"]),
                0,
                len(prior["native_content"]),
                raw,
                mutation_id,
                expected_old=prior["native_content"],
                expected_epoch=int(prior["native_epoch"]),
                expected_content_sha256=str(prior["native_sha256"]),
                result_content_sha256=hashlib.sha256(raw).hexdigest(),
            )
        else:
            result = self.store.put_document(
                self._QRENT_STATE_TENANT, state_doc, raw, mutation_id
            )
        return {
            "authority": "ROCKSDB_DOCUMENT_CAS",
            "schema": self._QRENT_STATE_SCHEMA,
            "state_doc_id": state_doc,
            "sequence": sequence,
            "native_revision": int(result["revision"]),
            "debt_ms": next_rent.debt_ms,
            "cost_epoch": next_rent.epoch,
            "replayed": False,
        }

    def delete(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        expected_revision: int,
        expected_epoch: int,
        expected_content_sha256: str | None = None,
    ) -> dict[str, Any]:
        self._require_open()
        replayed = self._delete_replay(
            tenant_id,
            doc_id,
            request_id,
            expected_revision=expected_revision,
            expected_epoch=expected_epoch,
            expected_content_sha256=expected_content_sha256,
        )
        if replayed is not None:
            return replayed
        try:
            before = self.store.get_inference_view(tenant_id, doc_id)
        except NativeNotFound:
            replayed = self._delete_replay(
                tenant_id,
                doc_id,
                request_id,
                expected_revision=expected_revision,
                expected_epoch=expected_epoch,
                expected_content_sha256=expected_content_sha256,
            )
            if replayed is not None:
                return replayed
            raise
        identity: CacheTaskIdentity | None = None
        full_identity: CacheTaskIdentity | None = None
        latest_blocks_identity: CacheTaskIdentity | None = None
        folded_identity: CacheTaskIdentity | None = None
        folded_stable_base_identity: CacheTaskIdentity | None = None
        prepared: list[CacheTaskIdentity] = []
        if self.daser is not None:
            recorded = self._recorded_owner_identities(
                before,
                (
                    "DELTA",
                    "FULL",
                    "LATEST_BLOCKS",
                    "FOLDED",
                    self._FOLDED_STABLE_BASE_REPRESENTATION,
                ),
            )
            identity = recorded.get("DELTA")
            full_identity = recorded.get("FULL")
            latest_blocks_identity = recorded.get("LATEST_BLOCKS")
            folded_identity = recorded.get("FOLDED")
            folded_stable_base_identity = recorded.get(
                self._FOLDED_STABLE_BASE_REPRESENTATION
            )
            for representation, recorded_identity in recorded.items():
                self._prepare_owner_retirement(
                    before,
                    recorded_identity,
                    representation,
                    reason="DOCUMENT_DELETE_PREPARED",
                )
                prepared.append(recorded_identity)
        try:
            result = self.store.delete_document(
                tenant_id,
                doc_id,
                request_id,
                expected_revision=expected_revision,
                expected_epoch=expected_epoch,
                expected_content_sha256=expected_content_sha256,
            )
        except Exception:
            if prepared:
                self._resolve_owner_retirement_intents(
                    prepared,
                    committed_reason="DOCUMENT_DELETED_AFTER_ERROR",
                    abort_reason="DELETE_PUBLICATION_FAILED_OWNER_STILL_CURRENT",
                )
            raise
        resolutions = (
            self._resolve_owner_retirement_intents(
                prepared,
                committed_reason="DOCUMENT_DELETED",
                abort_reason="DELETE_RESULT_OWNER_STILL_CURRENT",
            )
            if prepared
            else {}
        )
        if self.daser is not None:
            if identity is not None:
                self.tasks.cancel_stale(
                    CacheTaskIdentity(
                        identity.key,
                        int(result["document_epoch"]) + 1,
                        1,
                        identity.compute_signature,
                    )
                )
            result["owner_intent_resolution"] = {
                owner.key: outcome for owner, outcome in resolutions.items()
            }
            if resolutions.get(identity) == "COMMITTED_STALE":
                result["cache_retirement"] = self._retire_owner_if_present(
                    identity,
                    reason="DOCUMENT_DELETED",
                )
            if resolutions.get(full_identity) == "COMMITTED_STALE":
                result["full_cache_retirement"] = self._retire_owner_if_present(
                    full_identity,
                    reason="DOCUMENT_DELETED",
                )
            if (
                latest_blocks_identity is not None
                and resolutions.get(latest_blocks_identity) == "COMMITTED_STALE"
            ):
                result["latest_blocks_cache_retirement"] = (
                    self._retire_owner_if_present(
                        latest_blocks_identity,
                        reason="DOCUMENT_DELETED",
                    )
                )
            if (
                folded_identity is not None
                and resolutions.get(folded_identity) == "COMMITTED_STALE"
            ):
                result["folded_cache_retirement"] = self._retire_owner_if_present(
                    folded_identity,
                    reason="DOCUMENT_DELETED",
                )
            if (
                folded_stable_base_identity is not None
                and resolutions.get(folded_stable_base_identity)
                == "COMMITTED_STALE"
            ):
                result["folded_stable_base_cache_retirement"] = (
                    self._retire_owner_if_present(
                        folded_stable_base_identity,
                        reason="DOCUMENT_DELETED",
                    )
                )
        return result

    def _delete_replay(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        expected_revision: int,
        expected_epoch: int,
        expected_content_sha256: str | None,
    ) -> dict[str, Any] | None:
        replay = self.store.mutation_replay(
            tenant_id, doc_id, expected_epoch, request_id
        )
        if replay.get("found") is False:
            return None
        return self.store.delete_document(
            tenant_id,
            doc_id,
            request_id,
            expected_revision=expected_revision,
            expected_epoch=expected_epoch,
            expected_content_sha256=expected_content_sha256,
        )

    def gc(
        self,
        tenant_id: str | None = None,
        doc_id: str | None = None,
        dry_run: bool = True,
        retention_generations: int | None = None,
        generation: int | None = None,
        pin_release_claims: list[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if (tenant_id is None) != (doc_id is None):
            raise TypeError("tenant_id and doc_id must be supplied together")
        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be boolean")
        if retention_generations is not None and (
            isinstance(retention_generations, bool)
            or not isinstance(retention_generations, int)
            or retention_generations < 0
        ):
            raise TypeError("retention_generations must be a nonnegative integer")
        if generation is not None and (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 1
        ):
            raise TypeError("generation must be a positive integer")
        if generation is not None and tenant_id is None:
            raise TypeError("generation scope requires tenant_id and doc_id")
        if pin_release_claims is None:
            pin_release_claims = []
        if not isinstance(pin_release_claims, list):
            raise TypeError("pin_release_claims must be a list")
        if dry_run and pin_release_claims:
            raise TypeError("pin_release_claims require dry_run=False")
        parsed_pin_claims: dict[CacheTaskIdentity, list[str]] = {}
        seen_pin_claims: set[tuple[CacheTaskIdentity, str]] = set()
        for index, raw_claim in enumerate(pin_release_claims):
            if not isinstance(raw_claim, Mapping):
                raise TypeError(f"pin_release_claims[{index}] must be an object")
            raw_owner = raw_claim.get("owner")
            pin_id = raw_claim.get("pin_id")
            if not isinstance(raw_owner, Mapping):
                raise TypeError(
                    f"pin_release_claims[{index}].owner must be an object"
                )
            integer_fields = ("epoch", "generation", "cache_incarnation")
            if any(
                isinstance(raw_owner.get(field), bool)
                or not isinstance(raw_owner.get(field), int)
                or int(raw_owner[field]) < 1
                for field in integer_fields
            ):
                raise TypeError(
                    f"pin_release_claims[{index}].owner has invalid identity integers"
                )
            for field in ("key", "compute_signature"):
                if not isinstance(raw_owner.get(field), str) or not raw_owner[field]:
                    raise TypeError(
                        f"pin_release_claims[{index}].owner.{field} is invalid"
                    )
            if not isinstance(pin_id, str) or not pin_id:
                raise TypeError(
                    f"pin_release_claims[{index}].pin_id must be non-empty text"
                )
            identity = CacheTaskIdentity(
                key=str(raw_owner["key"]),
                epoch=int(raw_owner["epoch"]),
                generation=int(raw_owner["generation"]),
                compute_signature=str(raw_owner["compute_signature"]),
                cache_incarnation=int(raw_owner["cache_incarnation"]),
            )
            pair = (identity, pin_id)
            if pair in seen_pin_claims:
                raise ValueError("pin_release_claims contain a duplicate exact claim")
            seen_pin_claims.add(pair)
            parsed_pin_claims.setdefault(identity, []).append(pin_id)
        self._require_open()

        records = self.owner_ledger.records(
            tenant_id=tenant_id,
            doc_id=doc_id,
            generation=generation,
        )
        current_by_document: dict[tuple[str, str], dict[str, Any] | None] = {}

        def current(record: Mapping[str, Any]) -> dict[str, Any] | None:
            document = (str(record["tenant_id"]), str(record["doc_id"]))
            if document not in current_by_document:
                try:
                    current_by_document[document] = self.store.get_inference_view(
                        *document
                    )
                except NativeNotFound:
                    current_by_document[document] = None
            return current_by_document[document]

        plans: list[dict[str, Any]] = []
        eligible: list[tuple[dict[str, Any], CacheTaskIdentity]] = []
        for record in records:
            identity = self._ledger_identity(record)
            lifecycle = str(record.get("lifecycle_state", "UNKNOWN")).upper()
            disposition = "NOT_RETIREMENT_ELIGIBLE"
            reason = "NO_DURABLE_RETIREMENT_INTENT_OR_RETENTION_MATCH"
            latest = current(record)

            namespace_scope = str(record.get("namespace_scope", "UNKNOWN"))
            if namespace_scope == OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID:
                disposition = "UNOWNED_LEGACY_NAMESPACE"
                reason = "AMBIGUOUS_PRE_DATABASE_ID_EXTERNAL_OWNER"
            elif self.owner_ledger.is_terminal(record):
                disposition = "SKIP_TERMINAL"
                reason = lifecycle
            elif latest is not None:
                current_epoch = int(latest["document_epoch"])
                current_generation = int(latest["generation"])
                owner_epoch = identity.epoch
                owner_generation = identity.generation
                expected_delta_artifact = _document_key(
                    self.database_id,
                    str(latest["tenant_id"]),
                    str(latest["doc_id"]),
                )
                expected_full_artifact = (
                    f"{expected_delta_artifact}:full:"
                    f"r{int(latest['revision'])}:{str(latest['sha256'])}"
                )
                expected_latest_blocks_artifact = (
                    f"{expected_delta_artifact}:latest-blocks:"
                    f"{self._LATEST_BLOCKS_RENDERER_VERSION}:"
                    f"r{int(latest['revision'])}:{str(latest['sha256'])}"
                )
                expected_folded_artifact = (
                    f"{expected_delta_artifact}:folded-updates-v2:"
                    f"{self._FOLDED_V2_RENDERER_VERSION}:"
                    f"r{int(latest['revision'])}:{str(latest['sha256'])}"
                )
                expected_folded_stable_base_artifact = (
                    f"{expected_delta_artifact}:stable-base:folded-updates-v2:"
                    f"{self._FOLDED_V2_RENDERER_VERSION}"
                )
                signature_matches = (
                    self.compute_signature is not None
                    and identity.compute_signature == self.compute_signature
                )
                current_full = (
                    record["representation"] == "FULL"
                    and identity.artifact_identity == expected_full_artifact
                    and signature_matches
                    and owner_epoch == current_epoch
                    and owner_generation == current_generation
                    and int(record["revision"]) == int(latest["revision"])
                    and str(record["content_sha256"]) == str(latest["sha256"])
                )
                current_delta = (
                    record["representation"] == "DELTA"
                    and identity.artifact_identity == expected_delta_artifact
                    and signature_matches
                    and owner_epoch == current_epoch
                    and owner_generation == current_generation
                )
                current_latest_blocks = (
                    record["representation"] == "LATEST_BLOCKS"
                    and identity.artifact_identity
                    == expected_latest_blocks_artifact
                    and signature_matches
                    and owner_epoch == current_epoch
                    and owner_generation == current_generation
                    and int(record["revision"]) == int(latest["revision"])
                    and str(record["content_sha256"]) == str(latest["sha256"])
                )
                current_folded = (
                    record["representation"] == "FOLDED"
                    and identity.artifact_identity == expected_folded_artifact
                    and signature_matches
                    and owner_epoch == current_epoch
                    and owner_generation == current_generation
                    and int(record["revision"]) == int(latest["revision"])
                    and str(record["content_sha256"]) == str(latest["sha256"])
                )
                current_folded_stable_base = (
                    record["representation"]
                    == self._FOLDED_STABLE_BASE_REPRESENTATION
                    and identity.artifact_identity
                    == expected_folded_stable_base_artifact
                    and signature_matches
                    and owner_epoch == current_epoch
                    and owner_generation == current_generation
                )
                if (
                    current_delta
                    or current_latest_blocks
                    or current_folded
                    or current_folded_stable_base
                    or current_full
                ) and self._cache_supersession_requested(
                    record
                ):
                    disposition = "RETIRE"
                    reason = str(record.get("retirement_reason"))
                elif (
                    current_delta
                    or current_latest_blocks
                    or current_folded
                    or current_folded_stable_base
                    or current_full
                ):
                    disposition = "PROTECTED_CURRENT_OWNER"
                    reason = "CURRENT_DOCUMENT_IDENTITY"
                elif owner_epoch > current_epoch or (
                    owner_epoch == current_epoch
                    and owner_generation > current_generation
                ):
                    disposition = "PROTECTED_FUTURE_IDENTITY"
                    reason = "LEDGER_IDENTITY_IS_NEWER_THAN_ROCKSDB_VIEW"
                elif bool(record.get("retirement_requested")):
                    disposition = "RETIRE"
                    reason = str(record.get("retirement_reason") or "DURABLE_INTENT")
                elif record["representation"] in {
                    "FULL",
                    "LATEST_BLOCKS",
                    "FOLDED",
                } and (
                    owner_epoch < current_epoch
                    or owner_generation < current_generation
                    or int(record["revision"]) < int(latest["revision"])
                ) and (retention_generations is not None or generation is not None):
                    disposition = "RETIRE"
                    reason = "SUPERSEDED_REVISION_BOUND_VIEW"
                elif owner_epoch < current_epoch and (
                    retention_generations is not None or generation is not None
                ):
                    disposition = "RETIRE"
                    reason = "SUPERSEDED_DOCUMENT_EPOCH"
                elif owner_epoch == current_epoch and retention_generations is not None:
                    cutoff = current_generation - retention_generations
                    if owner_generation < cutoff:
                        disposition = "RETIRE"
                        reason = "OUTSIDE_GENERATION_RETENTION"
                elif generation is not None and owner_generation < current_generation:
                    disposition = "RETIRE"
                    reason = "EXPLICIT_GENERATION_SCOPE"
            elif bool(record.get("retirement_requested")):
                disposition = "RETIRE"
                reason = str(record.get("retirement_reason") or "DURABLE_INTENT")
            elif retention_generations is not None or generation is not None:
                disposition = "RETIRE"
                reason = "DOCUMENT_NOT_FOUND_IN_ROCKSDB"

            plan = {
                "record_id": record["record_id"],
                "tenant_id": record["tenant_id"],
                "doc_id": record["doc_id"],
                "representation": record["representation"],
                "identity": identity.to_owner(),
                "cache_artifact_identity": identity.artifact_identity,
                "cache_incarnation": identity.cache_incarnation,
                "namespace_scope": namespace_scope,
                "lifecycle_state": lifecycle,
                "disposition": disposition,
                "reason": reason,
            }
            plans.append(plan)
            if disposition == "RETIRE":
                eligible.append((record, identity))

        eligible_identities = {identity for _, identity in eligible}
        unscoped_pin_claims = set(parsed_pin_claims) - eligible_identities
        if unscoped_pin_claims:
            raise ValueError(
                "pin_release_claims must name an exact retirement-eligible owner"
            )

        actions: list[dict[str, Any]] = []
        chunks_reclaimed = 0
        allocator_releases: list[dict[str, Any]] = []
        if not dry_run and self.daser is not None:
            for record, identity in eligible:
                foreground_claim = self._claim_pending_retirement_for_gc(
                    identity
                )
                if foreground_claim["state"] == "BACKGROUND_IN_FLIGHT":
                    # Do not overlap a compensation RPC for the same exact
                    # owner.  The action makes the actual executor explicit;
                    # a later product-GC call can claim the next retry window.
                    actions.append(
                        {
                            "identity": identity.to_owner(),
                            "status": "RETIREMENT_PENDING",
                            "retired": None,
                            "drained": None,
                            "released": None,
                            "reason": (
                                f"SCOPED_GC:{record['tenant_id']}:"
                                f"{record['doc_id']}"
                            ),
                            "retirement_executor": (
                                "BACKGROUND_COMPENSATION_IN_FLIGHT"
                            ),
                            "foreground_claim": foreground_claim,
                            "pin_release_claims": [
                                {
                                    "owner": identity.to_owner(),
                                    "pin_id": pin_id,
                                    "status": "DEFERRED_BACKGROUND_IN_FLIGHT",
                                }
                                for pin_id in parsed_pin_claims.get(identity, [])
                            ],
                        }
                    )
                    continue

                # A background attempt can finish after GC selected the
                # durable record but before the foreground claim.  Re-read the
                # ledger so that completion is attributed to the worker
                # instead of being presented as a product-GC release.
                latest_record = self._owner_record(identity)
                if (
                    foreground_claim["state"] == "NO_PENDING_RETRY"
                    and latest_record is not None
                    and self.owner_ledger.is_terminal(latest_record)
                ):
                    release_evidence = latest_record.get("release_evidence")
                    actions.append(
                        {
                            "identity": identity.to_owner(),
                            "status": "RELEASED",
                            "retired": None,
                            "drained": None,
                            "released": (
                                copy.deepcopy(dict(release_evidence))
                                if isinstance(release_evidence, Mapping)
                                else None
                            ),
                            "reason": (
                                f"SCOPED_GC:{record['tenant_id']}:"
                                f"{record['doc_id']}"
                            ),
                            "retirement_executor": (
                                "BACKGROUND_COMPENSATION_COMPLETED_BEFORE_CLAIM"
                            ),
                            "foreground_claim": foreground_claim,
                            "pin_release_claims": [
                                {
                                    "owner": identity.to_owner(),
                                    "pin_id": pin_id,
                                    "status": "NOT_EXECUTED_OWNER_ALREADY_TERMINAL",
                                }
                                for pin_id in parsed_pin_claims.get(identity, [])
                            ],
                            "ledger_record": copy.deepcopy(latest_record),
                        }
                    )
                    continue

                executor = (
                    "PRODUCT_GC_FOREGROUND_CLAIM"
                    if bool(foreground_claim["claimed"])
                    else "PRODUCT_GC_DIRECT"
                )
                released_pin_claims: list[dict[str, Any]] = []
                pin_release_error: dict[str, Any] | None = None
                # Product GC owns this exact retirement now.  Release any
                # caller-declared DaseR pins only after the atomic claim and
                # before retire/drain/release, eliminating the unpin-to-GC
                # race with the background compensation worker.
                for pin_id in parsed_pin_claims.get(identity, []):
                    try:
                        response = self.daser.unpin(identity.to_owner(), pin_id)
                    except Exception as exc:  # noqa: BLE001 - retirement still queues
                        pin_release_error = self._retirement_error(exc)
                        released_pin_claims.append(
                            {
                                "owner": identity.to_owner(),
                                "pin_id": pin_id,
                                "status": "UNPIN_FAILED",
                                "error": pin_release_error,
                            }
                        )
                        break
                    released_pin_claims.append(
                        {
                            "owner": identity.to_owner(),
                            "pin_id": pin_id,
                            "status": "UNPINNED_BY_PRODUCT_GC",
                            "response": copy.deepcopy(response),
                        }
                    )
                event = self._retire_owner_if_present(
                    identity,
                    reason=f"SCOPED_GC:{record['tenant_id']}:{record['doc_id']}",
                    retirement_executor=executor,
                    foreground_claim=foreground_claim,
                )
                event["pin_release_claims"] = released_pin_claims
                if pin_release_error is not None:
                    event["pin_release_error"] = pin_release_error
                actions.append(event)

            for action in actions:
                released = action.get("released")
                if isinstance(released, Mapping):
                    reclaimed = released.get("chunks_reclaimed")
                    if isinstance(reclaimed, int) and not isinstance(reclaimed, bool):
                        chunks_reclaimed += max(0, reclaimed)
                    allocator = released.get("allocator_reclamation")
                    if isinstance(allocator, Mapping):
                        allocator_releases.append(copy.deepcopy(dict(allocator)))

        allocator_evidence = self._aggregate_allocator_reclamation(
            allocator_releases
        )
        bytes_reclaimed = allocator_evidence.get("freed_bytes_total")
        physical_release_complete = allocator_evidence.get(
            "physical_release_complete"
        )
        physical_reclamation_performed = (
            allocator_evidence.get("status") == "VERIFIED_ALLOCATOR_DELTAS"
            and physical_release_complete is True
            and isinstance(bytes_reclaimed, int)
            and not isinstance(bytes_reclaimed, bool)
            and bytes_reclaimed > 0
        )

        with self._retirement_condition:
            retirement_events = copy.deepcopy(self._retirement_events)
            pending_retirements = [
                identity.to_owner() for identity in self._pending_retirements
            ]
        action_status_counts: dict[str, int] = {}
        for action in actions:
            status = str(action.get("status", "UNKNOWN"))
            action_status_counts[status] = action_status_counts.get(status, 0) + 1
        completed_actions = action_status_counts.get("RELEASED", 0)
        pending_actions = sum(
            count
            for status, count in action_status_counts.items()
            if status.startswith("RETIREMENT_PENDING")
        )
        executor_counts: dict[str, int] = {}
        for action in actions:
            executor = str(action.get("retirement_executor", "UNKNOWN"))
            executor_counts[executor] = executor_counts.get(executor, 0) + 1

        if dry_run:
            execution = "DRY_RUN"
        elif self.daser is None:
            execution = "BLOCKED_DASER_NOT_CONFIGURED"
        elif not eligible:
            execution = "IDEMPOTENT_NOOP"
        elif completed_actions == len(eligible):
            execution = "SCOPED_DASER_RETIRE_DRAIN_RELEASE"
        elif pending_actions:
            execution = "SCOPED_DASER_RETIRE_DRAIN_RELEASE_PENDING"
        else:
            execution = "SCOPED_DASER_RETIRE_DRAIN_RELEASE_PARTIAL"
        return {
            "schema": "revkv.native.gc.v2",
            "dry_run": dry_run,
            "scope": (
                "SERVICE_OBSERVED_OWNERS"
                if tenant_id is None
                else {
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "generation": generation,
                }
            ),
            "retention_generations": retention_generations,
            "pin_release_claim_count": len(seen_pin_claims),
            "owner_ledger": {
                **self.owner_ledger.boundary(),
                "records_considered": len(records),
            },
            "plans": plans,
            "actions": actions,
            "action_summary": {
                "eligible": len(eligible),
                "completed_release": completed_actions,
                "pending_retry": pending_actions,
                "status_counts": action_status_counts,
                "executor_counts": executor_counts,
            },
            "retirement_events": retirement_events,
            "pending_retirements": pending_retirements,
            "execution": execution,
            # Owner/chunk reclamation is a logical reference-count transition.
            # Claim physical reusable space only when DaseR supplied a valid
            # multi-tier allocator delta, reported no deferred IO-pinned
            # extents, and exposed a positive byte count in the documented
            # tensor-parallel aggregate scope.
            "physical_reclamation_performed": physical_reclamation_performed,
            "physical_reclamation_path": "DASER_REFERENCE_COUNTED_SCOPED_RELEASE",
            "chunks_reclaimed": chunks_reclaimed,
            "bytes_reclaimed": bytes_reclaimed,
            "filesystem_bytes_freed": None,
            "allocator_reclamation": allocator_evidence,
            "reusable_space": {
                "status": (
                    "RELEASE_DEFERRED_IO_PINNED"
                    if physical_release_complete is False
                    else (
                        "DASER_CHUNKS_RECLAIMED_AND_REUSABLE"
                        if physical_reclamation_performed
                        else (
                            "ALLOCATOR_BYTES_REPORTED_PHYSICAL_COMPLETION_UNVERIFIED"
                            if isinstance(bytes_reclaimed, int)
                            and not isinstance(bytes_reclaimed, bool)
                            and bytes_reclaimed > 0
                            else "NO_PHYSICAL_BYTES_RELEASED_OR_NOT_EXECUTED"
                        )
                    )
                ),
                "chunks": chunks_reclaimed,
                "bytes": bytes_reclaimed,
                "bytes_per_tensor_parallel_rank_lane": allocator_evidence.get(
                    "freed_bytes_per_rank_lane"
                ),
                "filesystem_shrink_claimed": False,
            },
            "shared_object_safety": {
                "mechanism": "DASER_OWNER_REFERENCE_COUNTING",
                "release_only_unshared_objects": True,
                "cross_document_isolation_scope": "EXACT_OWNER_IDENTITY",
            },
        }

    @staticmethod
    def _aggregate_allocator_reclamation(
        releases: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate disjoint release deltas without counting used/free twice."""

        if not releases:
            return {
                "status": "NOT_REPORTED",
                "release_count": 0,
                "byte_scope": None,
                "tensor_parallel_size": None,
                "delta_by_tier": {},
                "freed_bytes_per_rank_lane": None,
                "freed_bytes_total": None,
                "immediate_bytes_released_by_tier": {},
                "deferred_io_pinned_by_tier": {},
                "physical_release_complete": None,
                "releases": [],
            }
        scope: str | None = None
        tensor_parallel_size: int | None = None
        delta_by_tier: dict[str, dict[str, int]] = {}
        immediate_by_tier: dict[str, int] = {}
        deferred_by_tier: dict[str, dict[str, int]] = {}
        physical_release_complete = True
        physical_completion_reported = True
        valid = True
        for release in releases:
            current_scope = release.get("byte_scope")
            current_tp = release.get("tensor_parallel_size")
            before = release.get("before")
            after = release.get("after")
            delta = release.get("delta")
            immediate = release.get("immediate_bytes_released")
            deferred = release.get("deferred_io_pinned")
            release_complete = release.get("physical_release_complete")
            if (
                current_scope != "per_tensor_parallel_rank_lane"
                or isinstance(current_tp, bool)
                or not isinstance(current_tp, int)
                or current_tp < 1
                or not isinstance(before, Mapping)
                or not isinstance(after, Mapping)
                or not isinstance(delta, Mapping)
            ):
                valid = False
                continue
            if (
                not isinstance(immediate, Mapping)
                or not isinstance(deferred, Mapping)
                or not isinstance(release_complete, bool)
            ):
                # Older DaseR responses can still prove allocator deltas, but
                # cannot prove whether detached IO-pinned extents remain.
                physical_completion_reported = False
                immediate = {}
                deferred = {}
            if scope is None:
                scope = current_scope
                tensor_parallel_size = current_tp
            elif scope != current_scope or tensor_parallel_size != current_tp:
                valid = False
                continue
            for tier, raw_change in delta.items():
                raw_before = before.get(tier)
                raw_after = after.get(tier)
                if (
                    not isinstance(tier, str)
                    or not tier
                    or not isinstance(raw_change, Mapping)
                    or not isinstance(raw_before, Mapping)
                    or not isinstance(raw_after, Mapping)
                ):
                    valid = False
                    continue
                fields: dict[str, int] = {}
                for field in ("used", "free", "holes", "largest_free"):
                    value = raw_change.get(field)
                    if isinstance(value, bool) or not isinstance(value, int):
                        valid = False
                        break
                    before_value = raw_before.get(field)
                    after_value = raw_after.get(field)
                    if (
                        isinstance(before_value, bool)
                        or not isinstance(before_value, int)
                        or isinstance(after_value, bool)
                        or not isinstance(after_value, int)
                        or after_value - before_value != value
                    ):
                        valid = False
                        break
                    fields[field] = value
                else:
                    # One physical byte is represented both as used decreasing
                    # and free increasing.  Count the free delta exactly once
                    # and require the allocator conservation identity.
                    if fields["free"] != -fields["used"] or fields["free"] < 0:
                        valid = False
                        continue
                    raw_immediate = immediate.get(tier)
                    raw_deferred = deferred.get(tier)
                    if physical_completion_reported and (
                        isinstance(raw_immediate, bool)
                        or not isinstance(raw_immediate, int)
                        or raw_immediate != fields["free"]
                        or not isinstance(raw_deferred, Mapping)
                        or isinstance(raw_deferred.get("copies"), bool)
                        or not isinstance(raw_deferred.get("copies"), int)
                        or int(raw_deferred["copies"]) < 0
                        or isinstance(raw_deferred.get("bytes"), bool)
                        or not isinstance(raw_deferred.get("bytes"), int)
                        or int(raw_deferred["bytes"]) < 0
                    ):
                        valid = False
                        continue
                    aggregate = delta_by_tier.setdefault(
                        tier,
                        {"used": 0, "free": 0, "holes": 0, "largest_free": 0},
                    )
                    for field, value in fields.items():
                        aggregate[field] += value
                    if physical_completion_reported:
                        immediate_by_tier[tier] = (
                            immediate_by_tier.get(tier, 0) + int(raw_immediate)
                        )
                        pinned = deferred_by_tier.setdefault(
                            tier, {"copies": 0, "bytes": 0}
                        )
                        pinned["copies"] += int(raw_deferred["copies"])
                        pinned["bytes"] += int(raw_deferred["bytes"])
            if physical_completion_reported:
                release_has_deferred = any(
                    int(value.get("bytes", -1)) > 0
                    for value in deferred.values()
                    if isinstance(value, Mapping)
                )
                if bool(release_complete) == release_has_deferred:
                    valid = False
                physical_release_complete = (
                    physical_release_complete and bool(release_complete)
                )
        if not valid or scope is None or tensor_parallel_size is None:
            return {
                "status": "INVALID_OR_MIXED_EVIDENCE_UNCLAIMED",
                "release_count": len(releases),
                "byte_scope": scope,
                "tensor_parallel_size": tensor_parallel_size,
                "delta_by_tier": delta_by_tier,
                "freed_bytes_per_rank_lane": None,
                "freed_bytes_total": None,
                "immediate_bytes_released_by_tier": immediate_by_tier,
                "deferred_io_pinned_by_tier": deferred_by_tier,
                "physical_release_complete": None,
                "releases": releases,
            }
        freed_per_lane = sum(
            max(0, change["free"]) for change in delta_by_tier.values()
        )
        return {
            "status": "VERIFIED_ALLOCATOR_DELTAS",
            "release_count": len(releases),
            "byte_scope": scope,
            "tensor_parallel_size": tensor_parallel_size,
            "delta_by_tier": delta_by_tier,
            "freed_bytes_per_rank_lane": freed_per_lane,
            "freed_bytes_total": freed_per_lane * tensor_parallel_size,
            "immediate_bytes_released_by_tier": immediate_by_tier,
            "deferred_io_pinned_by_tier": deferred_by_tier,
            "physical_release_complete": (
                physical_release_complete
                if physical_completion_reported
                else None
            ),
            "releases": releases,
        }

    def physical_compact(
        self, tenant_id: str | None = None, doc_id: str | None = None
    ) -> dict[str, Any]:
        self._require_open()
        return self.store.compact(tenant_id=tenant_id, doc_id=doc_id)

    def maintenance_decision(
        self,
        tenant_id: str,
        doc_id: str,
        *,
        semantic_risk: str = "UNKNOWN",
        compaction_opportunity: bool = False,
        _view: Mapping[str, Any] | None = None,
        _projected_patch_count_delta: int = 0,
        _projected_patch_bytes_delta: int = 0,
        _allow_remote_status: bool = True,
    ) -> dict[str, Any]:
        """Evaluate only observed edit/read, cache, and semantic factors."""

        self._require_open()
        try:
            risk = SemanticRisk(semantic_risk.upper())
        except (AttributeError, ValueError) as exc:
            raise TypeError("semantic_risk must be LOW, HIGH, or UNKNOWN") from exc
        if not isinstance(compaction_opportunity, bool):
            raise TypeError("compaction_opportunity must be boolean")
        if not isinstance(_allow_remote_status, bool):
            raise TypeError("_allow_remote_status must be boolean")
        for name, value in (
            ("_projected_patch_count_delta", _projected_patch_count_delta),
            ("_projected_patch_bytes_delta", _projected_patch_bytes_delta),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise TypeError(f"{name} must be a nonnegative integer")

        started = time.perf_counter_ns()
        self.store.get_latest(tenant_id, doc_id)
        read_cost_us = (time.perf_counter_ns() - started) // 1000
        view = (
            dict(_view)
            if _view is not None
            else self.store.get_inference_view(tenant_id, doc_id)
        )
        patches = list(view.get("ordered_patches", []))
        patch_bytes = 0
        for patch in patches:
            replacement = _decode_base64(patch.get("replacement_base64"), "replacement_base64")
            patch_bytes += len(replacement) + max(
                0,
                int(patch.get("end_byte", 0)) - int(patch.get("start_byte", 0)),
            )

        cache_coverage: float | None = None
        cache_recently_hit: bool | None = None
        observation: Mapping[str, Any] | None = None
        observation_age_ms: float | None = None
        observation_fresh = False
        remote_status: Mapping[str, Any] | None = None
        remote_status_source = "NOT_CONFIGURED"
        if self.compute_signature is not None:
            identity = self._cache_identity(view)
            self._track_owner(view, identity, "DELTA")
            observation = self._cache_observation(identity)
            if _allow_remote_status and self.daser is not None:
                try:
                    live_status = self.daser.status(identity.to_owner())
                    durable_record = self.owner_ledger.record_remote(
                        identity, live_status, source="maintenance-status"
                    )
                    remote_audit = (
                        durable_record.get("last_remote_status")
                        if isinstance(durable_record, Mapping)
                        else None
                    )
                    transition_applied = bool(
                        isinstance(remote_audit, Mapping)
                        and remote_audit.get(
                            "authoritative_transition_applied", False
                        )
                    )
                    remote_status = self._accepted_durable_remote_status(
                        durable_record,
                        live_status,
                        transition_applied=transition_applied,
                    )
                    remote_status_source = (
                        "LIVE_DASER"
                        if transition_applied
                        else "DURABLE_LEDGER_REJECTED_LIVE"
                    )
                except DaseRError as exc:
                    if exc.details.get("status_code") == 404:
                        remote_status_source = "LIVE_DASER_MISSING"
                        durable_record = self.owner_ledger.record_missing(
                            identity, exc.to_dict(), source="maintenance-status"
                        )
                    else:
                        remote_status_source = "DASER_UNAVAILABLE"
                        durable_record = self.owner_ledger.record_unavailable(
                            identity, exc.to_dict(), source="maintenance-status"
                        )
                    remote_status = self._accepted_durable_remote_status(
                        durable_record,
                        None,
                        transition_applied=False,
                    )
            elif isinstance(observation, Mapping) and isinstance(
                observation.get("owner_status"), Mapping
            ):
                remote_status = dict(observation["owner_status"])
                remote_status_source = "CACHED_OBSERVATION"
        live_owner_eligible = False
        remote_owner_state: str | None = None
        remote_missing_chunk_count: int | None = None
        if isinstance(remote_status, Mapping):
            remote_owner_state = str(remote_status.get("state", "")).upper()
            missing_chunks = remote_status.get("missing_chunk_keys")
            if isinstance(missing_chunks, list):
                remote_missing_chunk_count = len(missing_chunks)
            live_owner_eligible = (
                remote_owner_state == "ACTIVE"
                and remote_missing_chunk_count == 0
            )
            if remote_status_source == "LIVE_DASER" and not live_owner_eligible:
                remote_status_source = (
                    "LIVE_DASER_INCOMPLETE"
                    if remote_owner_state == "ACTIVE"
                    else "LIVE_DASER_NON_ACTIVE"
                )
        if observation is not None:
            observed_ns = observation.get("observed_ns")
            if isinstance(observed_ns, int):
                age_ns = max(0, time.time_ns() - observed_ns)
                observation_age_ms = age_ns / 1_000_000
                observation_fresh = age_ns <= self.cache_observation_ttl_ns
            stable_tokens = observation.get("stable_prefix_tokens")
            if (
                live_owner_eligible
                and
                isinstance(remote_status, Mapping)
                and isinstance(stable_tokens, int)
                and stable_tokens > 0
            ):
                covered = remote_status.get("covered_tokens")
                if isinstance(covered, int) and covered >= 0:
                    cache_coverage = min(1.0, covered / stable_tokens)
            hits = observation.get("cache_hits")
            if live_owner_eligible and observation_fresh and isinstance(hits, list):
                cache_recently_hit = bool(hits)
        decision = self.policy.decide(
            patch_count=len(patches) + _projected_patch_count_delta,
            patch_bytes=patch_bytes + _projected_patch_bytes_delta,
            read_cost_us=int(read_cost_us),
            cache_coverage_ratio=cache_coverage,
            cache_recently_hit=cache_recently_hit,
            semantic_risk=risk,
            compaction_opportunity=compaction_opportunity,
        )
        decision["observation"] = {
            "cache_observation_age_ms": observation_age_ms,
            "cache_observation_fresh": observation_fresh,
            "cache_observation_ttl_ms": self.cache_observation_ttl_ns / 1_000_000,
            "cache_status_source": remote_status_source,
            "remote_owner_state": remote_owner_state,
            "remote_missing_chunk_count": remote_missing_chunk_count,
            "live_owner_eligible": live_owner_eligible,
        }
        decision["source_identity"] = {
            "tenant_id": str(view["tenant_id"]),
            "doc_id": str(view["doc_id"]),
            "document_epoch": int(view["document_epoch"]),
            "generation": int(view["generation"]),
            "revision": int(view["revision"]),
            "sha256": str(view["sha256"]),
        }
        decision["projection"] = {
            "patch_count_delta": _projected_patch_count_delta,
            "patch_bytes_delta": _projected_patch_bytes_delta,
            "source_is_pre_mutation": bool(
                _projected_patch_count_delta or _projected_patch_bytes_delta
            ),
            "remote_status_lookup_allowed": _allow_remote_status,
        }
        return decision

    def opportunity_compact(
        self,
        tenant_id: str,
        doc_id: str,
        *,
        semantic_risk: str = "UNKNOWN",
    ) -> dict[str, Any]:
        """Run a real SST rewrite with policy-controlled native fusion."""

        decision = self.maintenance_decision(
            tenant_id,
            doc_id,
            semantic_risk=semantic_risk,
            compaction_opportunity=True,
        )
        before = dict(decision["source_identity"])
        integrated = decision["decision"] == "REBASE"
        compact_request: dict[str, Any] = {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "integrated": integrated,
        }
        if integrated:
            compact_request.update(
                {
                    "expected_revision": int(before["revision"]),
                    "expected_epoch": int(before["document_epoch"]),
                    "expected_generation": int(before["generation"]),
                    "expected_content_sha256": str(before["sha256"]),
                }
            )
        old_identity: CacheTaskIdentity | None = None
        old_full_identity: CacheTaskIdentity | None = None
        old_latest_blocks_identity: CacheTaskIdentity | None = None
        old_folded_identity: CacheTaskIdentity | None = None
        old_folded_stable_base_identity: CacheTaskIdentity | None = None
        prepared: list[CacheTaskIdentity] = []
        if integrated and self.daser is not None:
            recorded = self._recorded_owner_identities(
                before,
                (
                    "DELTA",
                    "FULL",
                    "LATEST_BLOCKS",
                    "FOLDED",
                    self._FOLDED_STABLE_BASE_REPRESENTATION,
                ),
            )
            old_identity = recorded.get("DELTA")
            old_full_identity = recorded.get("FULL")
            old_latest_blocks_identity = recorded.get("LATEST_BLOCKS")
            old_folded_identity = recorded.get("FOLDED")
            old_folded_stable_base_identity = recorded.get(
                self._FOLDED_STABLE_BASE_REPRESENTATION
            )
            for representation, recorded_identity in recorded.items():
                self._prepare_owner_retirement(
                    before,
                    recorded_identity,
                    representation,
                    reason="COMPACTION_GENERATION_PUBLICATION_PREPARED",
                )
                prepared.append(recorded_identity)
        try:
            native = self.store.compact(**compact_request)
        except Exception:
            if prepared:
                self._resolve_owner_retirement_intents(
                    prepared,
                    committed_reason="COMPACTION_GENERATION_SUPERSEDED_AFTER_ERROR",
                    abort_reason="COMPACTION_PUBLICATION_FAILED_OWNER_STILL_CURRENT",
                )
            raise
        after = self.store.get_inference_view(tenant_id, doc_id)
        generation_changed = int(after["generation"]) != int(before["generation"])
        unrequested_generation_publication = generation_changed and not integrated
        outbox_reconciliation: dict[str, Any] | None = None
        if unrequested_generation_publication:
            # A normal CompactionJob may have installed an already-armed Base
            # after the policy snapshot but before this physical KEEP call
            # acquired the native write fence.  Its native outbox is the
            # durable owner-retirement authority; do not pretend this call
            # requested the publication or assert that prepared identities
            # exist.
            outbox_reconciliation = self._refresh_native_outbox()
        resolutions = (
            self._resolve_owner_retirement_intents(
                prepared,
                committed_reason="COMPACTION_GENERATION_SUPERSEDED",
                abort_reason="COMPACTION_KEEP_OWNER_STILL_CURRENT",
            )
            if prepared
            else {}
        )
        cache_retirement: dict[str, Any] | None = None
        full_cache_retirement: dict[str, Any] | None = None
        latest_blocks_cache_retirement: dict[str, Any] | None = None
        folded_cache_retirement: dict[str, Any] | None = None
        folded_stable_base_cache_retirement: dict[str, Any] | None = None
        cache_task: dict[str, Any] | None = None
        if generation_changed and self.daser is not None:
            new_identity = self._cache_identity(after)
            self.tasks.cancel_stale(new_identity)
            if (
                old_identity is not None
                and resolutions.get(old_identity) == "COMMITTED_STALE"
            ):
                cache_retirement = self._retire_owner_if_present(
                    old_identity,
                    reason="COMPACTION_GENERATION_SUPERSEDED",
                )
            if (
                old_full_identity is not None
                and resolutions.get(old_full_identity) == "COMMITTED_STALE"
            ):
                full_cache_retirement = self._retire_owner_if_present(
                    old_full_identity,
                    reason="COMPACTION_GENERATION_SUPERSEDED",
                )
            if (
                old_latest_blocks_identity is not None
                and resolutions.get(old_latest_blocks_identity)
                == "COMMITTED_STALE"
            ):
                latest_blocks_cache_retirement = self._retire_owner_if_present(
                    old_latest_blocks_identity,
                    reason="COMPACTION_GENERATION_SUPERSEDED",
                )
            if (
                old_folded_identity is not None
                and resolutions.get(old_folded_identity) == "COMMITTED_STALE"
            ):
                folded_cache_retirement = self._retire_owner_if_present(
                    old_folded_identity,
                    reason="COMPACTION_GENERATION_SUPERSEDED",
                )
            if (
                old_folded_stable_base_identity is not None
                and resolutions.get(old_folded_stable_base_identity)
                == "COMMITTED_STALE"
            ):
                folded_stable_base_cache_retirement = (
                    self._retire_owner_if_present(
                        old_folded_stable_base_identity,
                        reason="COMPACTION_GENERATION_SUPERSEDED",
                    )
                )
            if self.rebuild_policy == "eager":
                self._track_owner(after, new_identity, "DELTA")
                base_text, patches_text = self._model_material(after)
                work_artifact = self._cache_work_artifact(
                    after, "DELTA", base_text, patches_text, self.eager_cache_salt
                )
                cache_task = self._schedule_cache_task(
                    new_identity,
                    work_artifact,
                    tenant_id,
                    doc_id,
                    after,
                    lambda: self._warm_operation(
                        tenant_id,
                        doc_id,
                        after,
                        new_identity,
                        base_text,
                        patches_text,
                    ),
                )
        return {
            "schema": "revkv.native.opportunity-compaction.v1",
            "decision": decision,
            "native_compaction": native,
            "integrated_rebase_enabled": integrated,
            "integrated_rebase_requested": integrated,
            "integrated_rebase_eligible": bool(
                native.get("rebase", {}).get("eligible", False)
            ),
            "integrated_rebase_attempted": bool(
                native.get("rebase", {}).get("attempted", False)
            ),
            "integrated_rebase_keep_reasons": dict(
                native.get("rebase", {}).get("keep_reasons", {})
            ),
            "cpu_base_published": generation_changed,
            "unrequested_generation_publication": (
                unrequested_generation_publication
            ),
            "outbox_reconciliation": outbox_reconciliation,
            "old_generation": int(before["generation"]),
            "new_generation": int(after["generation"]),
            "cache_retirement": cache_retirement,
            "full_cache_retirement": full_cache_retirement,
            "latest_blocks_cache_retirement": latest_blocks_cache_retirement,
            "folded_cache_retirement": folded_cache_retirement,
            "folded_stable_base_cache_retirement": (
                folded_stable_base_cache_retirement
            ),
            "cache_task": cache_task,
            "owner_intent_resolution": {
                identity.key: outcome for identity, outcome in resolutions.items()
            },
        }

    def snapshot(self, tenant_id: str | None = None, doc_id: str | None = None) -> dict[str, Any]:
        self._require_open()
        return self.store.snapshot(tenant_id=tenant_id, doc_id=doc_id)

    def trace(self, *, clear: bool = False) -> dict[str, Any]:
        self._require_open()
        return self.store.trace(clear=clear)

    def close(self) -> dict[str, Any]:
        with self._close_lock:
            with self._lease_condition:
                first_close = not self._closed
                if first_close:
                    # Fence admission while holding the same condition used by
                    # _external_inference_lease.  Existing calls may finish;
                    # no new DaseR/vLLM call can acquire the native handle.
                    self._closed = True
            # An already admitted outbox refresh owns this lock until every
            # native ledger call and retirement selection is complete.  Once
            # close acquires it, the `_closed` fence above prevents a delayed
            # refresh from entering after the native handle is released.
            with self._outbox_reconciliation_lock:
                if first_close:
                    self._source_binding_memo.clear()
                    self._close_task_result = self.tasks.close()
                    self._close_retirement_result = (
                        self._close_retirement_compensation()
                    )

                deadline = time.monotonic() + self._RETIREMENT_CLOSE_WAIT_SECONDS
                with self._lease_condition:
                    while self._active_external_leases:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._lease_condition.wait(timeout=remaining)
                    active_external_leases = self._active_external_leases

                if active_external_leases == 0 and not self.store.closed:
                    self._store_close_result = self.store.close()
                store_closed = bool(self.store.closed)
                result = dict(self._store_close_result or {})
                result["closed"] = store_closed
                close_result = {
                    **result,
                    "idempotent": not first_close,
                    "close_pending": not store_closed,
                    "native_store_closed": store_closed,
                    "active_external_leases": active_external_leases,
                    "cache_tasks": copy.deepcopy(self._close_task_result),
                    "retirement_tasks": copy.deepcopy(
                        self._close_retirement_result
                    ),
                }
            # Profiler flush/join is deliberately outside the Owner/outbox and
            # native-store lifecycle locks. Trace failure is diagnostic only
            # and must not turn a durable business commit into a failed close.
            if (
                store_closed
                and self._profiler_owned
                and self._profile_close_result is None
            ):
                self._profile_close_result = self.profiler.close()
                self._profile_close_result["ownership"] = "SERVICE_OWNED"
            close_result["profiling"] = (
                copy.deepcopy(self._profile_close_result)
                if self._profile_close_result is not None
                else {
                    **self.profiler.status(),
                    "ownership": (
                        "SERVICE_OWNED" if self._profiler_owned else "CALLER_OWNED"
                    ),
                    "flush_deferred_until_native_close": not store_closed,
                }
            )
            return close_result


__all__ = ["NativeRevKVService"]
