"""Typed, non-authoritative Python facade over the RevKV native engine."""

from __future__ import annotations

import base64
import ctypes
import json
from pathlib import Path
import struct
import threading
from typing import Any, Mapping

from .abi import NativeABI, NativeBuildExpectation
from .errors import NativeStoreClosed


OPEN_SCHEMA = "revkv.native.open.v1"
REQUEST_SCHEMA = "revkv.native.request.v1"
READ_REPRESENTATIONS = frozenset(
    {"ORDERED", "LATEST_BLOCKS", "FOLDED_UPDATES_V2", "FULL_LATEST"}
)
COMPOUND_HUNKS_MAGIC = b"RKVHMV2\x00"
COMPOUND_HUNKS_VERSION = 1
MAX_COMPOUND_HUNKS = 256


def _text(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty) or "\x00" in value:
        raise TypeError(f"{name} must be {'a ' if allow_empty else 'a non-empty '}NUL-free string")
    value.encode("utf-8", errors="strict")
    return value


def _positive(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TypeError(f"{name} must be a positive integer")
    return value


def _nonnegative(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"{name} must be a nonnegative integer")
    return value


def _sha256(value: Any, name: str) -> str:
    value = _text(value, name)
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise TypeError(f"{name} must be 64 lowercase hex characters")
    return value


def _document_bytes(value: Any, name: str) -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8", errors="strict")
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be str or bytes")
    return value


def _b64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _record_json(value: Mapping[str, Any], name: str) -> str:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    try:
        encoded = json.dumps(
            dict(value),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        encoded.encode("utf-8", errors="strict")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise TypeError(f"{name} must be canonical JSON data") from exc
    return encoded


def encode_compound_hunks(hunks: list[Mapping[str, Any]]) -> bytes:
    """Encode canonical original-snapshot hunks for the native ABI.

    This is a transport format, not an alternative document authority.  The
    C++ engine independently validates order, ranges, UTF-8 boundaries,
    expected bytes, final hash and the single-revision publication contract.
    """

    if not isinstance(hunks, list) or not hunks:
        raise TypeError("hunks must be a non-empty list")
    if len(hunks) > MAX_COMPOUND_HUNKS:
        raise TypeError(f"hunks exceeds the {MAX_COMPOUND_HUNKS} hunk limit")
    payload = bytearray(COMPOUND_HUNKS_MAGIC)
    payload.extend(struct.pack(">HI", COMPOUND_HUNKS_VERSION, len(hunks)))
    cursor = 0
    for index, raw in enumerate(hunks):
        if not isinstance(raw, Mapping):
            raise TypeError(f"hunks[{index}] must be a mapping")
        start = _nonnegative(raw.get("start_byte"), f"hunks[{index}].start_byte")
        end = _nonnegative(raw.get("end_byte"), f"hunks[{index}].end_byte")
        if start > end or start < cursor:
            raise TypeError("compound hunk ranges must be ordered and disjoint")
        expected = _document_bytes(
            raw.get("expected_old"), f"hunks[{index}].expected_old"
        )
        replacement = _document_bytes(
            raw.get("replacement"), f"hunks[{index}].replacement"
        )
        if len(expected) > 0xFFFFFFFF or len(replacement) > 0xFFFFFFFF:
            raise TypeError("compound hunk payload exceeds the binary ABI limit")
        payload.extend(struct.pack(">QQI", start, end, len(expected)))
        payload.extend(expected)
        payload.extend(struct.pack(">I", len(replacement)))
        payload.extend(replacement)
        cursor = end
    return bytes(payload)


class NativeDocumentStore:
    """One native document database handle.

    Validation here is transport hygiene only.  The modified RocksDB engine
    independently parses, validates, applies, hashes, conflicts, and persists
    every operation.
    """

    def __init__(
        self,
        *,
        abi: NativeABI,
        handle: ctypes.c_void_p,
        database_path: Path,
        open_result: Mapping[str, Any],
    ) -> None:
        self._abi = abi
        self._handle = handle
        self.database_path = database_path
        self.open_result = dict(open_result)
        database_id = self.open_result.get("database_id")
        if not isinstance(database_id, str) or not database_id or "\x00" in database_id:
            raise TypeError("native open result is missing a valid database_id")
        self.database_id = database_id
        self._lifecycle_condition = threading.Condition(threading.RLock())
        self._active_calls = 0
        self._closing = False

    @classmethod
    def open(
        cls,
        database_path: str | Path,
        *,
        library_path: str | Path,
        expected_patch_sha256: str,
        create_if_missing: bool = True,
        cdll_factory: Any = ctypes.CDLL,
    ) -> "NativeDocumentStore":
        if not isinstance(create_if_missing, bool):
            raise TypeError("create_if_missing must be boolean")
        database = Path(database_path)
        if not database.is_absolute():
            database = database.absolute()
        database = database.resolve(strict=False)
        abi = NativeABI.load(
            library_path,
            expectation=NativeBuildExpectation(expected_patch_sha256),
            cdll_factory=cdll_factory,
        )
        handle, result = abi.open_handle(
            {
                "schema": OPEN_SCHEMA,
                "database_path": str(database),
                "create_if_missing": create_if_missing,
            }
        )
        return cls(
            abi=abi,
            handle=handle,
            database_path=database,
            open_result=result,
        )

    def __enter__(self) -> "NativeDocumentStore":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    @property
    def closed(self) -> bool:
        with self._lifecycle_condition:
            return not bool(self._handle.value)

    @property
    def build_identity(self) -> dict[str, Any]:
        return dict(self._abi.build_identity)

    @property
    def native_library_path(self) -> str:
        return str(self._abi.library_path)

    def _call(self, operation: str, value: Mapping[str, Any]) -> dict[str, Any]:
        request = {"schema": REQUEST_SCHEMA, "operation": operation, **dict(value)}
        with self._lifecycle_condition:
            if self._closing or not bool(self._handle.value):
                raise NativeStoreClosed("native store is closed")
            self._active_calls += 1
            # The handle stays valid until this active-call lease is returned.
            handle = ctypes.c_void_p(self._handle.value)
        try:
            return self._abi.call(handle, operation, request)
        finally:
            with self._lifecycle_condition:
                self._active_calls -= 1
                self._lifecycle_condition.notify_all()

    @staticmethod
    def _identity(tenant_id: str, doc_id: str) -> dict[str, str]:
        return {
            "tenant_id": _text(tenant_id, "tenant_id"),
            "doc_id": _text(doc_id, "doc_id"),
        }

    def put_document(
        self,
        tenant_id: str,
        doc_id: str,
        content: str | bytes,
        request_id: str,
    ) -> dict[str, Any]:
        content_bytes = _document_bytes(content, "content")
        return self._call(
            "put",
            {
                **self._identity(tenant_id, doc_id),
                "content_base64": _b64(content_bytes),
                "request_id": _text(request_id, "request_id"),
            },
        )

    def patch_document(
        self,
        tenant_id: str,
        doc_id: str,
        expected_revision: int,
        start_byte: int,
        end_byte: int,
        replacement: str | bytes,
        request_id: str,
        *,
        expected_epoch: int,
        expected_old: str | bytes | None = None,
        expected_content_sha256: str | None = None,
        expected_generation: int | None = None,
        arm_natural_rebase_after_patch: bool = False,
        request_coordinate_system: str = "byte",
        request_start: int | None = None,
        request_end: int | None = None,
        result_content_sha256: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(arm_natural_rebase_after_patch, bool):
            raise TypeError("arm_natural_rebase_after_patch must be boolean")
        start = _nonnegative(start_byte, "start_byte")
        end = _nonnegative(end_byte, "end_byte")
        if start > end:
            raise TypeError("start_byte must not exceed end_byte")
        coordinate_system = _text(
            request_coordinate_system, "request_coordinate_system"
        )
        if coordinate_system not in {"byte", "char", "document"}:
            raise TypeError(
                "request_coordinate_system must be byte, char, or document"
            )
        if (request_start is None) != (request_end is None):
            raise TypeError("request_start and request_end must be supplied together")
        if coordinate_system == "char" and request_start is None:
            raise TypeError("character coordinates must preserve request_start/end")
        request: dict[str, Any] = {
            **self._identity(tenant_id, doc_id),
            "expected_revision": _positive(expected_revision, "expected_revision"),
            "expected_epoch": _positive(expected_epoch, "expected_epoch"),
            "start_byte": start,
            "end_byte": end,
            "replacement_base64": _b64(
                _document_bytes(replacement, "replacement")
            ),
            "request_id": _text(request_id, "request_id"),
            "arm_natural_rebase_after_patch": arm_natural_rebase_after_patch,
            "request_coordinate_system": coordinate_system,
        }
        if request_start is not None and request_end is not None:
            raw_start = _nonnegative(request_start, "request_start")
            raw_end = _nonnegative(request_end, "request_end")
            if raw_start > raw_end:
                raise TypeError("request_start must not exceed request_end")
            request["request_start"] = raw_start
            request["request_end"] = raw_end
        if expected_old is not None:
            request["expected_old_base64"] = _b64(
                _document_bytes(expected_old, "expected_old")
            )
        if expected_content_sha256 is not None:
            request["expected_content_sha256"] = _sha256(
                expected_content_sha256, "expected_content_sha256"
            )
        if expected_generation is not None:
            request["expected_generation"] = _positive(
                expected_generation, "expected_generation"
            )
        if result_content_sha256 is not None:
            request["result_content_sha256"] = _sha256(
                result_content_sha256, "result_content_sha256"
            )
        return self._call("patch", request)

    def patch_document_multi(
        self,
        tenant_id: str,
        doc_id: str,
        expected_revision: int,
        hunks: list[Mapping[str, Any]],
        request_id: str,
        *,
        expected_epoch: int,
        expected_content_sha256: str,
        result_content_sha256: str,
        expected_generation: int | None = None,
        arm_natural_rebase_after_patch: bool = False,
    ) -> dict[str, Any]:
        """Publish one native CompoundRevision containing disjoint hunks."""

        if not isinstance(arm_natural_rebase_after_patch, bool):
            raise TypeError("arm_natural_rebase_after_patch must be boolean")
        encoded_hunks = encode_compound_hunks(hunks)
        request: dict[str, Any] = {
            **self._identity(tenant_id, doc_id),
            "expected_revision": _positive(expected_revision, "expected_revision"),
            "expected_epoch": _positive(expected_epoch, "expected_epoch"),
            "expected_content_sha256": _sha256(
                expected_content_sha256, "expected_content_sha256"
            ),
            "result_content_sha256": _sha256(
                result_content_sha256, "result_content_sha256"
            ),
            "compound_hunks_base64": _b64(encoded_hunks),
            "request_id": _text(request_id, "request_id"),
            "arm_natural_rebase_after_patch": arm_natural_rebase_after_patch,
        }
        if expected_generation is not None:
            request["expected_generation"] = _positive(
                expected_generation, "expected_generation"
            )
        return self._call("patch_multi", request)

    def mutation_replay(
        self,
        tenant_id: str,
        doc_id: str,
        document_epoch: int,
        request_id: str,
    ) -> dict[str, Any]:
        return self._call(
            "mutation_replay",
            {
                **self._identity(tenant_id, doc_id),
                "document_epoch": _positive(document_epoch, "document_epoch"),
                "request_id": _text(request_id, "request_id"),
            },
        )

    def get_latest(self, tenant_id: str, doc_id: str) -> dict[str, Any]:
        return self._call("get_latest", self._identity(tenant_id, doc_id))

    def get_inference_view(self, tenant_id: str, doc_id: str) -> dict[str, Any]:
        return self._call(
            "get_inference_view", self._identity(tenant_id, doc_id)
        )

    def get_policy_metadata(self, tenant_id: str, doc_id: str) -> dict[str, Any]:
        """Read version-bound policy state without constructing a prompt.

        The native engine recovers and decodes the authoritative document state,
        but deliberately does not materialize the latest bytes, replay Patch
        contents, serialize the history, or build any inference representation.
        """

        return self._call(
            "get_policy_metadata", self._identity(tenant_id, doc_id)
        )

    def get_projection_bundle(self, tenant_id: str, doc_id: str) -> dict[str, Any]:
        """Read all deterministic inference representations from one snapshot.

        The native operation decodes the document state once and replays its
        Patch chain once.  ``LATEST_BLOCKS`` carries an explicit
        ``UNSUPPORTED`` status and ``FULL_LATEST`` fallback instead of
        silently discarding edits outside the bounded block grammar.
        """

        return self._call(
            "get_projection_bundle", self._identity(tenant_id, doc_id)
        )

    def get_read_view(
        self,
        tenant_id: str,
        doc_id: str,
        representation: str,
    ) -> dict[str, Any]:
        """Select one representation without coupling it to KEEP/REBASE."""

        kind = _text(representation, "representation")
        if kind not in READ_REPRESENTATIONS:
            raise TypeError(
                "representation must be ORDERED, LATEST_BLOCKS, "
                "FOLDED_UPDATES_V2, or FULL_LATEST"
            )
        bundle = self.get_projection_bundle(tenant_id, doc_id)
        representations = bundle.get("representations")
        if not isinstance(representations, Mapping):
            raise TypeError("native projection bundle is missing representations")
        selected = representations.get(kind)
        if not isinstance(selected, Mapping):
            raise TypeError(f"native projection bundle is missing {kind}")
        # Return the native object unchanged in meaning.  In particular an
        # unsupported LATEST_BLOCKS request remains visibly unsupported and
        # contains its FULL_LATEST fallback reason/content.
        return dict(selected)

    def begin_inference(self, tenant_id: str, doc_id: str) -> dict[str, Any]:
        """Pin one exact native view until ``end_inference`` is called."""

        return self._call(
            "begin_inference", self._identity(tenant_id, doc_id)
        )

    def end_inference(self, lease_id: int) -> dict[str, Any]:
        return self._call(
            "end_inference", {"lease_id": _positive(lease_id, "lease_id")}
        )

    def rebase_document(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        expected_epoch: int,
        expected_revision: int | None = None,
        expected_generation: int | None = None,
        expected_content_sha256: str | None = None,
        reason: str = "manual",
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            **self._identity(tenant_id, doc_id),
            "request_id": _text(request_id, "request_id"),
            "reason": _text(reason, "reason"),
            "expected_epoch": _positive(expected_epoch, "expected_epoch"),
        }
        for name, value in (
            ("expected_revision", expected_revision),
            ("expected_generation", expected_generation),
        ):
            if value is not None:
                request[name] = _positive(value, name)
        if expected_content_sha256 is not None:
            request["expected_content_sha256"] = _sha256(
                expected_content_sha256, "expected_content_sha256"
            )
        return self._call("rebase", request)

    def delete_document(
        self,
        tenant_id: str,
        doc_id: str,
        request_id: str,
        *,
        expected_revision: int,
        expected_epoch: int,
        expected_content_sha256: str | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            **self._identity(tenant_id, doc_id),
            "request_id": _text(request_id, "request_id"),
            "expected_revision": _positive(expected_revision, "expected_revision"),
            "expected_epoch": _positive(expected_epoch, "expected_epoch"),
        }
        if expected_content_sha256 is not None:
            request["expected_content_sha256"] = _sha256(
                expected_content_sha256, "expected_content_sha256"
            )
        return self._call("delete", request)

    def compact(
        self,
        *,
        tenant_id: str | None = None,
        doc_id: str | None = None,
        integrated: bool = False,
        expected_revision: int | None = None,
        expected_epoch: int | None = None,
        expected_generation: int | None = None,
        expected_content_sha256: str | None = None,
    ) -> dict[str, Any]:
        if (tenant_id is None) != (doc_id is None):
            raise TypeError("tenant_id and doc_id must be supplied together")
        if not isinstance(integrated, bool):
            raise TypeError("integrated must be boolean")
        if integrated and tenant_id is None:
            raise TypeError("integrated compaction requires tenant_id and doc_id")
        expectations = {
            "expected_revision": expected_revision,
            "expected_epoch": expected_epoch,
            "expected_generation": expected_generation,
            "expected_content_sha256": expected_content_sha256,
        }
        if integrated and any(value is None for value in expectations.values()):
            raise TypeError(
                "integrated compaction requires the complete source identity"
            )
        if not integrated and any(value is not None for value in expectations.values()):
            raise TypeError(
                "source identity is only valid for integrated compaction"
            )
        request: dict[str, Any] = {"integrated": integrated}
        if tenant_id is not None and doc_id is not None:
            request.update(self._identity(tenant_id, doc_id))
        if integrated:
            request.update(
                {
                    "expected_revision": _positive(
                        expected_revision, "expected_revision"
                    ),
                    "expected_epoch": _positive(expected_epoch, "expected_epoch"),
                    "expected_generation": _positive(
                        expected_generation, "expected_generation"
                    ),
                    "expected_content_sha256": _sha256(
                        expected_content_sha256, "expected_content_sha256"
                    ),
                }
            )
        return self._call("compact", request)

    def arm_compaction_plan(
        self, tenant_id: str, doc_id: str, *, source: Mapping[str, Any],
        qualified_plan_sha256: str,
    ) -> dict[str, Any]:
        """Durably bind a prequalified action; never trigger or wait for a Job.

        The next actual selected-source CompactionJob decides under existing
        native source/snapshot/pin/full-chain gates. A subsequent Patch clears
        the intent. No Generation changes at arm time.
        """
        if self.build_identity.get("source_bound_arm_only") is not True:
            raise RuntimeError("native arm-only capability unavailable; refusing legacy compact")
        request = dict(self._identity(tenant_id, doc_id), integrated=True, arm_only=True,
            qualified_plan_sha256=_sha256(qualified_plan_sha256, "qualified_plan_sha256"),
            expected_epoch=_positive(source.get("document_epoch"), "document_epoch"),
            expected_revision=_positive(source.get("revision"), "revision"),
            expected_generation=_positive(source.get("generation"), "generation"),
            expected_content_sha256=_sha256(source.get("sha256"), "sha256"))
        response = self._call("compact", request)
        if (response.get("status") != "ARMED_NOT_EXECUTED"
                or response.get("plan_sha256") != qualified_plan_sha256
                or response.get("triggered_job") is not False
                or response.get("generation_changed") is not False):
            raise RuntimeError("native arm-only capability/receipt missing")
        return response

    def snapshot(
        self,
        *,
        tenant_id: str | None = None,
        doc_id: str | None = None,
    ) -> dict[str, Any]:
        if (tenant_id is None) != (doc_id is None):
            raise TypeError("tenant_id and doc_id must be supplied together")
        request: dict[str, Any] = {}
        if tenant_id is not None and doc_id is not None:
            request.update(self._identity(tenant_id, doc_id))
        return self._call("snapshot", request)

    def trace(self, *, clear: bool = False) -> dict[str, Any]:
        if not isinstance(clear, bool):
            raise TypeError("clear must be boolean")
        return self._call("trace", {"clear": clear})

    def ledger_apply(
        self,
        *,
        kind: str,
        record_id: str,
        record: Mapping[str, Any],
        expected_sequence: int | None = None,
    ) -> dict[str, Any]:
        if kind not in {"owner", "outbox"}:
            raise TypeError("kind must be owner or outbox")
        request: dict[str, Any] = {
            "kind": kind,
            "record_id": _text(record_id, "record_id"),
            "record_json": _record_json(record, "record"),
        }
        if expected_sequence is None:
            raise TypeError("ledger apply requires expected_sequence")
        request["expected_sequence"] = _nonnegative(
            expected_sequence, "expected_sequence"
        )
        return self._call("ledger_apply", request)

    @property
    def supports_ledger_get(self) -> bool:
        return self._abi.supports("ledger_get")

    def ledger_get(self, *, kind: str, record_id: str) -> dict[str, Any]:
        return self.ledger_get_many(kind=kind, record_ids=[record_id])

    def ledger_get_many(
        self, *, kind: str, record_ids: list[str]
    ) -> dict[str, Any]:
        if kind not in {"owner", "outbox"}:
            raise TypeError("kind must be owner or outbox")
        if not isinstance(record_ids, list) or len(record_ids) > 256:
            raise TypeError("ledger point read requires a list of at most 256 IDs")
        return self._call(
            "ledger_get",
            {"kind": kind, "record_ids": [_text(key, "record_id") for key in record_ids]},
        )

    def ledger_snapshot(
        self, *, audit_publications: bool = False, outbox_only: bool = False
    ) -> dict[str, Any]:
        request = {}
        if audit_publications:
            request["audit_publications"] = True
        if outbox_only:
            request["outbox_only"] = True
        return self._call("ledger_snapshot", request)

    @property
    def supports_owner_index(self) -> bool:
        return self._abi.supports("ledger_owner_index")

    def qualify_owner_index(self, *, expected_sequence: int) -> dict[str, Any]:
        """Explicit, bounded full audit/build; never a hidden lookup refresh."""
        return self._call("ledger_owner_index", {
            "mode": "qualify",
            "expected_sequence": _nonnegative(expected_sequence, "expected_sequence"),
        })

    def lookup_owner_index(
        self, scopes: list[Mapping[str, Any]], *, latest_only: bool = False
    ) -> dict[str, Any]:
        if not isinstance(scopes, list) or len(scopes) > 256:
            raise TypeError("owner lookup requires at most 256 complete scopes")
        if not isinstance(latest_only, bool):
            raise TypeError("latest_only must be boolean")
        return self._call("ledger_owner_index", {
            "mode": "lookup", "latest_only": latest_only,
            "scopes": [_record_json(scope, "scope") for scope in scopes],
        })

    @property
    def supports_related_owner_index(self) -> bool:
        return self._abi.supports("ledger_owner_related")

    def lookup_related_owner_index(
        self, kind: str, scope: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        if kind not in {"generation", "pending_outbox"}:
            raise TypeError("unknown related index kind")
        return self._call("ledger_owner_related", {
            "mode": kind, "scopes": [] if scope is None else [_record_json(scope, "scope")],
        })

    def close(self) -> dict[str, Any]:
        with self._lifecycle_condition:
            while self._closing:
                self._lifecycle_condition.wait()
                if not bool(self._handle.value):
                    return {"closed": True, "idempotent": True}
            if not bool(self._handle.value):
                return {"closed": True, "idempotent": True}
            self._closing = True
            while self._active_calls:
                self._lifecycle_condition.wait()
            handle = ctypes.c_void_p(self._handle.value)
        try:
            result = self._abi.close_handle(handle)
        finally:
            # The native close ABI is consuming: C++ deletes the handle before
            # constructing its response.  A malformed response or status must
            # therefore leave this wrapper closed rather than make a dangling
            # pointer available for a retry.
            with self._lifecycle_condition:
                self._handle = ctypes.c_void_p()
                self._closing = False
                self._lifecycle_condition.notify_all()
        return result


__all__ = [
    "COMPOUND_HUNKS_MAGIC",
    "COMPOUND_HUNKS_VERSION",
    "MAX_COMPOUND_HUNKS",
    "NativeDocumentStore",
    "OPEN_SCHEMA",
    "REQUEST_SCHEMA",
    "encode_compound_hunks",
]
