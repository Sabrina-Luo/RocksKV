"""Durable index of DaseR owners created by the native RevKV service.

New native stores keep the authoritative directory in a dedicated RocksDB
column family.  The JSON implementation remains for test doubles and as the
one-time, read-only migration source for databases created by older builds.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import struct
from collections.abc import Callable, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Iterator, TYPE_CHECKING

from .errors import NativeConflict, NativeEngineError
from .profiling import StructuredProfiler
from .tasks import CacheTaskIdentity

if TYPE_CHECKING:
    from .store import NativeDocumentStore


OWNER_LEDGER_SCHEMA = "revkv.native.owner-ledger.v1"
OWNER_LEDGER_MAX_BYTES = 32 * 1024 * 1024
OWNER_LEDGER_AUTHORITY = "ATOMIC_SIDECAR_NOT_ROCKSDB"
NATIVE_OWNER_LEDGER_AUTHORITY = "ROCKSDB_COLUMN_FAMILY"
NATIVE_OWNER_LEDGER_SCHEMA = "revkv.native.owner-ledger.v2"
SIDECAR_MIGRATION_SCHEMA = "revkv.native.sidecar-migration.v2"
OWNER_LEDGER_COVERAGE = "OWNERS_OBSERVED_BY_THIS_REVKV_SERVICE_AFTER_LEDGER_ADOPTION"
OWNER_NAMESPACE_DATABASE_SCOPED = "DATABASE_SCOPED"
OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID = "UNSCOPED_PRE_DATABASE_ID"
_OWNER_NAMESPACE_SCOPES = {
    OWNER_NAMESPACE_DATABASE_SCOPED,
    OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID,
}

_REMOTE_STATES = {
    "ACTIVE",
    "RECOVERED",
    "RETIRING",
    "RETIRED",
    "RELEASED",
}
# MISSING is an observation, not a durable tombstone: a store admitted before
# a crash may publish/attach later, and a restored DaseR index may make the
# owner visible on the next reconciliation.  Only a DaseR RELEASED tombstone
# is terminal.
_TERMINAL_STATES = {"RELEASED"}
_REMOTE_LIFECYCLE_RANK = {
    "ACTIVE": 1,
    "RECOVERED": 1,
    "RETIRING": 2,
    "RETIRED": 3,
    "RELEASED": 4,
}
_INTENT_STATES = {"NONE", "PREPARED", "COMMITTED", "ABORTED_CURRENT"}


class OwnerLedgerError(NativeEngineError):
    """The durable owner index is malformed or could not be committed."""

    code = "OWNER_LEDGER_ERROR"


def _record_id(identity: CacheTaskIdentity) -> str:
    owner = identity.to_owner()
    # Incarnation 1 predates the explicit field.  Keep its record id stable so
    # native/sidecar records can be upgraded in place; later incarnations are
    # distinct five-field identities and therefore receive distinct hashes.
    if identity.cache_incarnation == 1:
        owner.pop("cache_incarnation")
    encoded = json.dumps(
        owner,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _empty_state() -> dict[str, Any]:
    return {
        "schema": OWNER_LEDGER_SCHEMA,
        "sequence": 0,
        "owners": {},
    }


class OwnerLedger:
    """Process-safe owner ledger backed by native RocksDB or a legacy sidecar.

    ``path=None`` is reserved for unit-test doubles whose fake stores have no
    database path.  A production :class:`NativeDocumentStore` is authoritative;
    ``path`` then names only the legacy sidecar migration source.
    """

    def __init__(
        self,
        path: str | Path | None,
        *,
        native_store: "NativeDocumentStore | None" = None,
        profiler: StructuredProfiler | None = None,
    ) -> None:
        self.path = None if path is None else Path(path).resolve(strict=False)
        self._native_store = native_store
        self.profiler = profiler or StructuredProfiler()
        self._native_outbox: list[dict[str, Any]] = []
        self._migration: dict[str, Any] = {"status": "NOT_APPLICABLE"}
        self.index_qualification: dict[str, Any] = {"available": False, "reason": "LEGACY_API"}
        self._lock_path = (
            None
            if self.path is None or native_store is not None
            else self.path.with_name(f"{self.path.name}.lock")
        )
        self._thread_lock = threading.RLock()
        self._state = _empty_state()
        with self._thread_lock:
            if self._native_store is not None:
                self._state = self._read_native()
                self._migration = self._migrate_legacy_sidecar()
                self._state = self._read_native()
                self._qualify_owner_index()
            elif self.path is not None:
                with self._file_lock():
                    self._state = self._read_disk()

    @property
    def durable(self) -> bool:
        return self._native_store is not None or self.path is not None

    @property
    def authority(self) -> str:
        if self._native_store is not None:
            return NATIVE_OWNER_LEDGER_AUTHORITY
        return OWNER_LEDGER_AUTHORITY if self.durable else "VOLATILE_TEST_DOUBLE"

    def boundary(self) -> dict[str, Any]:
        return {
            "authority": self.authority,
            "durable": self.durable,
            "database_id": (
                self._native_database_id()
                if self._native_store is not None
                else None
            ),
            "path": (
                str(self._native_store.database_path)
                if self._native_store is not None
                else None if self.path is None else str(self.path)
            ),
            "column_family": (
                "revkv_owner_ledger_v2" if self._native_store is not None else None
            ),
            "rocksdb_metadata_api_available": self._native_store is not None,
            "coverage": (
                "ALL_OWNERS_COMMITTED_TO_NATIVE_DIRECTORY"
                if self._native_store is not None
                else OWNER_LEDGER_COVERAGE
            ),
            "pre_ledger_or_external_owners_enumerable": False,
            "cache_identity_schema": "ARTIFACT_PLUS_MONOTONIC_INCARNATION_V1",
            "legacy_cache_identity": "MISSING_FIELDS_INFERRED_AS_INCARNATION_1",
            "legacy_sidecar": copy.deepcopy(self._migration),
        }

    def _native_database_id(self) -> str:
        assert self._native_store is not None
        database_id = getattr(self._native_store, "database_id", None)
        if (
            not isinstance(database_id, str)
            or not database_id
            or "\x00" in database_id
        ):
            raise OwnerLedgerError("native owner ledger database identity is invalid")
        return database_id

    @staticmethod
    def _decode_native_record(value: Any, kind: str) -> tuple[str, dict[str, Any]]:
        if not isinstance(value, Mapping):
            raise OwnerLedgerError(f"native {kind} envelope is not an object")
        record_id = value.get("record_id")
        record_json = value.get("record_json")
        if not isinstance(record_id, str) or not record_id or not isinstance(
            record_json, str
        ):
            raise OwnerLedgerError(f"native {kind} envelope is malformed")
        try:
            record = json.loads(record_json)
        except json.JSONDecodeError as exc:
            raise OwnerLedgerError(
                f"native {kind} record is not valid JSON", record_id=record_id
            ) from exc
        if not isinstance(record, dict):
            raise OwnerLedgerError(
                f"native {kind} record is not an object", record_id=record_id
            )
        embedded_id = record.get("record_id") if kind == "owner" else record.get(
            "outbox_id"
        )
        if embedded_id != record_id:
            raise OwnerLedgerError(
                f"native {kind} record identity does not match its key",
                record_id=record_id,
            )
        return record_id, record

    @property
    def _can_point_read(self) -> bool:
        return getattr(self._native_store, "supports_ledger_get", False) is True

    def _qualify_owner_index(self) -> None:
        if getattr(self._native_store, "supports_owner_index", False) is not True:
            return
        start = time.perf_counter_ns()
        # Full owner validation has already happened on this explicit open path.
        # A concurrent authority writer requires revalidation, not a partial build.
        for attempt in range(3):
            try:
                result = self._native_store.qualify_owner_index(
                    expected_sequence=self._state["sequence"])
                self.index_qualification = dict(result,
                    wall_ms=(time.perf_counter_ns() - start) / 1e6, attempts=attempt + 1)
                return
            except NativeConflict:
                if attempt < 2:
                    self._state = self._read_native()
        self.index_qualification = dict(available=False, reason="QUALIFICATION_CONTENDED",
            wall_ms=(time.perf_counter_ns() - start) / 1e6, attempts=3)

    @staticmethod
    def artifact_scope(
        *, tenant_id: str, doc_id: str, representation: str,
        artifact_identity: str, epoch: int, generation: int, compute_signature: str,
    ) -> dict[str, Any]:
        fields = dict(tenant_id=tenant_id, doc_id=doc_id, representation=representation,
            artifact_identity=artifact_identity, epoch=epoch, generation=generation,
            compute_signature=compute_signature)
        for key, value in fields.items():
            if key in {"epoch", "generation"}:
                if type(value) is not int or not 1 <= value < 2**64:
                    raise TypeError(f"invalid artifact scope {key}")
            elif not isinstance(value, str) or not value or "\0" in value:
                raise TypeError(f"invalid artifact scope {key}")
        return fields

    @staticmethod
    def _scope_digest(scope: Mapping[str, Any]) -> str:
        encoded = bytearray()
        for name in ("tenant_id", "doc_id", "representation", "artifact_identity", "compute_signature"):
            value = scope[name].encode("utf-8")
            encoded.extend(struct.pack(">I", len(value)))
            encoded.extend(value)
        encoded.extend(struct.pack(">QQ", scope["epoch"], scope["generation"]))
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _matches_artifact(record: Mapping[str, Any], scope: Mapping[str, Any]) -> bool:
        owner = record["owner"]
        return all(record[name] == scope[name] for name in ("tenant_id", "doc_id", "representation")) and (
            owner["key"] == scope["artifact_identity"] and owner["epoch"] == scope["epoch"]
            and owner["generation"] == scope["generation"]
            and owner["compute_signature"] == scope["compute_signature"])

    def artifact_records(
        self, scopes: list[Mapping[str, Any]], *, latest_only: bool = False
    ) -> list[list[dict[str, Any]]]:
        """Exact artifact candidates / historical high water at one sequence.

        RELEASED is deliberately included. No current-candidate absence can
        erase a fenced physical incarnation. This is not a global audit.
        """
        scopes = [self.artifact_scope(**scope) for scope in scopes]
        if len(scopes) > 256:
            raise ValueError("at most 256 artifact scopes per consistent lookup")
        with self._thread_lock:
            if getattr(self._native_store, "supports_owner_index", False) is True:
                with self.profiler.span("owner_ledger.artifact_index_lookup", {"scopes": len(scopes)}):
                    result = self._native_store.lookup_owner_index(scopes, latest_only=latest_only)
                if result.get("available") is True:
                    sequence, groups = result.get("sequence"), result.get("groups")
                    if (result.get("schema") != "revkv.native.owner-index.v1"
                            or result.get("database_id") != self._native_database_id()
                            or type(sequence) is not int or sequence < 0
                            or not isinstance(groups, list) or len(groups) != len(scopes)):
                        raise OwnerLedgerError("invalid owner index snapshot")
                    output = []
                    for scope, group in zip(scopes, groups, strict=True):
                        if (not isinstance(group, dict) or group.get("scope") != self._scope_digest(scope)
                                or not isinstance(group.get("records"), list)):
                            raise OwnerLedgerError("owner index scope mismatch")
                        rows = {}
                        for envelope in group["records"]:
                            key, record = self._decode_native_record(envelope, "owner")
                            if key in rows:
                                raise OwnerLedgerError("duplicate indexed owner")
                            rows[key] = record
                        self._validate_native_owners(sequence, rows)
                        if any(not self._matches_artifact(row, scope) for row in rows.values()):
                            raise OwnerLedgerError("indexed owner is outside requested scope")
                        high = max((row["owner"].get("cache_incarnation", 1) for row in rows.values()), default=0)
                        if type(group.get("high_water")) is not int or group["high_water"] != high or (latest_only and len(rows) > 1):
                            raise OwnerLedgerError("indexed incarnation high water mismatch")
                        output.append(list(rows.values()))
                    return output
                if result.get("available") is not False:
                    raise OwnerLedgerError("missing owner index qualification state")
            # Pinned old binaries / absent or invalidated indexes keep the full
            # authority path, including every validation failure and tombstone.
            self._refresh_locked()
            output = []
            for scope in scopes:
                rows = [row for row in self._state["owners"].values() if self._matches_artifact(row, scope)]
                if latest_only and rows:
                    rows = [max(rows, key=lambda row: (row["owner"].get("cache_incarnation", 1), row["owner"]["key"]))]
                output.append(copy.deepcopy(rows))
            return output

    def _read_native(self, *, audit_publications: bool = False) -> dict[str, Any]:
        assert self._native_store is not None
        with self.profiler.span("owner_ledger.snapshot_load"):
            snapshot = (
                self._native_store.ledger_snapshot(audit_publications=True)
                if audit_publications and self._can_point_read
                else self._native_store.ledger_snapshot()
            )
        # Counts describe this read, not a cached or estimated directory size.
        # Validation remains mandatory and inside the existing mutation lock.
        with self.profiler.span("owner_ledger.snapshot_decode_validate", {
            "owner_count": len(snapshot["owners"]) if isinstance(snapshot.get("owners"), list) else None,
            "outbox_count": len(snapshot["outbox"]) if isinstance(snapshot.get("outbox"), list) else None,
        }):
            return self._decode_native_snapshot(snapshot)

    def _read_native_keys(
        self, kind: str, keys: list[str]
    ) -> tuple[int, dict[str, dict[str, Any]]]:
        assert self._native_store is not None
        with self.profiler.span("owner_ledger.point_read", {"keys": len(keys)}):
            snapshot = self._native_store.ledger_get_many(kind=kind, record_ids=keys)
        rows = snapshot.get("records")
        sequence = snapshot.get("sequence")
        if (
            snapshot.get("schema") != "revkv.native.ledger-get.v1"
            or snapshot.get("database_id") != self._native_database_id()
            or snapshot.get("kind") != kind
            or type(sequence) is not int
            or sequence < 0
            or not isinstance(rows, list)
            or len(rows) != len(keys)
        ):
            raise OwnerLedgerError("native owner ledger point snapshot is malformed")
        records = {}
        for expected, envelope in zip(keys, rows, strict=True):
            if envelope is None:
                continue
            key, record = self._decode_native_record(envelope, kind)
            if key != expected:
                raise OwnerLedgerError("native owner ledger returned a different key")
            records[key] = record
        if kind == "owner":
            self._validate_native_owners(sequence, records)
        return sequence, records

    def _decode_native_snapshot(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        if (
            snapshot.get("schema") != NATIVE_OWNER_LEDGER_SCHEMA
            or snapshot.get("authority") != NATIVE_OWNER_LEDGER_AUTHORITY
            or snapshot.get("column_family") != "revkv_owner_ledger_v2"
        ):
            raise OwnerLedgerError("native owner ledger identity is invalid")
        sequence = snapshot.get("sequence")
        owners_raw = snapshot.get("owners")
        outbox_raw = snapshot.get("outbox")
        if (
            isinstance(sequence, bool)
            or not isinstance(sequence, int)
            or sequence < 0
            or not isinstance(owners_raw, list)
            or not isinstance(outbox_raw, list)
        ):
            raise OwnerLedgerError("native owner ledger snapshot is malformed")
        owners: dict[str, dict[str, Any]] = {}
        for envelope in owners_raw:
            record_id, record = self._decode_native_record(envelope, "owner")
            if record_id in owners:
                raise OwnerLedgerError(
                    "native owner ledger contains a duplicate record",
                    record_id=record_id,
                )
            owners[record_id] = record
        outbox: list[dict[str, Any]] = []
        for envelope in outbox_raw:
            _, record = self._decode_native_record(envelope, "outbox")
            outbox.append(record)
        state = self._validate_native_owners(sequence, owners)
        self._native_outbox = outbox
        return state

    def _validate_native_owners(
        self, sequence: int, owners: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        state = self._validate(
            {"schema": OWNER_LEDGER_SCHEMA, "sequence": sequence, "owners": owners}
        )
        database_id = self._native_database_id()
        for record_id, record in state["owners"].items():
            record_database_id = record.get("database_id")
            if (
                record_database_id is not None
                and record_database_id != database_id
            ):
                raise OwnerLedgerError(
                    "native owner record belongs to a different database",
                    record_id=record_id,
                    record_database_id=record_database_id,
                    database_id=database_id,
                )
        return state

    def _completed_migration_marker(self) -> dict[str, Any] | None:
        """Return a validated native completion marker for this sidecar.

        Once this marker exists, RocksDB is the authority.  In particular, the
        legacy source must not be opened again merely to prove that the already
        committed migration happened; it may have since been removed or
        damaged without affecting native recovery.
        """

        if self.path is None:
            return None
        migration_records = [
            record
            for record in self._native_outbox
            if record.get("schema") == SIDECAR_MIGRATION_SCHEMA
        ]
        if not migration_records:
            return None
        if len(migration_records) != 1:
            raise OwnerLedgerError(
                "native owner ledger has multiple sidecar migration markers",
                source_path=str(self.path),
            )
        marker = migration_records[0]
        marker_source_path = marker.get("source_path")
        source_sha256 = marker.get("source_sha256")
        imported_owner_count = marker.get("imported_owner_count")
        completed_ns = marker.get("completed_ns")
        source_path = (
            Path(marker_source_path)
            if isinstance(marker_source_path, str)
            and marker_source_path
            and "\x00" not in marker_source_path
            else None
        )
        expected_backup = (
            source_path.with_name(f"{source_path.name}.pre-native-v2.bak")
            if source_path is not None and source_path.is_absolute()
            else None
        )
        if (
            marker.get("state") != "COMPLETED"
            or marker.get("database_id") != self._native_database_id()
            or source_path is None
            or not source_path.is_absolute()
            or not isinstance(source_sha256, str)
            or len(source_sha256) != 64
            or any(character not in "0123456789abcdef" for character in source_sha256)
            or marker.get("outbox_id") != f"sidecar-migration-{source_sha256}"
            or expected_backup is None
            or marker.get("backup_path") != str(expected_backup)
            or isinstance(imported_owner_count, bool)
            or not isinstance(imported_owner_count, int)
            or imported_owner_count < 0
            or isinstance(completed_ns, bool)
            or not isinstance(completed_ns, int)
            or completed_ns < 1
        ):
            raise OwnerLedgerError(
                "native sidecar migration marker is inconsistent",
                source_path=str(self.path),
            )
        return copy.deepcopy(marker)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _fsync_file(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _completed_migration_status(
        self, marker: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {
            "status": "COMPLETED_NATIVE_AUTHORITY",
            "database_id": marker["database_id"],
            "source_path": marker["source_path"],
            "source_sha256": marker["source_sha256"],
            "backup_path": marker["backup_path"],
            "imported_owner_count": marker["imported_owner_count"],
            "read_only": True,
            "source_revalidation": "SKIPPED_AFTER_NATIVE_COMPLETION",
        }

    def _read_legacy_sidecar(self) -> tuple[dict[str, Any], bytes]:
        assert self.path is not None
        try:
            raw = self.path.read_bytes()
            if len(raw) > OWNER_LEDGER_MAX_BYTES:
                raise OwnerLedgerError(
                    "owner ledger exceeds the safety limit",
                    path=str(self.path),
                    size=len(raw),
                )
            parsed = json.loads(raw.decode("utf-8"))
        except OwnerLedgerError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise OwnerLedgerError(
                "cannot read legacy owner ledger for migration",
                path=str(self.path),
                cause=type(exc).__name__,
            ) from exc
        return self._validate(parsed), raw

    @contextmanager
    def _legacy_migration_lock(self) -> Iterator[None]:
        assert self.path is not None
        lock_path = self.path.with_name(f"{self.path.name}.lock")
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as exc:
            raise OwnerLedgerError(
                "cannot open legacy owner-ledger migration lock",
                path=str(lock_path),
                cause=type(exc).__name__,
            ) from exc
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            with suppress(OSError):
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _migrate_legacy_sidecar(self) -> dict[str, Any]:
        assert self._native_store is not None
        completed = self._completed_migration_marker()
        if completed is not None:
            return self._completed_migration_status(completed)
        if self.path is None:
            return {"status": "NOT_PRESENT", "read_only": True}
        with self._legacy_migration_lock():
            # Another process may have completed while this process waited for
            # the legacy writer lock.  Refresh before touching the source.
            self._state = self._read_native()
            completed = self._completed_migration_marker()
            if completed is not None:
                return self._completed_migration_status(completed)
            return self._migrate_unmarked_legacy_sidecar()

    def _migrate_unmarked_legacy_sidecar(self) -> dict[str, Any]:
        assert self._native_store is not None
        assert self.path is not None
        backup = self.path.with_name(f"{self.path.name}.pre-native-v2.bak")
        if not self.path.exists():
            if backup.exists():
                raise OwnerLedgerError(
                    "legacy owner ledger disappeared before migration completed",
                    path=str(self.path),
                    backup_path=str(backup),
                )
            return {"status": "NOT_PRESENT", "read_only": True}
        legacy, raw = self._read_legacy_sidecar()
        source_sha256 = hashlib.sha256(raw).hexdigest()
        if backup.exists():
            try:
                backup_raw = backup.read_bytes()
            except OSError as exc:
                raise OwnerLedgerError(
                    "cannot verify legacy owner-ledger backup",
                    path=str(backup),
                ) from exc
            if backup_raw != raw:
                raise OwnerLedgerError(
                    "legacy owner-ledger backup does not match the migration source",
                    path=str(backup),
                )
        else:
            try:
                descriptor = os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o440)
                try:
                    remaining = memoryview(raw)
                    while remaining:
                        written = os.write(descriptor, remaining)
                        if written < 1:
                            raise OSError("short write while creating migration backup")
                        remaining = remaining[written:]
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                self._fsync_directory(backup.parent)
            except OSError as exc:
                raise OwnerLedgerError(
                    "cannot create legacy owner-ledger migration backup",
                    path=str(backup),
                    cause=type(exc).__name__,
                ) from exc

        native = self._read_native()
        database_id = self._native_database_id()
        imported = 0
        for record_id in sorted(legacy["owners"]):
            # The v1 sidecar was adjacent to one RocksDB directory, but its
            # external DaseR owner key did not include that database's stable
            # identity.  Bind the *ledger source* to the native database while
            # retaining an explicit UNSCOPED marker: this record can be
            # reconciled and audited, but must not be treated as proof that an
            # identically named external owner is safe to retire.  The
            # transformation is deterministic so an interrupted import can
            # compare and resume the exact same native record.
            record = copy.deepcopy(legacy["owners"][record_id])
            source_database_id = record.get("database_id")
            if source_database_id not in {None, database_id}:
                raise OwnerLedgerError(
                    "legacy owner is bound to a different database",
                    record_id=record_id,
                    owner_database_id=source_database_id,
                    database_id=database_id,
                )
            source_namespace_scope = record.get("namespace_scope")
            if source_namespace_scope is None:
                source_namespace_scope = (
                    OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID
                )
            elif source_namespace_scope not in _OWNER_NAMESPACE_SCOPES:
                raise OwnerLedgerError(
                    "legacy owner has an invalid namespace scope",
                    record_id=record_id,
                    namespace_scope=source_namespace_scope,
                )
            if (
                source_namespace_scope == OWNER_NAMESPACE_DATABASE_SCOPED
                and source_database_id is None
            ):
                raise OwnerLedgerError(
                    "database-scoped legacy owner is missing its database identity",
                    record_id=record_id,
                )
            record["database_id"] = database_id
            record["namespace_scope"] = source_namespace_scope
            for _ in range(8):
                existing = native["owners"].get(record_id)
                if existing is not None:
                    if existing != record:
                        raise OwnerLedgerError(
                            "legacy owner conflicts with native directory",
                            record_id=record_id,
                        )
                    break
                expected_sequence = int(native["sequence"])
                try:
                    applied = self._native_store.ledger_apply(
                        kind="owner",
                        record_id=record_id,
                        record=record,
                        expected_sequence=expected_sequence,
                    )
                except NativeConflict:
                    native = self._read_native()
                    continue
                applied_sequence = applied.get("sequence")
                if (
                    isinstance(applied_sequence, bool)
                    or not isinstance(applied_sequence, int)
                    or applied_sequence != expected_sequence + 1
                ):
                    raise OwnerLedgerError(
                        "native owner ledger advanced unexpectedly during migration",
                        record_id=record_id,
                    )
                native["sequence"] = applied_sequence
                native["owners"][record_id] = copy.deepcopy(record)
                imported += 1
                break
            else:
                raise OwnerLedgerError(
                    "native owner migration remained contended",
                    record_id=record_id,
                    retries=8,
                )

        # COMPLETE must imply that the exact validated source was backed up and
        # made read-only.  Publish the native marker only after those filesystem
        # durability steps, so a crash cannot leave a lying completion record.
        try:
            if self.path.read_bytes() != raw:
                raise OwnerLedgerError(
                    "legacy owner ledger changed during migration",
                    path=str(self.path),
                )
            os.chmod(self.path, 0o440)
            os.chmod(backup, 0o440)
            self._fsync_file(self.path)
            self._fsync_file(backup)
            self._fsync_directory(self.path.parent)
        except OwnerLedgerError:
            raise
        except OSError as exc:
            raise OwnerLedgerError(
                "cannot make legacy owner ledger read-only",
                path=str(self.path),
                cause=type(exc).__name__,
            ) from exc

        migration_id = f"sidecar-migration-{source_sha256}"
        marker = {
            "backup_path": str(backup),
            "completed_ns": time.time_ns(),
            "database_id": self._native_database_id(),
            "imported_owner_count": len(legacy["owners"]),
            "imported_this_attempt": imported,
            "outbox_id": migration_id,
            "schema": SIDECAR_MIGRATION_SCHEMA,
            "source_path": str(self.path),
            "source_sha256": source_sha256,
            "state": "COMPLETED",
        }
        for _ in range(8):
            native = self._read_native()
            existing_marker = self._completed_migration_marker()
            if existing_marker is not None:
                if existing_marker.get("source_sha256") != source_sha256:
                    raise OwnerLedgerError(
                        "native sidecar migration marker has a different source"
                    )
                return self._completed_migration_status(existing_marker)
            expected_sequence = int(native["sequence"])
            try:
                applied = self._native_store.ledger_apply(
                    kind="outbox",
                    record_id=migration_id,
                    record=marker,
                    expected_sequence=expected_sequence,
                )
            except NativeConflict:
                continue
            applied_sequence = applied.get("sequence")
            if (
                isinstance(applied_sequence, bool)
                or not isinstance(applied_sequence, int)
                or applied_sequence != expected_sequence + 1
            ):
                raise OwnerLedgerError(
                    "native owner ledger advanced unexpectedly while marking migration"
                )
            break
        else:
            raise OwnerLedgerError(
                "native sidecar migration marker remained contended", retries=8
            )
        return {
            "status": "MIGRATED" if imported else "VERIFIED_IDEMPOTENT",
            "database_id": self._native_database_id(),
            "source_path": str(self.path),
            "source_sha256": source_sha256,
            "backup_path": str(backup),
            "imported_owner_count": len(legacy["owners"]),
            "imported_this_attempt": imported,
            "read_only": True,
            "source_revalidation": "EXACT_BYTES_VERIFIED",
        }

    @contextmanager
    def _file_lock(self) -> Iterator[None]:
        if self._lock_path is None:
            yield
            return
        try:
            descriptor = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as exc:
            raise OwnerLedgerError(
                "cannot open owner-ledger lock",
                path=str(self._lock_path),
                cause=type(exc).__name__,
            ) from exc
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            with suppress(OSError):
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _validate(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict) or value.get("schema") != OWNER_LEDGER_SCHEMA:
            raise OwnerLedgerError(
                "owner ledger has an unsupported schema",
                path=None if self.path is None else str(self.path),
            )
        sequence = value.get("sequence")
        owners = value.get("owners")
        if (
            isinstance(sequence, bool)
            or not isinstance(sequence, int)
            or sequence < 0
            or not isinstance(owners, dict)
        ):
            raise OwnerLedgerError(
                "owner ledger has an invalid root",
                path=None if self.path is None else str(self.path),
            )
        for key, record in owners.items():
            if not isinstance(key, str) or not isinstance(record, dict):
                raise OwnerLedgerError("owner ledger contains an invalid record")
            owner = record.get("owner")
            if not isinstance(owner, dict):
                raise OwnerLedgerError("owner ledger contains an invalid identity")
            owner_key = owner.get("key")
            epoch = owner.get("epoch")
            generation = owner.get("generation")
            signature = owner.get("compute_signature")
            owner_cache_incarnation = owner.get("cache_incarnation", 1)
            if (
                not isinstance(owner_key, str)
                or not owner_key
                or "\x00" in owner_key
                or isinstance(epoch, bool)
                or not isinstance(epoch, int)
                or epoch < 1
                or isinstance(generation, bool)
                or not isinstance(generation, int)
                or generation < 1
                or not isinstance(signature, str)
                or not signature
                or "\x00" in signature
                or isinstance(owner_cache_incarnation, bool)
                or not isinstance(owner_cache_incarnation, int)
                or owner_cache_incarnation < 1
            ):
                raise OwnerLedgerError("owner ledger contains an invalid identity")
            identity = CacheTaskIdentity(
                owner_key,
                epoch,
                generation,
                signature,
                owner_cache_incarnation,
            )
            if _record_id(identity) != key or record.get("record_id") != key:
                raise OwnerLedgerError("owner ledger record identity hash does not match")
            cache_incarnation = record.get("cache_incarnation")
            artifact_identity = record.get("cache_artifact_identity")
            if cache_incarnation is not None and (
                isinstance(cache_incarnation, bool)
                or not isinstance(cache_incarnation, int)
                or cache_incarnation < 1
                or cache_incarnation != identity.cache_incarnation
            ):
                raise OwnerLedgerError(
                    "owner ledger contains an invalid cache incarnation"
                )
            if artifact_identity is not None and (
                not isinstance(artifact_identity, str)
                or not artifact_identity
                or "\x00" in artifact_identity
                or artifact_identity != identity.artifact_identity
            ):
                raise OwnerLedgerError(
                    "owner ledger contains an invalid cache artifact identity"
                )
            tenant_id = record.get("tenant_id")
            doc_id = record.get("doc_id")
            database_id = record.get("database_id")
            namespace_scope = record.get("namespace_scope")
            revision = record.get("revision")
            digest = record.get("content_sha256")
            if (
                not isinstance(tenant_id, str)
                or not tenant_id
                or "\x00" in tenant_id
                or not isinstance(doc_id, str)
                or not doc_id
                or "\x00" in doc_id
                or (
                    database_id is not None
                    and (
                        not isinstance(database_id, str)
                        or not database_id
                        or "\x00" in database_id
                    )
                )
                or (
                    namespace_scope is not None
                    and (
                        not isinstance(namespace_scope, str)
                        or namespace_scope not in _OWNER_NAMESPACE_SCOPES
                    )
                )
                or (
                    namespace_scope == OWNER_NAMESPACE_DATABASE_SCOPED
                    and database_id is None
                )
                or isinstance(revision, bool)
                or not isinstance(revision, int)
                or revision < 1
                or not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
                or not isinstance(record.get("retirement_requested"), bool)
                or record.get("retirement_intent_state") not in _INTENT_STATES
            ):
                raise OwnerLedgerError("owner ledger contains invalid document metadata")
            source_identity = record.get("retirement_source_identity")
            if source_identity is not None:
                if not isinstance(source_identity, dict):
                    raise OwnerLedgerError("owner ledger contains an invalid source identity")
                source_epoch = source_identity.get("document_epoch")
                source_generation = source_identity.get("generation")
                source_revision = source_identity.get("revision")
                source_digest = source_identity.get("sha256")
                if (
                    any(
                        isinstance(field, bool)
                        or not isinstance(field, int)
                        or field < 1
                        for field in (
                            source_epoch,
                            source_generation,
                            source_revision,
                        )
                    )
                    or not isinstance(source_digest, str)
                    or len(source_digest) != 64
                    or any(
                        character not in "0123456789abcdef"
                        for character in source_digest
                    )
                ):
                    raise OwnerLedgerError(
                        "owner ledger contains an invalid source identity"
                    )
            if record.get("representation") not in {
                "DELTA",
                "LATEST_BLOCKS",
                "FOLDED",
                "STABLE_BASE_FOLDED",
                "FULL",
            }:
                raise OwnerLedgerError("owner ledger contains an invalid representation")
            if record.get("lifecycle_state") not in _REMOTE_STATES | {
                "DISCOVERED",
                "MISSING",
                "UNAVAILABLE",
            }:
                raise OwnerLedgerError("owner ledger contains an invalid lifecycle state")
        return value

    def _read_disk(self) -> dict[str, Any]:
        if self._native_store is not None:
            return self._read_native()
        assert self.path is not None
        try:
            if not self.path.exists():
                return _empty_state()
            size = self.path.stat().st_size
            if size > OWNER_LEDGER_MAX_BYTES:
                raise OwnerLedgerError(
                    "owner ledger exceeds the safety limit", path=str(self.path), size=size
                )
            raw = self.path.read_bytes()
            value = json.loads(raw.decode("utf-8"))
        except OwnerLedgerError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise OwnerLedgerError(
                "cannot read owner ledger",
                path=str(self.path),
                cause=type(exc).__name__,
            ) from exc
        return self._validate(value)

    def _write_disk(self, value: Mapping[str, Any]) -> None:
        if self._native_store is not None:
            with self.profiler.span("owner_ledger.write_copy_validate"):
                # This is a private, lock-protected transaction value. Validation
                # and ledger_apply do not mutate it; a second directory-wide
                # deep copy adds no isolation beyond _mutate_locked's copy.
                desired = self._validate(dict(value))
            expected_sequence = int(desired["sequence"]) - 1
            if expected_sequence < 0 or expected_sequence != int(self._state["sequence"]):
                raise OwnerLedgerError("native owner ledger sequence is inconsistent")
            with self.profiler.span("owner_ledger.changed_record_scan"):
                changed = [
                    record_id
                    for record_id, record in desired["owners"].items()
                    if self._state["owners"].get(record_id) != record
                ]
                removed = set(self._state["owners"]) - set(desired["owners"])
            if removed or len(changed) != 1:
                raise OwnerLedgerError(
                    "native owner mutation must update exactly one record",
                    changed=len(changed),
                    removed=len(removed),
                )
            record_id = changed[0]
            with self.profiler.span("owner_ledger.durable_apply"):
                applied = self._native_store.ledger_apply(
                    kind="owner",
                    record_id=record_id,
                    record=desired["owners"][record_id],
                    expected_sequence=expected_sequence,
                )
            if int(applied.get("sequence", -1)) != int(desired["sequence"]):
                raise OwnerLedgerError("native owner ledger advanced unexpectedly")
            return
        assert self.path is not None
        payload = (
            json.dumps(
                dict(value),
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
        if len(payload) > OWNER_LEDGER_MAX_BYTES:
            raise OwnerLedgerError(
                "owner ledger exceeds the safety limit",
                path=str(self.path),
                size=len(payload),
            )
        temporary: str | None = None
        try:
            self.path.parent.mkdir(parents=False, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                delete=False,
            ) as stream:
                temporary = stream.name
                os.chmod(temporary, 0o600)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            temporary = None
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError as exc:
            if temporary is not None:
                with suppress(OSError):
                    os.unlink(temporary)
            raise OwnerLedgerError(
                "cannot commit owner ledger",
                path=str(self.path),
                cause=type(exc).__name__,
            ) from exc

    def _mutate(
        self,
        operation: Callable[[dict[str, Any]], Any],
        *,
        operation_name: str,
        record_key: str | None = None,
    ) -> Any:
        lock_acquired_wall_ns = 0
        lock_acquired_thread_cpu_ns = 0
        with self.profiler.span(
            "owner_ledger.thread_lock_wait", {"operation": operation_name}
        ):
            self._thread_lock.acquire()
            lock_acquired_wall_ns = time.perf_counter_ns()
            lock_acquired_thread_cpu_ns = time.thread_time_ns()
        try:
            after_lock_span_wall_ns = time.perf_counter_ns()
            after_lock_span_thread_cpu_ns = time.thread_time_ns()
            if self.profiler.enabled:
                with self.profiler.span(
                    "owner_ledger.post_acquire_handoff",
                    {
                        "operation": operation_name,
                        "lock_acquire_to_handoff_wall_ms": (
                            after_lock_span_wall_ns - lock_acquired_wall_ns
                        )
                        / 1_000_000,
                        "lock_acquire_to_handoff_thread_cpu_ms": (
                            after_lock_span_thread_cpu_ns
                            - lock_acquired_thread_cpu_ns
                        )
                        / 1_000_000,
                    },
                ):
                    pass
            mutate_entry_wall_ns = time.perf_counter_ns()
            mutate_entry_thread_cpu_ns = time.thread_time_ns()
            with self.profiler.span(
                "owner_ledger.mutate",
                {
                    "operation": operation_name,
                    "authority": self.authority,
                    "lock_acquire_to_mutate_entry_wall_ms": (
                        mutate_entry_wall_ns - lock_acquired_wall_ns
                    )
                    / 1_000_000,
                    "lock_acquire_to_mutate_entry_thread_cpu_ms": (
                        mutate_entry_thread_cpu_ns
                        - lock_acquired_thread_cpu_ns
                    )
                    / 1_000_000,
                },
            ):
                return self._mutate_locked(operation, operation_name=operation_name, record_key=record_key)
        finally:
            self._thread_lock.release()

    def _mutate_locked(
        self,
        operation: Callable[[dict[str, Any]], Any],
        *,
        operation_name: str,
        record_key: str | None = None,
    ) -> Any:
        if self._can_point_read and record_key is not None:
            return self._mutate_exact_owner(operation, record_key)
        if self._native_store is not None:
            last_conflict: NativeConflict | None = None
            for _ in range(8):
                with self.profiler.span(
                    "owner_ledger.native_read", {"operation": operation_name}
                ):
                    self._state = self._read_native()
                with self.profiler.span("owner_ledger.mutation_copy"):
                    before = self._state
                    if record_key is None:
                        state = copy.deepcopy(before)
                    else:
                        # These seven audited operations access exactly one
                        # record. Expose ONLY its detached copy, not aliases to
                        # unrelated records. Recombine after the scoped operation
                        # and validate the entire directory as before.
                        current = before["owners"].get(record_key)
                        state = {**before, "owners": (
                            {} if current is None else {record_key: copy.deepcopy(current)}
                        )}
                with self.profiler.span(
                    "owner_ledger.operation", {"operation": operation_name}
                ):
                    result = operation(state)
                if record_key is not None:
                    if (set(state) != set(before)
                            or any(state[k] != before[k] for k in before if k != "owners")
                            or not isinstance(state["owners"], dict)
                            or set(state["owners"]) - {record_key}
                            or record_key in before["owners"] and record_key not in state["owners"]):
                        raise OwnerLedgerError("scoped owner mutation escaped its record")
                    state = {**state, "owners": {**before["owners"], **state["owners"]}}
                with self.profiler.span("owner_ledger.noop_compare"):
                    unchanged = state == before
                if unchanged:
                    with self.profiler.span(
                        "owner_ledger.noop", {"operation": operation_name}
                    ):
                        with self.profiler.span(
                            "owner_ledger.result_copy",
                            {"operation": operation_name, "path": "noop"},
                        ):
                            return copy.deepcopy(result)
                state["sequence"] = int(state["sequence"]) + 1
                with self.profiler.span("owner_ledger.mutation_validate"):
                    self._validate(state)
                try:
                    with self.profiler.span(
                        "owner_ledger.native_write",
                        {"operation": operation_name},
                    ):
                        self._write_disk(state)
                except NativeConflict as exc:
                    last_conflict = exc
                    continue
                self._state = state
                with self.profiler.span(
                    "owner_ledger.result_copy",
                    {"operation": operation_name, "path": "write"},
                ):
                    return copy.deepcopy(result)
            raise OwnerLedgerError(
                "native owner ledger remained contended",
                retries=8,
            ) from last_conflict
        if self.path is None:
            state = copy.deepcopy(self._state)
            before = copy.deepcopy(state)
            result = operation(state)
            if state == before:
                return copy.deepcopy(result)
            state["sequence"] = int(state["sequence"]) + 1
            self._state = self._validate(state)
            return copy.deepcopy(result)
        with self._file_lock():
            state = self._read_disk()
            before = copy.deepcopy(state)
            result = operation(state)
            if state == before:
                self._state = state
                return copy.deepcopy(result)
            state["sequence"] = int(state["sequence"]) + 1
            self._validate(state)
            self._write_disk(state)
            self._state = state
            return copy.deepcopy(result)

    def _mutate_exact_owner(
        self, operation: Callable[[dict[str, Any]], Any], key: str
    ) -> Any:
        assert self._native_store is not None
        last_conflict: NativeConflict | None = None
        for _ in range(8):
            sequence, rows = self._read_native_keys("owner", [key])
            state = {
                "schema": OWNER_LEDGER_SCHEMA,
                "sequence": sequence,
                "owners": copy.deepcopy(rows),
            }
            result = operation(state)
            new_rows = state.get("owners")
            if (
                set(state) != {"schema", "sequence", "owners"}
                or state["schema"] != OWNER_LEDGER_SCHEMA
                or type(state["sequence"]) is not int
                or state["sequence"] != sequence
                or not isinstance(new_rows, dict)
                or set(new_rows) - {key}
                or key in rows and key not in new_rows
            ):
                raise OwnerLedgerError("scoped owner mutation escaped its record")
            if new_rows == rows:
                return copy.deepcopy(result)
            self._validate_native_owners(sequence + 1, new_rows)
            try:
                with self.profiler.span("owner_ledger.durable_apply"):
                    applied = self._native_store.ledger_apply(
                        kind="owner", record_id=key, record=new_rows[key],
                        expected_sequence=sequence,
                    )
            except NativeConflict as exc:
                last_conflict = exc
                continue
            if applied.get("sequence") != sequence + 1:
                raise OwnerLedgerError("native owner ledger advanced unexpectedly")
            return copy.deepcopy(result)
        raise OwnerLedgerError(
            "native owner ledger remained contended", retries=8
        ) from last_conflict

    def snapshot(self, *, audit_publications: bool = False) -> dict[str, Any]:
        """Audit all Owner rows (and optionally scan all document publications)."""
        with self._thread_lock:
            if self._native_store is not None:
                self._state = self._read_native(audit_publications=audit_publications)
            elif self.path is not None:
                with self._file_lock():
                    self._state = self._read_disk()
            return {
                "schema": OWNER_LEDGER_SCHEMA,
                "sequence": int(self._state["sequence"]),
                "boundary": self.boundary(),
                "owners": copy.deepcopy(list(self._state["owners"].values())),
                "outbox": copy.deepcopy(self._native_outbox),
            }

    def records(
        self,
        *,
        tenant_id: str | None = None,
        doc_id: str | None = None,
        generation: int | None = None,
    ) -> list[dict[str, Any]]:
        with self._thread_lock:
            self._refresh_locked()
            # Filter before copying. No outbox or unrelated document payload is
            # exported. The authoritative read and all validation remain intact.
            return copy.deepcopy([
                value for value in self._state["owners"].values()
                if (tenant_id is None or value["tenant_id"] == tenant_id)
                and (doc_id is None or value["doc_id"] == doc_id)
                and (generation is None or int(value["owner"]["generation"]) == generation)
            ])

    def record(self, identity: CacheTaskIdentity) -> dict[str, Any] | None:
        """Fresh validated target, not a global integrity audit or status cache."""
        key = _record_id(identity)
        return self.records_by_id([key]).get(key)

    def records_by_id(self, keys: list[str]) -> dict[str, dict[str, Any]]:
        """Read exact associations at one sequence, including absent keys."""
        if not keys:
            return {}
        with self._thread_lock:
            if self._can_point_read and len(keys) <= 256:
                return self._read_native_keys("owner", keys)[1]
            self._refresh_locked()
            rows = self._state["owners"]
            return {key: copy.deepcopy(rows[key]) for key in keys if key in rows}

    def records_for(self, identities: list[CacheTaskIdentity]) -> dict[CacheTaskIdentity, dict[str, Any]]:
        """Read prepared exact identities under a single authoritative sequence."""
        keys = {identity: _record_id(identity) for identity in identities}
        records = self.records_by_id(list(dict.fromkeys(keys.values())))
        return {identity: records[key] for identity, key in keys.items() if key in records}

    def _refresh_locked(self) -> None:
        if self._native_store is not None:
            self._state = self._read_native()
        elif self.path is not None:
            with self._file_lock():
                self._state = self._read_disk()

    def measured_summary(self) -> dict[str, Any]:
        """Fresh validated directory counts, not a TTL or admission cache.

        Includes RELEASED tombstones. Reading this costs real snapshot/validation
        time and callers must charge it. No metadata is removed or archived.
        """
        with self._thread_lock:
            self._refresh_locked()
            counts: dict[str, int] = {}
            for row in self._state["owners"].values():
                name = row["lifecycle_state"]
                counts[name] = counts.get(name, 0) + 1
            return dict(schema="rockskv.owner-ledger.measured-summary.v1",
                sequence=self._state["sequence"], authority=self.authority,
                total_records=len(self._state["owners"]), lifecycle_counts=counts,
                released_records=counts.get("RELEASED", 0),
                nonterminal_records=sum(n for k,n in counts.items() if k != "RELEASED"),
                outbox_records=len(self._native_outbox),
                observation="FRESH_VALIDATED_SNAPSHOT", ledger_reset_by_rebase=False)

    def outbox_records(self) -> list[dict[str, Any]]:
        if self._native_store is None:
            return []
        with self._thread_lock:
            if self._can_point_read:
                snapshot = self._native_store.ledger_snapshot(outbox_only=True)
                self._decode_native_snapshot(snapshot)
                return copy.deepcopy(self._native_outbox)
            self._refresh_locked()
            return copy.deepcopy(self._native_outbox)

    def _related_index(self, kind: str, scope: Mapping[str, Any] | None = None):
        if getattr(self._native_store, "supports_related_owner_index", False) is not True:
            return None
        with self.profiler.span("owner_ledger.related_index_lookup", {"kind": kind}):
            result = self._native_store.lookup_related_owner_index(kind, scope)
        if result.get("available") is False:
            return None
        sequence, raw, released = result.get("sequence"), result.get("records"), result.get("released_count")
        if (result.get("available") is not True or result.get("schema") != "revkv.native.related-index.v1"
                or result.get("database_id") != self._native_database_id() or result.get("kind") != kind
                or type(sequence) is not int or sequence < 0 or type(released) is not int or released < 0
                or not isinstance(raw, list)):
            raise OwnerLedgerError("invalid related owner index snapshot")
        rows = {}
        for envelope in raw:
            key, row = self._decode_native_record(envelope, "owner" if kind == "generation" else "outbox")
            if key in rows:
                raise OwnerLedgerError("duplicate related index row")
            rows[key] = row
        if kind == "generation":
            self._validate_native_owners(sequence, rows)
        elif any(row.get("schema") == "revkv.native.owner-outbox.v2" and row.get("state") == "RELEASED"
                 for row in rows.values()):
            raise OwnerLedgerError("released outbox returned by pending index")
        return list(rows.values()), released

    def generation_records(self, *, tenant_id: str, doc_id: str, epoch: int, generation: int) -> list[dict[str, Any]]:
        validated = self.artifact_scope(tenant_id=tenant_id, doc_id=doc_id, epoch=epoch,
            generation=generation, representation="_", artifact_identity="_", compute_signature="_")
        scope = {key: validated[key] for key in ("tenant_id", "doc_id", "epoch", "generation")}
        with self._thread_lock:
            result = self._related_index("generation", scope)
            if result is None:
                return [row for row in self.records(tenant_id=tenant_id, doc_id=doc_id, generation=generation)
                        if row["owner"]["epoch"] == epoch]
            rows, _ = result
            if any(row["tenant_id"] != tenant_id or row["doc_id"] != doc_id
                   or row["owner"]["epoch"] != epoch or row["owner"]["generation"] != generation for row in rows):
                raise OwnerLedgerError("generation index identity mismatch")
            return rows

    def outbox_reconciliation_snapshot(self) -> tuple[list[dict[str, Any]], int, bool]:
        """Pending authority rows + count of known RELEASED rows, one snapshot.

        Full outbox_records/audit retain every row. Unknown schema/state stays
        in the pending set, so the original recovery cannot silently skip it.
        """
        with self._thread_lock:
            result = self._related_index("pending_outbox")
            if result is None:
                return self.outbox_records(), 0, False
            rows, released = result
            return rows, released, True

    def update_outbox(self, record: Mapping[str, Any]) -> dict[str, Any]:
        if self._native_store is None:
            raise OwnerLedgerError("native outbox is not available")
        if not isinstance(record, Mapping):
            raise TypeError("outbox record must be a mapping")
        value = copy.deepcopy(dict(record))
        record_id = value.get("outbox_id")
        if not isinstance(record_id, str) or not record_id or "\x00" in record_id:
            raise TypeError("outbox record requires a NUL-free outbox_id")
        last_conflict: NativeConflict | None = None
        candidate_ids = value.get("candidate_record_ids")
        with self._thread_lock:
            for _ in range(8):
                exact = self._can_point_read and (
                    not isinstance(candidate_ids, list) or len(candidate_ids) <= 256
                )
                if exact:
                    sequence, rows = self._read_native_keys("outbox", [record_id])
                    existing = rows.get(record_id)
                else:
                    native = self._read_native()
                    sequence = native["sequence"]
                    existing = next(
                        (item for item in self._native_outbox
                         if item.get("outbox_id") == record_id),
                        None,
                    )
                if existing is None:
                    raise OwnerLedgerError(
                        "native outbox record does not exist", outbox_id=record_id
                    )
                for field in ("schema", "tenant_id", "doc_id", "operation",
                              "request_id", "event", "source", "target"):
                    if field in existing and value.get(field) != existing.get(field):
                        raise OwnerLedgerError(
                            "native outbox immutable field changed",
                            outbox_id=record_id,
                            field=field,
                        )
                if existing.get("schema") == "revkv.native.owner-outbox.v2":
                    if not self.outbox_source_well_formed(existing):
                        raise OwnerLedgerError("native outbox source/target is malformed")
                    prior, desired = existing.get("state"), value.get("state")
                    if (
                        not isinstance(candidate_ids, list)
                        or any(not isinstance(key, str) or not key for key in candidate_ids)
                        or len(candidate_ids) != len(set(candidate_ids))
                        or (prior != "COMMITTED"
                            and candidate_ids != existing.get("candidate_record_ids"))
                    ):
                        raise OwnerLedgerError("invalid or changed outbox candidates")
                    if prior == desired or (prior == "RELEASED" and desired == "SOURCE_INVALID"):
                        return copy.deepcopy(existing)
                    if (prior, desired) not in {
                        ("COMMITTED", "SOURCE_INVALID"),
                        ("SOURCE_INVALID", "RELEASED"),
                    }:
                        raise OwnerLedgerError("invalid outbox state transition")
                    if candidate_ids:
                        if exact:
                            related_sequence, related = self._read_native_keys(
                                "owner", candidate_ids
                            )
                            if related_sequence != sequence:
                                continue
                        else:
                            related = native["owners"]
                        for key in candidate_ids:
                            row = related.get(key)
                            if (row is None or not self.matches_outbox_source(existing, row)
                                    or desired == "RELEASED" and not self.is_terminal(row)):
                                raise OwnerLedgerError(
                                    "outbox candidate no longer proves the requested transition",
                                    record_id=key, outbox_id=record_id,
                                )
                try:
                    applied = self._native_store.ledger_apply(
                        kind="outbox",
                        record_id=record_id,
                        record=value,
                        expected_sequence=sequence,
                    )
                except NativeConflict as exc:
                    last_conflict = exc
                    continue
                if applied.get("sequence") != sequence + 1:
                    raise OwnerLedgerError("native outbox sequence advanced unexpectedly")
                return copy.deepcopy(value)
        raise OwnerLedgerError(
            "native outbox remained contended", outbox_id=record_id, retries=8
        ) from last_conflict

    @staticmethod
    def outbox_source_well_formed(event: Mapping[str, Any]) -> bool:
        def identity(value: Any) -> bool:
            if not isinstance(value, Mapping):
                return False
            digest = value.get("sha256")
            return (
                all(type(value.get(key)) is int and value[key] > 0
                    for key in ("document_epoch", "generation", "revision"))
                and type(value.get("deleted")) is bool
                and isinstance(digest, str)
                and len(digest) == 64
                and all(ch in "0123456789abcdef" for ch in digest)
            )

        source, target = event.get("source"), event.get("target")
        return (
            all(isinstance(event.get(key), str) and event[key] and "\x00" not in event[key]
                for key in ("tenant_id", "doc_id"))
            and identity(target)
            and (identity(source) or source is None and event.get("operation") == "put")
        )

    @staticmethod
    def matches_outbox_source(
        event: Mapping[str, Any], row: Mapping[str, Any]
    ) -> bool:
        """A candidate must belong to the exact document and invalidated source."""
        source, target = event.get("source"), event.get("target")
        if not isinstance(source, Mapping) or not isinstance(target, Mapping):
            return False
        owner = row["owner"]
        if (
            row["tenant_id"] != event.get("tenant_id")
            or row["doc_id"] != event.get("doc_id")
            or owner["epoch"] != source.get("document_epoch")
            or owner["generation"] != source.get("generation")
        ):
            return False
        if (
            target.get("deleted") is True
            or target.get("document_epoch") != source.get("document_epoch")
            or target.get("generation") != source.get("generation")
        ):
            return True
        return (
            row["representation"] in {"FULL", "LATEST_BLOCKS", "FOLDED"}
            and row["revision"] == source.get("revision")
            and row["content_sha256"] == source.get("sha256")
            and (target.get("revision"), target.get("sha256"))
                != (source.get("revision"), source.get("sha256"))
        )

    def observe(
        self,
        identity: CacheTaskIdentity,
        *,
        tenant_id: str,
        doc_id: str,
        representation: str,
        revision: int,
        content_sha256: str,
        database_id: str | None = None,
    ) -> dict[str, Any]:
        if representation not in {
            "DELTA",
            "LATEST_BLOCKS",
            "FOLDED",
            "STABLE_BASE_FOLDED",
            "FULL",
        }:
            raise TypeError(
                "representation must be DELTA, LATEST_BLOCKS, FOLDED, "
                "STABLE_BASE_FOLDED, or FULL"
            )
        if (
            self._native_store is not None
            and database_id != self._native_database_id()
        ):
            raise OwnerLedgerError(
                "owner database identity does not match the native directory",
                owner_database_id=database_id,
                database_id=self._native_database_id(),
            )
        record_key = _record_id(identity)
        now = time.time_ns()

        def operation(state: dict[str, Any]) -> dict[str, Any]:
            current = state["owners"].get(record_key)
            if current is None:
                current = {
                    "record_id": record_key,
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "database_id": database_id,
                    "namespace_scope": (
                        OWNER_NAMESPACE_DATABASE_SCOPED
                        if database_id is not None
                        else OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID
                    ),
                    "representation": representation,
                    "owner": identity.to_owner(),
                    "cache_artifact_identity": identity.artifact_identity,
                    "cache_incarnation": identity.cache_incarnation,
                    "revision": int(revision),
                    "content_sha256": content_sha256,
                    "lifecycle_state": "DISCOVERED",
                    "fence": None,
                    "backend_epoch": None,
                    "retirement_requested": False,
                    "retirement_reason": None,
                    "retirement_intent_state": "NONE",
                    "retirement_source_identity": None,
                    "retirement_abort_reason": None,
                    "created_ns": now,
                    "updated_ns": now,
                    "last_remote_status": None,
                    "last_error": None,
                    "release_evidence": None,
                }
                state["owners"][record_key] = current
            else:
                changed = False
                # Records written before ENGINEERING_CLOSURE_2 did not carry
                # explicit cache incarnation metadata.  Their physical owner
                # key is the incarnation-1 artifact, so observing the same
                # immutable owner performs an idempotent in-place migration.
                if current.get("cache_artifact_identity") is None:
                    current["cache_artifact_identity"] = identity.artifact_identity
                    changed = True
                if current.get("cache_incarnation") is None:
                    current["cache_incarnation"] = identity.cache_incarnation
                    changed = True
                if current["owner"].get("cache_incarnation") is None:
                    # Upgrade only the one record already being observed.  Its
                    # incarnation-1 record id remains legacy-compatible.
                    current["owner"]["cache_incarnation"] = 1
                    changed = True
                if current.get("namespace_scope") is None:
                    # A record without an explicit namespace scope predates
                    # database-qualified external owner keys.  Even if its
                    # ledger source has since been bound to this DB, automatic
                    # remote retirement remains unsafe.
                    current["namespace_scope"] = (
                        OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID
                    )
                    changed = True
                immutable = (
                    current.get("tenant_id"),
                    current.get("doc_id"),
                    current.get("database_id"),
                    current.get("representation"),
                    current.get("owner"),
                    current.get("cache_artifact_identity"),
                    current.get("cache_incarnation"),
                    current.get("namespace_scope"),
                )
                expected = (
                    tenant_id,
                    doc_id,
                    database_id,
                    representation,
                    identity.to_owner(),
                    identity.artifact_identity,
                    identity.cache_incarnation,
                    current.get("namespace_scope"),
                )
                if immutable != expected:
                    raise OwnerLedgerError(
                        "owner identity was rebound to different document metadata",
                        record_id=record_key,
                    )
                current_revision = int(current["revision"])
                if (
                    int(revision) == current_revision
                    and content_sha256 != current["content_sha256"]
                ):
                    # A DELTA owner may grow across revisions, but one
                    # revision has exactly one authoritative byte identity.
                    # Accepting a second digest here would silently rebind the
                    # same external owner to a forked prefix chain.
                    raise OwnerLedgerError(
                        "owner observed the same revision with divergent content",
                        record_id=record_key,
                        revision=current_revision,
                        existing_content_sha256=current["content_sha256"],
                        proposed_content_sha256=content_sha256,
                    )
                if int(revision) > current_revision:
                    current["revision"] = int(revision)
                    current["content_sha256"] = content_sha256
                    changed = True
                if changed:
                    current["updated_ns"] = now
            return current

        return self._mutate(operation, operation_name="observe", record_key=record_key)

    def request_retirement(
        self, identity: CacheTaskIdentity, *, reason: str
    ) -> dict[str, Any] | None:
        record_key = _record_id(identity)
        now = time.time_ns()

        def operation(state: dict[str, Any]) -> dict[str, Any] | None:
            current = state["owners"].get(record_key)
            if current is None:
                return None
            current["retirement_requested"] = True
            current["retirement_reason"] = reason
            current["retirement_intent_state"] = "COMMITTED"
            current["retirement_abort_reason"] = None
            current["updated_ns"] = now
            return current

        return self._mutate(operation, operation_name="request_retirement", record_key=record_key)

    def prepare_retirement(
        self,
        identity: CacheTaskIdentity,
        *,
        reason: str,
        source_identity: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        """Persist a WAL-style intent before the RocksDB publication call."""

        record_key = _record_id(identity)
        source = dict(source_identity)
        now = time.time_ns()

        def operation(state: dict[str, Any]) -> dict[str, Any] | None:
            current = state["owners"].get(record_key)
            if current is None:
                return None
            if current["lifecycle_state"] == "RELEASED":
                return current
            current["retirement_requested"] = True
            current["retirement_reason"] = reason
            current["retirement_intent_state"] = "PREPARED"
            current["retirement_source_identity"] = source
            current["retirement_abort_reason"] = None
            current["updated_ns"] = now
            return current

        return self._mutate(operation, operation_name="prepare_retirement", record_key=record_key)

    def commit_retirement(
        self, identity: CacheTaskIdentity, *, reason: str | None = None
    ) -> dict[str, Any] | None:
        """Commit a prepared intent after RocksDB proves the owner is stale."""

        record_key = _record_id(identity)
        now = time.time_ns()

        def operation(state: dict[str, Any]) -> dict[str, Any] | None:
            current = state["owners"].get(record_key)
            if current is None:
                return None
            current["retirement_requested"] = True
            if reason is not None:
                current["retirement_reason"] = reason
            current["retirement_intent_state"] = "COMMITTED"
            current["retirement_abort_reason"] = None
            current["updated_ns"] = now
            return current

        return self._mutate(operation, operation_name="commit_retirement", record_key=record_key)

    def abort_retirement(
        self, identity: CacheTaskIdentity, *, reason: str
    ) -> dict[str, Any] | None:
        """Cancel an intent when the exact owner is still current in RocksDB."""

        record_key = _record_id(identity)
        now = time.time_ns()

        def operation(state: dict[str, Any]) -> dict[str, Any] | None:
            current = state["owners"].get(record_key)
            if current is None:
                return None
            current["retirement_requested"] = False
            current["retirement_intent_state"] = "ABORTED_CURRENT"
            current["retirement_abort_reason"] = reason
            current["updated_ns"] = now
            return current

        return self._mutate(operation, operation_name="abort_retirement", record_key=record_key)

    def record_remote(
        self, identity: CacheTaskIdentity, status: Mapping[str, Any], *, source: str
    ) -> dict[str, Any] | None:
        record_key = _record_id(identity)
        now = time.time_ns()
        remote = dict(status)
        raw_state = str(remote.get("state", "")).upper()
        lifecycle = raw_state if raw_state in _REMOTE_STATES else None

        def operation(state: dict[str, Any]) -> dict[str, Any] | None:
            current = state["owners"].get(record_key)
            if current is None:
                return None
            fence = remote.get("fence")
            backend_epoch = remote.get("backend_epoch")
            valid_fence = (
                isinstance(fence, int)
                and not isinstance(fence, bool)
                and fence >= 0
            )
            valid_backend_epoch = isinstance(backend_epoch, str) and bool(
                backend_epoch
            )
            current_lifecycle = str(current.get("lifecycle_state", "")).upper()
            current_fence = current.get("fence")
            current_fence_valid = (
                isinstance(current_fence, int)
                and not isinstance(current_fence, bool)
                and current_fence >= 0
            )
            current_backend_epoch = current.get("backend_epoch")
            current_backend_valid = isinstance(
                current_backend_epoch, str
            ) and bool(current_backend_epoch)

            transition_applied = lifecycle is not None
            rejection_reason: str | None = None
            if current_lifecycle in _TERMINAL_STATES:
                transition_applied = False
                rejection_reason = "TERMINAL_RELEASE_TOMBSTONE"
            elif lifecycle is None:
                transition_applied = False
                rejection_reason = "INVALID_REMOTE_LIFECYCLE"
            elif (
                current_lifecycle in _REMOTE_LIFECYCLE_RANK
                and _REMOTE_LIFECYCLE_RANK[lifecycle]
                < _REMOTE_LIFECYCLE_RANK[current_lifecycle]
            ):
                transition_applied = False
                rejection_reason = "LIFECYCLE_REGRESSION"
            elif current_fence_valid and (
                not valid_fence or fence < current_fence
            ):
                transition_applied = False
                rejection_reason = "FENCE_REGRESSION_OR_MISSING"
            elif current_backend_valid and (
                not valid_backend_epoch
                or (
                    backend_epoch != current_backend_epoch
                    and remote.get("restored_from_backend_epoch")
                    != current_backend_epoch
                )
            ):
                # Backend epochs are UUID-like process incarnations and cannot
                # be sorted.  A replacement epoch is authoritative only when
                # DaseR explicitly proves which prior epoch it restored.
                transition_applied = False
                rejection_reason = "BACKEND_EPOCH_NOT_PROVEN_SUCCESSOR"

            prior_audit = current.get("last_remote_status")
            if (
                transition_applied
                and isinstance(prior_audit, Mapping)
                and prior_audit.get("authoritative_transition_applied") is True
                and prior_audit.get("value") == remote
                and current_lifecycle == lifecycle
                and (not valid_fence or current_fence == fence)
                and (
                    not valid_backend_epoch
                    or current_backend_epoch == backend_epoch
                )
            ):
                # The current call still performed the authoritative remote
                # query.  Persisting a byte-identical fence/lifecycle payload
                # again adds no crash-recovery information, so retain the
                # already durable accepted observation and avoid a WAL write.
                return current

            current["last_remote_status"] = {
                "source": source,
                "value": remote,
                "authoritative_transition_applied": transition_applied,
                "rejection_reason": rejection_reason,
            }
            if transition_applied:
                current["lifecycle_state"] = lifecycle
                if valid_fence:
                    current["fence"] = fence
                if valid_backend_epoch:
                    current["backend_epoch"] = backend_epoch
                current["last_error"] = None
                if lifecycle == "RELEASED":
                    current["release_evidence"] = remote
            current["updated_ns"] = now
            return current

        return self._mutate(operation, operation_name="record_remote", record_key=record_key)

    def record_missing(
        self, identity: CacheTaskIdentity, error: Mapping[str, Any], *, source: str
    ) -> dict[str, Any] | None:
        return self._record_error(
            identity, error, source=source, lifecycle_state="MISSING"
        )

    def record_unavailable(
        self, identity: CacheTaskIdentity, error: Mapping[str, Any], *, source: str
    ) -> dict[str, Any] | None:
        return self._record_error(
            identity, error, source=source, lifecycle_state="UNAVAILABLE"
        )

    def _record_error(
        self,
        identity: CacheTaskIdentity,
        error: Mapping[str, Any],
        *,
        source: str,
        lifecycle_state: str,
    ) -> dict[str, Any] | None:
        record_key = _record_id(identity)
        now = time.time_ns()

        def operation(state: dict[str, Any]) -> dict[str, Any] | None:
            current = state["owners"].get(record_key)
            if current is None:
                return None
            current_lifecycle = str(
                current.get("lifecycle_state", "")
            ).upper()
            transition_applied = current_lifecycle not in _REMOTE_LIFECYCLE_RANK
            rejection_reason: str | None = None
            if current_lifecycle in _TERMINAL_STATES:
                transition_applied = False
                rejection_reason = "TERMINAL_RELEASE_TOMBSTONE"
            elif current_lifecycle in _REMOTE_LIFECYCLE_RANK:
                # MISSING/UNAVAILABLE are observations, not authoritative
                # remote lifecycle states.  In particular, erasing RETIRING
                # or RETIRED here would let a later same-fence ACTIVE status
                # evade record_remote()'s monotonic rank check and revive a
                # fenced owner.
                transition_applied = False
                rejection_reason = "REMOTE_LIFECYCLE_PRESERVED"
            if transition_applied:
                current["lifecycle_state"] = lifecycle_state
            current["last_error"] = {
                "source": source,
                "value": dict(error),
                "observed_lifecycle_state": lifecycle_state,
                "lifecycle_transition_applied": transition_applied,
                "rejection_reason": rejection_reason,
            }
            current["updated_ns"] = now
            return current

        return self._mutate(operation, operation_name=f"record_{lifecycle_state.lower()}", record_key=record_key)

    @staticmethod
    def is_terminal(record: Mapping[str, Any]) -> bool:
        return str(record.get("lifecycle_state", "")).upper() in _TERMINAL_STATES


__all__ = [
    "NATIVE_OWNER_LEDGER_AUTHORITY",
    "NATIVE_OWNER_LEDGER_SCHEMA",
    "OWNER_LEDGER_AUTHORITY",
    "OWNER_LEDGER_COVERAGE",
    "OWNER_LEDGER_SCHEMA",
    "OWNER_NAMESPACE_DATABASE_SCOPED",
    "OWNER_NAMESPACE_UNSCOPED_PRE_DATABASE_ID",
    "OwnerLedger",
    "OwnerLedgerError",
]
