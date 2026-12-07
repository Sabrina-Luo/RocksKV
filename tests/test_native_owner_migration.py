from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from typing import Any, Mapping

from revkv.native.errors import NativeConflict, NativeIOError
from revkv.native.owners import OwnerLedger, OwnerLedgerError
from revkv.native.store import NativeDocumentStore
from revkv.native.tasks import CacheTaskIdentity


class _NativeLedgerStore:
    """Small persistent-in-memory model of the native ledger ABI."""

    def __init__(self, database_path: Path, database_id: str) -> None:
        self.database_path = database_path
        self.database_id = database_id
        self.sequence = 0
        self.owners: dict[str, dict[str, Any]] = {}
        self.outbox: dict[str, dict[str, Any]] = {}
        self.owner_apply_attempts = 0
        self.fail_owner_apply_number: int | None = None
        self._failure_fired = False

    @staticmethod
    def _envelope(record_id: str, record: Mapping[str, Any]) -> dict[str, str]:
        return {
            "record_id": record_id,
            "record_json": json.dumps(
                dict(record),
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            ),
        }

    def ledger_snapshot(self) -> dict[str, Any]:
        return {
            "schema": "revkv.native.owner-ledger.v2",
            "authority": "ROCKSDB_COLUMN_FAMILY",
            "column_family": "revkv_owner_ledger_v2",
            "sequence": self.sequence,
            "owners": [
                self._envelope(record_id, self.owners[record_id])
                for record_id in sorted(self.owners)
            ],
            "outbox": [
                self._envelope(record_id, self.outbox[record_id])
                for record_id in sorted(self.outbox)
            ],
        }

    def ledger_apply(
        self,
        *,
        kind: str,
        record_id: str,
        record: Mapping[str, Any],
        expected_sequence: int,
    ) -> dict[str, Any]:
        if expected_sequence != self.sequence:
            raise NativeConflict(
                "injected ledger sequence conflict",
                status=2,
                native_code="LEDGER_SEQUENCE_CONFLICT",
                details={
                    "expected_sequence": expected_sequence,
                    "current_sequence": self.sequence,
                },
            )
        if kind == "owner":
            self.owner_apply_attempts += 1
            if (
                self.fail_owner_apply_number == self.owner_apply_attempts
                and not self._failure_fired
            ):
                self._failure_fired = True
                raise NativeIOError(
                    "injected interrupted migration",
                    status=5,
                    native_code="IO_ERROR",
                    details={"record_id": record_id},
                )
            self.owners[record_id] = copy.deepcopy(dict(record))
        elif kind == "outbox":
            self.outbox[record_id] = copy.deepcopy(dict(record))
        else:
            raise AssertionError(f"unexpected ledger kind: {kind}")
        self.sequence += 1
        return {"sequence": self.sequence}


def _legacy_sidecar(path: Path, *, owner_count: int = 2) -> bytes:
    ledger = OwnerLedger(path)
    for index in range(owner_count):
        identity = CacheTaskIdentity(
            key=f"legacy-owner-{index}",
            epoch=1,
            generation=index + 1,
            compute_signature="legacy-signature",
        )
        ledger.observe(
            identity,
            tenant_id="tenant",
            doc_id=f"doc-{index}",
            representation="DELTA" if index % 2 == 0 else "FULL",
            revision=index + 1,
            content_sha256=f"{index + 1:064x}",
        )
    # Reproduce the pre-ENGINEERING_CLOSURE_2 schema exactly: incarnation 1
    # was implicit in the four-field owner identity and artifact metadata did
    # not exist.  Its record hash remains intentionally compatible.
    payload = json.loads(path.read_text(encoding="utf-8"))
    for record in payload["owners"].values():
        record["owner"].pop("cache_incarnation", None)
        record.pop("cache_incarnation", None)
        record.pop("cache_artifact_identity", None)
        record.pop("namespace_scope", None)
    raw = (
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    path.write_bytes(raw)
    return raw


class NativeOwnerMigrationTests(unittest.TestCase):
    def test_native_completion_ignores_missing_or_corrupt_legacy_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="revkv-owner-migration-") as temporary:
            root = Path(temporary)
            sidecar = root / "documents.rocksdb.revkv-owner-ledger.json"
            original = _legacy_sidecar(sidecar)
            store = _NativeLedgerStore(root / "documents.rocksdb", "database-A")

            migrated = OwnerLedger(sidecar, native_store=store)  # type: ignore[arg-type]
            migration = migrated.boundary()["legacy_sidecar"]
            self.assertEqual(migration["status"], "MIGRATED")
            self.assertEqual(migration["database_id"], "database-A")
            self.assertEqual(migration["imported_owner_count"], 2)
            self.assertEqual(migration["imported_this_attempt"], 2)
            migrated_records = migrated.records()
            self.assertEqual(
                {record["database_id"] for record in migrated_records},
                {"database-A"},
            )
            self.assertEqual(
                {record["namespace_scope"] for record in migrated_records},
                {"UNSCOPED_PRE_DATABASE_ID"},
            )

            # Binding the ledger source to this native DB makes subsequent
            # observation idempotent.  It deliberately does not upgrade the
            # ambiguous pre-database-id external owner namespace into an
            # automatically reclaimable one.
            legacy_identity = CacheTaskIdentity(
                key="legacy-owner-0",
                epoch=1,
                generation=1,
                compute_signature="legacy-signature",
            )
            observed = migrated.observe(
                legacy_identity,
                tenant_id="tenant",
                doc_id="doc-0",
                database_id="database-A",
                representation="DELTA",
                revision=1,
                content_sha256=f"{1:064x}",
            )
            self.assertEqual(observed["namespace_scope"], "UNSCOPED_PRE_DATABASE_ID")
            self.assertEqual(observed["database_id"], "database-A")
            with self.assertRaisesRegex(
                OwnerLedgerError, "database identity does not match"
            ):
                migrated.observe(
                    CacheTaskIdentity("wrong-database-owner", 1, 1, "legacy-signature"),
                    tenant_id="tenant",
                    doc_id="doc-0",
                    database_id="database-B",
                    representation="DELTA",
                    revision=1,
                    content_sha256=f"{1:064x}",
                )
            backup = Path(migration["backup_path"])
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(stat.S_IMODE(sidecar.stat().st_mode), 0o440)
            self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o440)
            sequence_after_migration = store.sequence

            sidecar.unlink()
            missing_source = OwnerLedger(
                sidecar, native_store=store  # type: ignore[arg-type]
            )
            missing_status = missing_source.boundary()["legacy_sidecar"]
            self.assertEqual(
                missing_status["status"], "COMPLETED_NATIVE_AUTHORITY"
            )
            self.assertEqual(
                missing_status["source_revalidation"],
                "SKIPPED_AFTER_NATIVE_COMPLETION",
            )
            self.assertEqual(store.sequence, sequence_after_migration)
            self.assertEqual(len(missing_source.records()), 2)

            sidecar.write_bytes(b"not-json and deliberately no longer trusted")
            corrupt_source = OwnerLedger(
                sidecar, native_store=store  # type: ignore[arg-type]
            )
            self.assertEqual(
                corrupt_source.boundary()["legacy_sidecar"]["status"],
                "COMPLETED_NATIVE_AUTHORITY",
            )
            self.assertEqual(store.sequence, sequence_after_migration)
            self.assertEqual(len(corrupt_source.records()), 2)

    def test_corrupt_source_before_native_completion_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="revkv-owner-corrupt-first-") as temporary:
            root = Path(temporary)
            sidecar = root / "documents.rocksdb.revkv-owner-ledger.json"
            sidecar.write_bytes(b"not-json")
            store = _NativeLedgerStore(root / "documents.rocksdb", "database-A")

            with self.assertRaisesRegex(
                OwnerLedgerError, "cannot read legacy owner ledger for migration"
            ):
                OwnerLedger(sidecar, native_store=store)  # type: ignore[arg-type]
            self.assertEqual(store.sequence, 0)
            self.assertEqual(store.owners, {})
            self.assertEqual(store.outbox, {})

    def test_interrupted_import_resumes_without_duplicate_records(self) -> None:
        with tempfile.TemporaryDirectory(prefix="revkv-owner-resume-") as temporary:
            root = Path(temporary)
            sidecar = root / "documents.rocksdb.revkv-owner-ledger.json"
            original = _legacy_sidecar(sidecar)
            store = _NativeLedgerStore(root / "documents.rocksdb", "database-A")
            store.fail_owner_apply_number = 2

            with self.assertRaisesRegex(NativeIOError, "interrupted migration"):
                OwnerLedger(sidecar, native_store=store)  # type: ignore[arg-type]
            self.assertEqual(store.sequence, 1)
            self.assertEqual(len(store.owners), 1)
            self.assertEqual(store.outbox, {})
            backup = sidecar.with_name(f"{sidecar.name}.pre-native-v2.bak")
            self.assertEqual(backup.read_bytes(), original)

            sidecar.unlink()
            with self.assertRaisesRegex(
                OwnerLedgerError, "disappeared before migration completed"
            ):
                OwnerLedger(sidecar, native_store=store)  # type: ignore[arg-type]
            self.assertEqual(store.sequence, 1)
            sidecar.write_bytes(original)

            recovered = OwnerLedger(sidecar, native_store=store)  # type: ignore[arg-type]
            recovery = recovered.boundary()["legacy_sidecar"]
            self.assertEqual(recovery["status"], "MIGRATED")
            self.assertEqual(recovery["imported_owner_count"], 2)
            self.assertEqual(recovery["imported_this_attempt"], 1)
            self.assertEqual(len(store.owners), 2)
            self.assertEqual(len(store.outbox), 1)
            completed_sequence = store.sequence

            idempotent = OwnerLedger(
                sidecar, native_store=store  # type: ignore[arg-type]
            )
            self.assertEqual(
                idempotent.boundary()["legacy_sidecar"]["status"],
                "COMPLETED_NATIVE_AUTHORITY",
            )
            self.assertEqual(store.sequence, completed_sequence)
            self.assertEqual(len(store.owners), 2)
            self.assertEqual(len(store.outbox), 1)

    def test_identical_owner_ids_are_isolated_by_native_database(self) -> None:
        with tempfile.TemporaryDirectory(prefix="revkv-owner-two-db-") as temporary:
            root = Path(temporary)
            store_a = _NativeLedgerStore(root / "a.rocksdb", "database-A")
            store_b = _NativeLedgerStore(root / "b.rocksdb", "database-B")
            ledger_a = OwnerLedger(
                root / "a.legacy.json", native_store=store_a  # type: ignore[arg-type]
            )
            ledger_b = OwnerLedger(
                root / "b.legacy.json", native_store=store_b  # type: ignore[arg-type]
            )
            identity = CacheTaskIdentity("same-key", 1, 1, "same-signature")

            record_a = ledger_a.observe(
                identity,
                tenant_id="tenant",
                doc_id="same-doc",
                database_id="database-A",
                representation="DELTA",
                revision=1,
                content_sha256="a" * 64,
            )
            record_b = ledger_b.observe(
                identity,
                tenant_id="tenant",
                doc_id="same-doc",
                database_id="database-B",
                representation="DELTA",
                revision=1,
                content_sha256="a" * 64,
            )
            self.assertEqual(record_a["record_id"], record_b["record_id"])
            self.assertEqual(ledger_a.boundary()["database_id"], "database-A")
            self.assertEqual(ledger_b.boundary()["database_id"], "database-B")
            with self.assertRaisesRegex(
                OwnerLedgerError, "database identity does not match"
            ):
                ledger_a.observe(
                    CacheTaskIdentity("wrong-db-key", 1, 1, "same-signature"),
                    tenant_id="tenant",
                    doc_id="same-doc",
                    database_id="database-B",
                    representation="DELTA",
                    revision=1,
                    content_sha256="a" * 64,
                )

            ledger_a.request_retirement(identity, reason="database-A-only")
            observed_a = ledger_a.records()[0]
            observed_b = ledger_b.records()[0]
            self.assertTrue(observed_a["retirement_requested"])
            self.assertFalse(observed_b["retirement_requested"])
            self.assertEqual(observed_a["database_id"], "database-A")
            self.assertEqual(observed_b["database_id"], "database-B")
            self.assertEqual(observed_a["namespace_scope"], "DATABASE_SCOPED")
            self.assertEqual(observed_b["namespace_scope"], "DATABASE_SCOPED")
            self.assertEqual(store_a.sequence, 2)
            self.assertEqual(store_b.sequence, 1)

    def test_completion_marker_is_bound_to_database_identity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="revkv-owner-marker-db-") as temporary:
            root = Path(temporary)
            sidecar = root / "documents.rocksdb.revkv-owner-ledger.json"
            _legacy_sidecar(sidecar, owner_count=1)
            store = _NativeLedgerStore(root / "documents.rocksdb", "database-A")
            OwnerLedger(sidecar, native_store=store)  # type: ignore[arg-type]

            store.database_id = "database-B"
            with self.assertRaisesRegex(
                OwnerLedgerError, "belongs to a different database"
            ):
                OwnerLedger(sidecar, native_store=store)  # type: ignore[arg-type]


class RealNativeOwnerMigrationTests(unittest.TestCase):
    """Exercise migration through the real RocksDB CF when explicitly enabled."""

    def test_real_native_cf_migrates_and_recovers_without_sidecar(self) -> None:
        library = os.environ.get("REVKV_NATIVE_LIBRARY")
        patch_sha256 = os.environ.get("REVKV_NATIVE_EXPECTED_PATCH_SHA256")
        if not library or not patch_sha256 or not Path(library).is_file():
            self.skipTest(
                "NOT_RUN: real native owner migration requires the qualified library env"
            )
        with tempfile.TemporaryDirectory(prefix="revkv-owner-real-native-") as temporary:
            root = Path(temporary)
            database = root / "documents.rocksdb"
            sidecar = root / "documents.rocksdb.revkv-owner-ledger.json"
            _legacy_sidecar(sidecar, owner_count=1)

            with NativeDocumentStore.open(
                database,
                library_path=library,
                expected_patch_sha256=patch_sha256,
            ) as store:
                migrated = OwnerLedger(sidecar, native_store=store)
                self.assertEqual(
                    migrated.boundary()["legacy_sidecar"]["status"], "MIGRATED"
                )
                self.assertEqual(len(migrated.records()), 1)
                sequence_after_migration = migrated.snapshot()["sequence"]
                database_id = store.database_id

            sidecar.chmod(0o600)
            sidecar.write_bytes(b"corrupt-after-complete")
            with NativeDocumentStore.open(
                database,
                library_path=library,
                expected_patch_sha256=patch_sha256,
                create_if_missing=False,
            ) as reopened_store:
                self.assertEqual(reopened_store.database_id, database_id)
                recovered = OwnerLedger(sidecar, native_store=reopened_store)
                self.assertEqual(
                    recovered.boundary()["legacy_sidecar"]["status"],
                    "COMPLETED_NATIVE_AUTHORITY",
                )
                self.assertEqual(recovered.snapshot()["sequence"], sequence_after_migration)
                self.assertEqual(len(recovered.records()), 1)


if __name__ == "__main__":
    unittest.main()
