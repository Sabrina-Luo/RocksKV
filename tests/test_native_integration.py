from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from revkv.native.errors import (
    NativeBusy,
    NativeConflict,
    NativeCorruption,
    NativeInvalidArgument,
    NativeNotFound,
    NativeUnsupported,
)
from revkv.native.service import NativeRevKVService
from revkv.native.store import NativeDocumentStore
from revkv.native.abi import RevKVNativeBuffer
from revkv.native.unified_policy import (
    LIVE_ACTIONS,
    RISK_METHOD,
    CostInterval,
    LiveActionEstimate,
    QStop2Calibration,
    QStop2Node,
)


def _compaction_identity(value: dict[str, object]) -> dict[str, object]:
    return {
        "expected_revision": int(value["revision"]),
        "expected_epoch": int(value["document_epoch"]),
        "expected_generation": int(value["generation"]),
        "expected_content_sha256": str(value["sha256"]),
    }


def _range_driver_id(target_doc_id: str, first: str, serial: int) -> str:
    """Return a unique driver key with the target's encoded key width.

    ``DocumentKey`` places the document length before the document bytes.  A
    differently sized filler therefore does not necessarily overlap the
    target's SST range even when its text looks adjacent.  Tests use ``0`` and
    ``z`` as the first byte so the driver keys bracket the ASCII document IDs
    under test while retaining the exact same encoded length.
    """

    if len(target_doc_id) < 2:
        raise ValueError("natural-compaction target must contain at least 2 bytes")
    width = len(target_doc_id) - 1
    suffix = f"{serial:0{width}x}"
    if len(suffix) != width:
        raise ValueError("natural-compaction driver serial exceeds key width")
    return first + suffix


def _drive_ordinary_natural_job(
    store: NativeDocumentStore,
    target_doc_id: str,
    *,
    serial: int,
    timeout_seconds: float = 10.0,
    completion_event: str = "PUBLISHED",
) -> dict[str, object]:
    """Create one bounded, ordinary flush/picker opportunity.

    The armed Merge operand and a same-width lower key share one oversized
    memtable.  The following tiny ordinary Put rotates that memtable.  Its
    flush must write the large payload before the natural picker can start, so
    the tiny foreground write has released ``representation_gate`` by then.
    No CompactRange/``compact`` RPC participates in this path.  Publication
    tests use the default terminal event; KEEP tests can instead wait for the
    installed physical job so they do not mistake an in-flight candidate for
    a completed semantic decision.
    """

    low_doc_id = _range_driver_id(target_doc_id, "0", serial)
    trigger_doc_id = _range_driver_id(target_doc_id, "z", serial)
    # Large enough that the 256 KiB document-CF memtable cannot remain mutable,
    # and deliberately much slower to flush than the following tiny WAL write.
    store.put_document(
        "native-test",
        low_doc_id,
        "d" * (8 * 1024 * 1024),
        f"put-natural-low-{serial}",
    )
    store.put_document(
        "native-test",
        trigger_doc_id,
        "t",
        f"put-natural-trigger-{serial}",
    )

    deadline = time.monotonic() + timeout_seconds
    trace = store.trace(clear=False)
    while not any(
        event.get("event") == completion_event for event in trace["events"]
    ):
        if time.monotonic() >= deadline:
            break
        time.sleep(0.02)
        trace = store.trace(clear=False)
    return trace


class NativeLibraryIntegrationTests(unittest.TestCase):
    """Real-library qualification; absence is an explicit SKIP, never PASS."""

    def setUp(self) -> None:
        library = os.environ.get("REVKV_NATIVE_LIBRARY")
        patch_sha = os.environ.get("REVKV_NATIVE_EXPECTED_PATCH_SHA256")
        if not library or not patch_sha:
            self.skipTest(
                "NOT_RUN: set REVKV_NATIVE_LIBRARY and "
                "REVKV_NATIVE_EXPECTED_PATCH_SHA256 for real native qualification"
            )
        path = Path(library)
        if not path.is_absolute() or not path.is_file():
            self.skipTest(
                "NOT_RUN: REVKV_NATIVE_LIBRARY is not an existing absolute file"
            )
        self.library = path
        self.patch_sha = patch_sha
        self.temp = tempfile.TemporaryDirectory(prefix="revkv-native-real-")

    def tearDown(self) -> None:
        temporary = getattr(self, "temp", None)
        if temporary is not None:
            temporary.cleanup()

    def test_cpu_document_rebase_reopen_and_native_trace(self) -> None:
        database = Path(self.temp.name) / "documents.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document("native-test", "doc", "A🙂B", "put-1")
            patched = store.patch_document(
                "native-test",
                "doc",
                int(created["revision"]),
                1,
                5,
                "X",
                "patch-1",
                expected_old="🙂",
                expected_content_sha256=str(created["sha256"]),
                expected_epoch=int(created["document_epoch"]),
            )
            latest = store.get_latest("native-test", "doc")
            view = store.get_inference_view("native-test", "doc")
            self.assertEqual(latest["revision"], patched["revision"])
            self.assertEqual(latest["sha256"], patched["sha256"])
            self.assertEqual(view["revision"], latest["revision"])
            self.assertEqual(len(view["ordered_patches"]), 1)
            native_patch = view["ordered_patches"][0]
            self.assertEqual(
                base64.b64decode(native_patch["removed_base64"]), "🙂".encode()
            )
            self.assertEqual(
                base64.b64decode(native_patch["replacement_base64"]), b"X"
            )
            _, model_patches = NativeRevKVService._model_material(view)
            self.assertIn('"removed_utf8":"🙂"', model_patches)
            self.assertIn('"replacement_utf8":"X"', model_patches)
            rebased = store.rebase_document(
                "native-test",
                "doc",
                "rebase-1",
                expected_revision=int(latest["revision"]),
                expected_epoch=int(latest["document_epoch"]),
                expected_generation=int(latest["generation"]),
                expected_content_sha256=str(latest["sha256"]),
                reason="cpu-only-integration",
            )
            after = store.get_latest("native-test", "doc")
            self.assertEqual(after["revision"], latest["revision"])
            self.assertEqual(after["sha256"], latest["sha256"])
            self.assertGreater(after["generation"], latest["generation"])
            self.assertEqual(after["generation"], rebased["generation"])
            trace = store.trace(clear=False)
            self.assertTrue(trace.get("native_authority"))
            self.assertGreaterEqual(int(trace.get("dbimpl_read_calls", 0)), 1)
            self.assertGreaterEqual(int(trace.get("dbimpl_write_calls", 0)), 1)

        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as reopened:
            durable = reopened.get_latest("native-test", "doc")
            self.assertEqual(durable["revision"], latest["revision"])
            self.assertEqual(durable["sha256"], latest["sha256"])
            self.assertEqual(durable["generation"], after["generation"])

    def test_patch_replay_survives_cpu_rebase_reopen_and_epoch_reuse(self) -> None:
        database = Path(self.temp.name) / "durable-replay.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document("native-test", "replay", "alpha", "put-1")
            result_hash = hashlib.sha256(b"beta").hexdigest()
            patched = store.patch_document(
                "native-test",
                "replay",
                1,
                0,
                5,
                "beta",
                "patch-response-lost",
                expected_old="alpha",
                expected_epoch=1,
                result_content_sha256=result_hash,
                request_coordinate_system="document",
            )
            store.rebase_document(
                "native-test",
                "replay",
                "cpu-rebase",
                expected_revision=2,
                expected_epoch=1,
                expected_generation=1,
                expected_content_sha256=result_hash,
                reason="replay-qualification",
            )

        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as reopened:
            replay = reopened.patch_document(
                "native-test",
                "replay",
                1,
                0,
                5,
                "beta",
                "patch-response-lost",
                expected_old="alpha",
                expected_epoch=1,
                result_content_sha256=result_hash,
                request_coordinate_system="document",
            )
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["revision"], patched["revision"])
            self.assertEqual(replay["generation"], patched["generation"])
            self.assertEqual(replay["sha256"], patched["sha256"])
            with self.assertRaises(NativeConflict) as collision:
                reopened.patch_document(
                    "native-test",
                    "replay",
                    1,
                    0,
                    5,
                    "different",
                    "patch-response-lost",
                    expected_old="alpha",
                    expected_epoch=1,
                    result_content_sha256=hashlib.sha256(b"different").hexdigest(),
                    request_coordinate_system="document",
                )
            self.assertEqual(
                collision.exception.native_code,
                "MUTATION_IDEMPOTENCY_CONFLICT",
            )
            current = reopened.get_latest("native-test", "replay")
            deleted = reopened.delete_document(
                "native-test",
                "replay",
                "delete-1",
                expected_revision=int(current["revision"]),
                expected_epoch=1,
                expected_content_sha256=str(current["sha256"]),
            )
            recreated = reopened.put_document(
                "native-test", "replay", "epoch-two", "patch-response-lost"
            )
            self.assertEqual(recreated["document_epoch"], 2)
            self.assertEqual(recreated["document_epoch"], deleted["document_epoch"] + 1)
            old = reopened.mutation_replay(
                "native-test", "replay", 1, "patch-response-lost"
            )
            new = reopened.mutation_replay(
                "native-test", "replay", 2, "patch-response-lost"
            )
            self.assertEqual(old["operation"], "patch")
            self.assertEqual(new["operation"], "put")

    def test_put_replay_is_document_wide_and_never_resurrects_after_delete(
        self,
    ) -> None:
        database = Path(self.temp.name) / "put-response-loss.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document(
                "native-test", "put-replay", "epoch one", "put-response-lost"
            )
            deleted = store.delete_document(
                "native-test",
                "put-replay",
                "delete-before-put-retry",
                expected_revision=int(created["revision"]),
                expected_epoch=int(created["document_epoch"]),
                expected_content_sha256=str(created["sha256"]),
            )
            self.assertEqual(deleted["document_epoch"], 1)

        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as reopened:
            replay = reopened.put_document(
                "native-test", "put-replay", "epoch one", "put-response-lost"
            )
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["document_epoch"], created["document_epoch"])
            self.assertEqual(replay["revision"], created["revision"])
            self.assertEqual(replay["generation"], created["generation"])
            self.assertEqual(replay["sha256"], created["sha256"])
            with self.assertRaises(NativeNotFound):
                reopened.get_latest("native-test", "put-replay")
            with self.assertRaises(NativeConflict) as payload_collision:
                reopened.put_document(
                    "native-test",
                    "put-replay",
                    "changed payload",
                    "put-response-lost",
                )
            self.assertEqual(
                payload_collision.exception.native_code,
                "MUTATION_IDEMPOTENCY_CONFLICT",
            )

            recreated = reopened.put_document(
                "native-test", "put-replay", "epoch two", "put-epoch-two"
            )
            self.assertEqual(recreated["document_epoch"], 2)
            replay_after_recreate = reopened.put_document(
                "native-test", "put-replay", "epoch one", "put-response-lost"
            )
            self.assertTrue(replay_after_recreate["idempotent_replay"])
            self.assertEqual(replay_after_recreate["document_epoch"], 1)
            current = reopened.get_latest("native-test", "put-replay")
            self.assertEqual(current["document_epoch"], 2)
            self.assertEqual(current["sha256"], recreated["sha256"])
            self.assertEqual(
                base64.b64decode(current["content_base64"]), b"epoch two"
            )

    def test_patch_replay_uses_original_derived_arm_decision(self) -> None:
        database = Path(self.temp.name) / "patch-arm-replay.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document(
                "native-test", "arm-replay", "abcdef", "put-arm-replay"
            )
            committed = store.patch_document(
                "native-test",
                "arm-replay",
                int(created["revision"]),
                1,
                2,
                "X",
                "patch-arm-response-lost",
                expected_old="b",
                expected_epoch=int(created["document_epoch"]),
                arm_natural_rebase_after_patch=True,
            )
            replay = store.patch_document(
                "native-test",
                "arm-replay",
                int(created["revision"]),
                1,
                2,
                "X",
                "patch-arm-response-lost",
                expected_old="b",
                expected_epoch=int(created["document_epoch"]),
                arm_natural_rebase_after_patch=False,
            )
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["revision"], committed["revision"])
            self.assertEqual(replay["generation"], committed["generation"])
            durable = store.mutation_replay(
                "native-test", "arm-replay", 1, "patch-arm-response-lost"
            )
            self.assertTrue(durable["patch"]["arm_natural_rebase_after_patch"])
            view = store.get_inference_view("native-test", "arm-replay")
            self.assertTrue(view["maintenance"]["natural_rebase_intent"])

    def test_save_no_change_is_typed_and_does_not_claim_durable_replay(
        self,
    ) -> None:
        database = Path(self.temp.name) / "save-no-change.rocksdb"
        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as service:
            created = service.create(
                "native-test", "no-change", "unchanged", "put-no-change"
            )
            values = {
                "tenant_id": "native-test",
                "doc_id": "no-change",
                "expected_revision": int(created["revision"]),
                "expected_epoch": int(created["document_epoch"]),
                "expected_generation": int(created["generation"]),
                "expected_content_sha256": str(created["sha256"]),
                "proposed_text": "unchanged",
            }
            for _ in range(2):
                with self.assertRaises(NativeInvalidArgument) as no_change:
                    service.save_document("save-no-change", **values)
                self.assertEqual(
                    no_change.exception.native_code, "NO_CHANGE_MUTATION"
                )
            replay = service.store.mutation_replay(
                "native-test", "no-change", 1, "save-no-change"
            )
            self.assertEqual(replay, {"found": False})

    def test_raw_mutations_without_epoch_fail_closed(self) -> None:
        database = Path(self.temp.name) / "required-epoch.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document(
                "native-test", "required-epoch", "base", "put-required-epoch"
            )
            with self.assertRaises(NativeInvalidArgument) as missing:
                store._call(
                    "delete",
                    {
                        "tenant_id": "native-test",
                        "doc_id": "required-epoch",
                        "request_id": "delete-missing-epoch",
                        "expected_revision": int(created["revision"]),
                        "expected_content_sha256": str(created["sha256"]),
                    },
                )
            self.assertEqual(missing.exception.native_code, "MISSING_FIELD")
            latest = store.get_latest("native-test", "required-epoch")
            self.assertEqual(latest["sha256"], created["sha256"])

    def test_save_response_loss_replays_before_stale_preview_after_reopen(self) -> None:
        database = Path(self.temp.name) / "save-response-loss.rocksdb"
        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as service:
            service.create("native-test", "save", "hello world", "put-save")
            before = service.get("native-test", "save")
            values = {
                "tenant_id": "native-test",
                "doc_id": "save",
                "expected_revision": int(before["revision"]),
                "expected_epoch": int(before["document_epoch"]),
                "expected_generation": int(before["generation"]),
                "expected_content_sha256": str(before["sha256"]),
                "proposed_text": "hello durable world",
            }
            committed = service.save_document("save-response-lost", **values)
            service.rebase(
                "native-test",
                "save",
                "save-followup-rebase",
                expected_revision=int(committed["revision"]),
                expected_epoch=int(committed["document_epoch"]),
                expected_generation=int(committed["generation"]),
                expected_content_sha256=str(committed["sha256"]),
            )

        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as reopened:
            replay = reopened.save_document("save-response-lost", **values)
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["revision"], committed["revision"])
            self.assertEqual(replay["generation"], committed["generation"])
            self.assertEqual(replay["sha256"], committed["sha256"])
            with self.assertRaises(NativeConflict) as collision:
                reopened.save_document(
                    "save-response-lost",
                    **{**values, "proposed_text": "conflicting payload"},
                )
            self.assertEqual(
                collision.exception.native_code,
                "MUTATION_IDEMPOTENCY_CONFLICT",
            )
            without_generation = dict(values)
            without_generation.pop("expected_generation")
            with self.assertRaises(NativeConflict) as optional_collision:
                reopened.save_document(
                    "save-response-lost", **without_generation
                )
            self.assertEqual(
                optional_collision.exception.native_code,
                "MUTATION_IDEMPOTENCY_CONFLICT",
            )

    def test_compact_and_delete_response_loss_replay_before_product_fences(self) -> None:
        database = Path(self.temp.name) / "lifecycle-response-loss.rocksdb"
        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as service:
            created = service.create(
                "native-test", "compact-replay", "base", "put-compact"
            )
            first = service.compact(
                "native-test",
                "compact-replay",
                "compact-response-lost",
                int(created["revision"]),
                expected_epoch=int(created["document_epoch"]),
                expected_generation=int(created["generation"]),
            )
            service.compact(
                "native-test",
                "compact-replay",
                "compact-followup",
                int(first["revision"]),
                expected_epoch=int(first["document_epoch"]),
                expected_generation=int(first["generation"]),
            )
            delete_created = service.create(
                "native-test", "delete-replay", "remove me", "put-delete"
            )
            deleted = service.delete(
                "native-test",
                "delete-replay",
                "delete-response-lost",
                expected_revision=int(delete_created["revision"]),
                expected_epoch=int(delete_created["document_epoch"]),
                expected_content_sha256=str(delete_created["sha256"]),
            )

        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as reopened:
            compact_replay = reopened.compact(
                "native-test",
                "compact-replay",
                "compact-response-lost",
                int(created["revision"]),
                expected_epoch=int(created["document_epoch"]),
                expected_generation=int(created["generation"]),
            )
            self.assertTrue(compact_replay["idempotent_replay"])
            self.assertFalse(compact_replay["cpu_base_published"])
            self.assertEqual(compact_replay["generation"], first["generation"])
            self.assertEqual(
                (
                    compact_replay["old_generation"],
                    compact_replay["new_generation"],
                ),
                (int(created["generation"]), int(first["generation"])),
            )
            self.assertEqual(
                compact_replay["original_publication"]["target"]["generation"],
                first["generation"],
            )
            with self.assertRaises(NativeConflict) as compact_collision:
                reopened.compact(
                    "native-test",
                    "compact-replay",
                    "compact-response-lost",
                    int(created["revision"]),
                    expected_epoch=int(created["document_epoch"]),
                    expected_generation=int(created["generation"]) + 1,
                )
            self.assertEqual(
                compact_collision.exception.native_code,
                "MUTATION_IDEMPOTENCY_CONFLICT",
            )
            with self.assertRaises(NativeConflict) as operation_collision:
                current = reopened.get("native-test", "compact-replay")
                reopened.delete(
                    "native-test",
                    "compact-replay",
                    "compact-response-lost",
                    expected_revision=int(current["revision"]),
                    expected_epoch=int(current["document_epoch"]),
                    expected_content_sha256=str(current["sha256"]),
                )
            self.assertEqual(
                operation_collision.exception.native_code,
                "MUTATION_IDEMPOTENCY_CONFLICT",
            )

            delete_replay = reopened.delete(
                "native-test",
                "delete-replay",
                "delete-response-lost",
                expected_revision=int(delete_created["revision"]),
                expected_epoch=int(delete_created["document_epoch"]),
                expected_content_sha256=str(delete_created["sha256"]),
            )
            self.assertTrue(delete_replay["idempotent_replay"])
            self.assertEqual(delete_replay["revision"], deleted["revision"])
            recreated = reopened.create(
                "native-test",
                "delete-replay",
                "epoch two remains",
                "delete-response-lost",
            )
            self.assertEqual(recreated["document_epoch"], 2)
            old_delete = reopened.delete(
                "native-test",
                "delete-replay",
                "delete-response-lost",
                expected_revision=int(delete_created["revision"]),
                expected_epoch=int(delete_created["document_epoch"]),
                expected_content_sha256=str(delete_created["sha256"]),
            )
            self.assertTrue(old_delete["idempotent_replay"])
            self.assertEqual(
                reopened.get("native-test", "delete-replay")["sha256"],
                recreated["sha256"],
            )

    def test_operand_writer_format_guard_is_durable_and_forward_only(self) -> None:
        database = Path(self.temp.name) / "format-guard.rocksdb"
        expected_guard = {
            "forward_only": True,
            "minimum_reader_operand_version": 4,
            "schema_version": 1,
            "writer_version": 5,
        }
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            self.assertEqual(store.open_result["format_guard"], expected_guard)
            store.put_document("native-test", "guard", "abcdef", "put-guard")
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as reopened:
            self.assertEqual(reopened.open_result["format_guard"], expected_guard)
            self.assertEqual(
                base64.b64decode(
                    reopened.get_latest("native-test", "guard")["content_base64"]
                ),
                b"abcdef",
            )

    def test_previous_writer_is_fenced_after_forward_only_migration(self) -> None:
        previous_library = os.environ.get("REVKV_NATIVE_PREVIOUS_LIBRARY")
        previous_patch_sha = os.environ.get(
            "REVKV_NATIVE_PREVIOUS_EXPECTED_PATCH_SHA256"
        )
        if not previous_library or not previous_patch_sha:
            self.skipTest(
                "NOT_RUN: set previous native library and patch identity for "
                "forward-only migration qualification"
            )
        previous_path = Path(previous_library)
        if not previous_path.is_absolute() or not previous_path.is_file():
            self.skipTest("NOT_RUN: previous native library path is unavailable")

        legacy = ctypes.CDLL(str(previous_path), mode=ctypes.RTLD_LOCAL)
        free_buffer = legacy.revkv_native_buffer_free
        free_buffer.argtypes = [ctypes.POINTER(RevKVNativeBuffer)]
        free_buffer.restype = None

        def call_legacy(function_name: str, handle: ctypes.c_void_p, value: dict) -> tuple[int, dict]:
            encoded = json.dumps(
                value, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            payload = (ctypes.c_uint8 * len(encoded)).from_buffer_copy(encoded)
            output = RevKVNativeBuffer()
            function = getattr(legacy, function_name)
            function.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(RevKVNativeBuffer),
            ]
            function.restype = ctypes.c_int
            status = int(function(handle, payload, len(encoded), ctypes.byref(output)))
            try:
                result = json.loads(ctypes.string_at(output.data, output.len))
            finally:
                free_buffer(ctypes.byref(output))
            return status, result

        def open_legacy(database: Path) -> tuple[int, dict, ctypes.c_void_p]:
            encoded = json.dumps(
                {
                    "create_if_missing": True,
                    "database_path": str(database),
                    "schema": "revkv.native.open.v1",
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            payload = (ctypes.c_uint8 * len(encoded)).from_buffer_copy(encoded)
            output = RevKVNativeBuffer()
            handle = ctypes.c_void_p()
            function = legacy.revkv_native_open
            function.argtypes = [
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(RevKVNativeBuffer),
            ]
            function.restype = ctypes.c_int
            status = int(
                function(payload, len(encoded), ctypes.byref(handle), ctypes.byref(output))
            )
            try:
                result = json.loads(ctypes.string_at(output.data, output.len))
            finally:
                free_buffer(ctypes.byref(output))
            return status, result, handle

        def close_legacy(handle: ctypes.c_void_p) -> tuple[int, dict]:
            output = RevKVNativeBuffer()
            function = legacy.revkv_native_close
            function.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(RevKVNativeBuffer),
            ]
            function.restype = ctypes.c_int
            status = int(function(handle, ctypes.byref(output)))
            try:
                result = json.loads(ctypes.string_at(output.data, output.len))
            finally:
                free_buffer(ctypes.byref(output))
            return status, result

        database = Path(self.temp.name) / "format-guard-migration.rocksdb"
        status, opened, legacy_handle = open_legacy(database)
        self.assertEqual(status, 0, opened)
        status, put = call_legacy(
            "revkv_native_put",
            legacy_handle,
            {
                "content_base64": base64.b64encode(b"abcdef").decode("ascii"),
                "doc_id": "migrate",
                "operation": "put",
                "request_id": "put-old",
                "schema": "revkv.native.request.v1",
                "tenant_id": "native-test",
            },
        )
        self.assertEqual(status, 0, put)
        status, unknown_put = call_legacy(
            "revkv_native_put",
            legacy_handle,
            {
                "content_base64": base64.b64encode(b"abcdef").decode("ascii"),
                "doc_id": "migrate-unknown",
                "operation": "put",
                "request_id": "put-unknown-history",
                "schema": "revkv.native.request.v1",
                "tenant_id": "native-test",
            },
        )
        self.assertEqual(status, 0, unknown_put)
        status, unknown_patch = call_legacy(
            "revkv_native_patch",
            legacy_handle,
            {
                "doc_id": "migrate-unknown",
                "end_byte": 2,
                "expected_epoch": 1,
                "expected_revision": 1,
                "operation": "patch",
                "replacement_base64": base64.b64encode(b"X").decode("ascii"),
                "request_id": "patch-overwrites-put-id",
                "schema": "revkv.native.request.v1",
                "start_byte": 1,
                "tenant_id": "native-test",
            },
        )
        self.assertEqual(status, 0, unknown_patch)
        status, crash_put = call_legacy(
            "revkv_native_put",
            legacy_handle,
            {
                "content_base64": base64.b64encode(b"crash-window").decode(
                    "ascii"
                ),
                "doc_id": "migration-crash-window",
                "operation": "put",
                "request_id": "put-crash-window",
                "schema": "revkv.native.request.v1",
                "tenant_id": "native-test",
            },
        )
        self.assertEqual(status, 0, crash_put)
        status, closed = close_legacy(legacy_handle)
        self.assertEqual(status, 0, closed)

        crash_env = os.environ.copy()
        crash_env[
            "REVKV_NATIVE_TEST_ONLY_CRASH_BEFORE_LEGACY_PUT_MIGRATION_COMMIT"
        ] = "1"
        crashed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from pathlib import Path; "
                    "from revkv.native.store import NativeDocumentStore; "
                    "NativeDocumentStore.open(Path(sys.argv[1]), "
                    "library_path=Path(sys.argv[2]), "
                    "expected_patch_sha256=sys.argv[3], "
                    "create_if_missing=False)"
                ),
                str(database),
                str(self.library),
                self.patch_sha,
            ],
            check=False,
            capture_output=True,
            env=crash_env,
            text=True,
        )
        self.assertEqual(crashed.returncode, 87, crashed.stderr)

        # No migration row is visible without the forward guard: I:/P:/Q:
        # and guard4 share one sync WriteBatch.  A pre-commit crash therefore
        # leaves writer v3 admissible with the entire old state, not a hybrid.
        status, still_v3, legacy_handle = open_legacy(database)
        self.assertEqual(status, 0, still_v3)
        status, crash_deleted = call_legacy(
            "revkv_native_delete",
            legacy_handle,
            {
                "doc_id": "migration-crash-window",
                "expected_epoch": 1,
                "expected_revision": 1,
                "operation": "delete",
                "request_id": "delete-in-precommit-window",
                "schema": "revkv.native.request.v1",
                "tenant_id": "native-test",
            },
        )
        self.assertEqual(status, 0, crash_deleted)
        status, crash_recreated = call_legacy(
            "revkv_native_put",
            legacy_handle,
            {
                "content_base64": base64.b64encode(b"crash-window").decode(
                    "ascii"
                ),
                "doc_id": "migration-crash-window",
                "operation": "put",
                "request_id": "put-crash-window",
                "schema": "revkv.native.request.v1",
                "tenant_id": "native-test",
            },
        )
        self.assertEqual(status, 0, crash_recreated)
        self.assertEqual(crash_recreated["document_epoch"], 2)
        status, closed = close_legacy(legacy_handle)
        self.assertEqual(status, 0, closed)

        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as migrated:
            self.assertEqual(
                migrated.open_result["format_guard"]["writer_version"], 5
            )
            self.assertEqual(
                migrated.open_result["format_guard_column_family"],
                "revkv_format_guard_v3",
            )
            migrated_latest = migrated.get_latest("native-test", "migrate")
            with self.assertRaises(NativeConflict) as operation_collision:
                migrated.rebase_document(
                    "native-test",
                    "migrate",
                    "put-old",
                    expected_revision=int(migrated_latest["revision"]),
                    expected_epoch=int(migrated_latest["document_epoch"]),
                    expected_generation=int(migrated_latest["generation"]),
                    expected_content_sha256=str(migrated_latest["sha256"]),
                    reason="must-not-guess-legacy-operation",
                )
            self.assertEqual(
                operation_collision.exception.native_code,
                "MUTATION_IDEMPOTENCY_CONFLICT",
            )
            inferred_put_replay = migrated.put_document(
                "native-test", "migrate", "abcdef", "put-old"
            )
            self.assertTrue(inferred_put_replay["idempotent_replay"])
            self.assertEqual(inferred_put_replay["document_epoch"], 1)
            deleted = migrated.delete_document(
                "native-test",
                "migrate",
                "delete-after-v3-upgrade",
                expected_revision=int(migrated_latest["revision"]),
                expected_epoch=int(migrated_latest["document_epoch"]),
                expected_content_sha256=str(migrated_latest["sha256"]),
            )
            self.assertEqual(deleted["document_epoch"], 1)
            lost_response_retry = migrated.put_document(
                "native-test", "migrate", "abcdef", "put-old"
            )
            self.assertTrue(lost_response_retry["idempotent_replay"])
            self.assertEqual(lost_response_retry["document_epoch"], 1)
            with self.assertRaises(NativeNotFound):
                migrated.get_latest("native-test", "migrate")
            with self.assertRaises(NativeConflict) as changed_legacy_payload:
                migrated.put_document(
                    "native-test", "migrate", "changed", "put-old"
                )
            self.assertEqual(
                changed_legacy_payload.exception.native_code,
                "MUTATION_IDEMPOTENCY_CONFLICT",
            )

            unknown_latest = migrated.get_latest(
                "native-test", "migrate-unknown"
            )
            migrated.delete_document(
                "native-test",
                "migrate-unknown",
                "delete-unknown-history",
                expected_revision=int(unknown_latest["revision"]),
                expected_epoch=int(unknown_latest["document_epoch"]),
                expected_content_sha256=str(unknown_latest["sha256"]),
            )
            for request_id in ("put-unknown-history", "brand-new-put-id"):
                with self.assertRaises(NativeConflict) as quarantined:
                    migrated.put_document(
                        "native-test",
                        "migrate-unknown",
                        "abcdef",
                        request_id,
                    )
                self.assertEqual(
                    quarantined.exception.native_code,
                    "LEGACY_PUT_HISTORY_QUARANTINED",
                )
            with self.assertRaises(NativeNotFound):
                migrated.get_latest("native-test", "migrate-unknown")

            crash_latest = migrated.get_latest(
                "native-test", "migration-crash-window"
            )
            self.assertEqual(crash_latest["document_epoch"], 2)
            crash_replay = migrated.put_document(
                "native-test",
                "migration-crash-window",
                "crash-window",
                "put-crash-window",
            )
            self.assertTrue(crash_replay["idempotent_replay"])
            self.assertEqual(crash_replay["document_epoch"], 2)
            migrated.delete_document(
                "native-test",
                "migration-crash-window",
                "delete-after-atomic-upgrade",
                expected_revision=int(crash_latest["revision"]),
                expected_epoch=int(crash_latest["document_epoch"]),
                expected_content_sha256=str(crash_latest["sha256"]),
            )
            replay_after_delete = migrated.put_document(
                "native-test",
                "migration-crash-window",
                "crash-window",
                "put-crash-window",
            )
            self.assertTrue(replay_after_delete["idempotent_replay"])
            self.assertEqual(replay_after_delete["document_epoch"], 2)
            with self.assertRaises(NativeConflict) as crash_quarantine:
                migrated.put_document(
                    "native-test",
                    "migration-crash-window",
                    "new epoch",
                    "new-put-after-crash-window",
                )
            self.assertEqual(
                crash_quarantine.exception.native_code,
                "LEGACY_PUT_HISTORY_QUARANTINED",
            )
            with self.assertRaises(NativeNotFound):
                migrated.get_latest("native-test", "migration-crash-window")

        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as reopened_migration:
            replay = reopened_migration.put_document(
                "native-test", "migrate", "abcdef", "put-old"
            )
            self.assertTrue(replay["idempotent_replay"])
            with self.assertRaises(NativeNotFound):
                reopened_migration.get_latest("native-test", "migrate")
            with self.assertRaises(NativeConflict) as durable_quarantine:
                reopened_migration.put_document(
                    "native-test",
                    "migrate-unknown",
                    "replacement",
                    "new-after-reopen",
                )
            self.assertEqual(
                durable_quarantine.exception.native_code,
                "LEGACY_PUT_HISTORY_QUARANTINED",
            )

        # Writer v4 persists idempotency rows that writer v3 does not
        # understand.  The pre-v4 binary knows this guard CF and must reject
        # the newer writer version before it can mutate the database.
        status, fenced, legacy_handle = open_legacy(database)
        self.assertEqual(status, 7, fenced)
        self.assertFalse(bool(legacy_handle.value))
        self.assertEqual(fenced["code"], "FORWARD_FORMAT_UNSUPPORTED")
        self.assertEqual(
            fenced["details"]["required_writer_version"],
            4,
        )

    def test_true_compaction_policy_keep_then_natural_flush_rebase(self) -> None:
        """A physical job keeps; an armed normal-flush job publishes Base."""
        database = Path(self.temp.name) / "integrated.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document("native-test", "compact", "abcdef", "put")
            first = store.patch_document(
                "native-test",
                "compact",
                int(created["revision"]),
                1,
                2,
                "X",
                "patch-1",
                expected_epoch=int(created["document_epoch"]),
                arm_natural_rebase_after_patch=True,
            )
            kept = store.compact(
                tenant_id="native-test",
                doc_id="compact",
            )
            self.assertGreaterEqual(int(kept["jobs_seen"]), 1)
            self.assertFalse(kept["integrated"])
            self.assertEqual(int(kept["published"]), 0)
            kept_view = store.get_inference_view("native-test", "compact")
            self.assertEqual(kept_view["generation"], created["generation"])
            self.assertEqual(len(kept_view["ordered_patches"]), 1)
            self.assertTrue(
                kept_view["maintenance"]["natural_rebase_intent"]
            )
            keep_trace = store.trace(clear=False)
            manual_keep_jobs = [
                event
                for event in keep_trace["events"]
                if event.get("event") == "KEEP_JOB"
                and event.get("manual") is True
                and event.get("reason") == "MANUAL_PHYSICAL_ONLY"
            ]
            self.assertTrue(manual_keep_jobs, keep_trace)
            keep_job = manual_keep_jobs[-1]
            self.assertGreater(int(keep_job["input_bytes"]), 0)
            self.assertEqual(
                int(keep_job["input_files"]),
                len(keep_job["input_file_numbers"]),
            )
            self.assertTrue(keep_job["input_file_numbers"])
            self.assertEqual(keep_job["mode"], "NATURAL")
            self.assertIn("smallest_user_key_base64", keep_job)
            self.assertIn("largest_user_key_base64", keep_job)

            second = store.patch_document(
                "native-test",
                "compact",
                int(first["revision"]),
                3,
                4,
                "Y",
                "patch-2",
                expected_epoch=int(created["document_epoch"]),
            )
            published = store.compact(
                tenant_id="native-test",
                doc_id="compact",
                integrated=True,
                **_compaction_identity(
                    store.get_inference_view("native-test", "compact")
                ),
            )
            self.assertGreaterEqual(int(published["published"]), 1)
            self.assertEqual(published["trigger"], "NATURAL_FLUSH")
            self.assertTrue(published["rebase"]["requested"])
            self.assertTrue(published["rebase"]["eligible"])
            self.assertTrue(published["rebase"]["attempted"])
            self.assertGreaterEqual(int(published["rebase"]["materialized"]), 1)
            self.assertGreaterEqual(int(published["rebase"]["published"]), 1)
            latest = store.get_latest("native-test", "compact")
            self.assertEqual(base64.b64decode(latest["content_base64"]), b"aXcYef")
            self.assertEqual(latest["revision"], second["revision"])
            self.assertEqual(latest["generation"], created["generation"] + 1)
            view = store.get_inference_view("native-test", "compact")
            self.assertEqual(view["ordered_patches"], [])
            self.assertEqual(view["base_revision"], latest["revision"])
            self.assertEqual(
                view["maintenance"],
                {
                    "natural_rebase_intent": False,
                    "natural_source": None,
                    "policy_patch_bytes": 0,
                    "publication_source": None,
                    "rebase_publication_pending": False,
                },
            )
            outbox = [
                json.loads(str(item["record_json"]))
                for item in store.ledger_snapshot()["outbox"]
            ]
            natural = [
                item for item in outbox if item.get("operation") == "natural_rebase"
            ]
            self.assertEqual(len(natural), 1)
            self.assertEqual(natural[0]["source"]["generation"], 1)
            self.assertEqual(natural[0]["target"]["generation"], 2)
            trace = store.trace(clear=False)
            events = [event["event"] for event in trace["events"]]
            self.assertIn("KEEP", events)
            self.assertIn("MATERIALIZED", events)
            self.assertIn("PUBLISHED", events)
            natural_jobs = [
                event
                for event in trace["events"]
                if event.get("event") == "CANDIDATE_JOB"
                and event.get("mode") == "POLICY_WINDOW"
                and event.get("manual") is False
            ]
            self.assertTrue(natural_jobs, trace)
            self.assertTrue(natural_jobs[-1]["input_file_numbers"])
            self.assertEqual(
                int(natural_jobs[-1]["input_files"]),
                len(natural_jobs[-1]["input_file_numbers"]),
            )
            self.assertGreater(int(natural_jobs[-1]["input_bytes"]), 0)
            publications = [
                event
                for event in trace["events"]
                if event.get("event") == "PUBLISHED"
            ]
            self.assertTrue(publications[-1]["output_file_numbers"])
            self.assertTrue(publications[-1]["input_file_numbers"])
            self.assertGreater(int(publications[-1]["input_bytes"]), 0)

    def test_ordinary_patch_operand_rebases_in_background_sst_job(self) -> None:
        """A regular large write creates the opportunity; no compact RPC does."""

        database = Path(self.temp.name) / "ordinary-natural.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            payload = "A" * (384 * 1024)
            created = store.put_document(
                "native-test", "ordinary", payload, "put-ordinary"
            )
            # Ordinary oversized writes make the target Base's memtable
            # immutable before the patch arrives.  Wait for real SST output,
            # not CANDIDATE_JOB: RocksDB may first make a trivial L0->Ln move,
            # which intentionally bypasses the semantic CompactionJob hook.
            for index in range(4):
                store.put_document(
                    "native-test",
                    f"ordinary-preflush-driver-{index}",
                    str(index) * (384 * 1024),
                    f"put-ordinary-preflush-driver-{index}",
                )
            preflush_deadline = time.monotonic() + 10.0
            while len(list(database.glob("*.sst"))) < 2:
                self.assertLess(
                    time.monotonic(),
                    preflush_deadline,
                    "ordinary Base did not reach durable SST output",
                )
                time.sleep(0.02)
            patched = store.patch_document(
                "native-test",
                "ordinary",
                int(created["revision"]),
                17,
                18,
                "Z",
                "patch-ordinary",
                expected_old="A",
                expected_content_sha256=str(created["sha256"]),
                expected_epoch=int(created["document_epoch"]),
                arm_natural_rebase_after_patch=True,
            )

            # A bounded pair of ordinary writes rotates an SST whose exact
            # key range includes the target.  The background picker, not a
            # CompactRange/compact RPC, owns the resulting semantic job.
            trace = _drive_ordinary_natural_job(
                store,
                "ordinary",
                serial=2,
            )
            self.assertTrue(
                any(
                    event.get("event") == "PUBLISHED"
                    for event in trace["events"]
                ),
                "ordinary overlapping flush did not publish a natural job: "
                + json.dumps(trace, sort_keys=True),
            )

            # The first normal read after manifest publication must recover
            # the cross-column-family publication outbox while this same
            # process remains open.
            view = store.get_inference_view("native-test", "ordinary")
            self.assertGreater(
                int(view["generation"]), int(created["generation"])
            )
            self.assertEqual(view["revision"], patched["revision"])
            self.assertEqual(view["base_revision"], patched["revision"])
            self.assertEqual(view["ordered_patches"], [])
            self.assertFalse(view["maintenance"]["rebase_publication_pending"])
            self.assertIsNone(view["maintenance"]["publication_source"])
            latest = store.get_latest("native-test", "ordinary")
            content = base64.b64decode(latest["content_base64"])
            self.assertEqual(content[17:18], b"Z")

            first_ledger = store.ledger_snapshot()
            natural_outbox = [
                json.loads(str(item["record_json"]))
                for item in first_ledger["outbox"]
                if json.loads(str(item["record_json"])).get("operation")
                == "natural_rebase"
                and json.loads(str(item["record_json"])).get("doc_id")
                == "ordinary"
            ]
            self.assertEqual(len(natural_outbox), 1)
            self.assertEqual(natural_outbox[0]["source"]["generation"], 1)
            self.assertEqual(natural_outbox[0]["target"]["generation"], 2)
            # A second status read is a no-op: deterministic publication IDs
            # must not append another owner-ledger event.
            second_ledger = store.ledger_snapshot()
            self.assertEqual(second_ledger["sequence"], first_ledger["sequence"])
            self.assertEqual(second_ledger["outbox"], first_ledger["outbox"])

            trace = store.trace(clear=False)
            natural_jobs = [
                event
                for event in trace["events"]
                if event.get("event") == "CANDIDATE_JOB"
                and event.get("mode") == "NATURAL"
                and event.get("manual") is False
            ]
            self.assertTrue(natural_jobs, trace)
            self.assertTrue(
                any(
                    event.get("event") == "MERGE"
                    and event.get("natural_rebase_armed") is True
                    for event in trace["events"]
                ),
                trace,
            )
            self.assertTrue(
                any(event.get("event") == "PUBLISHED" for event in trace["events"]),
                trace,
            )
            self.assertEqual(
                sum(
                    event.get("event") == "PUBLICATION_OUTBOX_RECOVERED"
                    for event in trace["events"]
                ),
                1,
                trace,
            )

    def test_followup_cpu_rebase_and_delete_preserve_natural_publication(self) -> None:
        """A follow-up mutation cannot erase an installed natural event."""

        for final_operation in ("rebase", "delete"):
            with self.subTest(final_operation=final_operation):
                doc_id = f"{final_operation}-followup"
                database = (
                    Path(self.temp.name) / f"ordinary-{final_operation}.rocksdb"
                )
                store = NativeDocumentStore.open(
                    database,
                    library_path=self.library,
                    expected_patch_sha256=self.patch_sha,
                )
                self.addCleanup(store.close)
                created = store.put_document(
                    "native-test", doc_id, "A" * (384 * 1024), f"put-{doc_id}"
                )
                for index in range(4):
                    store.put_document(
                        "native-test",
                        f"{doc_id}-preflush-driver-{index}",
                        str(index) * (384 * 1024),
                        f"put-{doc_id}-preflush-driver-{index}",
                    )
                preflush_deadline = time.monotonic() + 10.0
                while len(list(database.glob("*.sst"))) < 2:
                    self.assertLess(
                        time.monotonic(),
                        preflush_deadline,
                        f"ordinary Base did not reach SST output for {doc_id}",
                    )
                    time.sleep(0.02)
                patched = store.patch_document(
                    "native-test",
                    doc_id,
                    int(created["revision"]),
                    7,
                    8,
                    "Z",
                    f"patch-{doc_id}",
                    expected_old="A",
                    expected_content_sha256=str(created["sha256"]),
                    expected_epoch=int(created["document_epoch"]),
                    arm_natural_rebase_after_patch=True,
                )
                trace = _drive_ordinary_natural_job(
                    store,
                    doc_id,
                    serial=1,
                )
                self.assertTrue(
                    any(
                        event.get("event") == "PUBLISHED"
                        for event in trace["events"]
                    ),
                    "natural publication missing after bounded overlapping "
                    "ordinary flush: "
                    + json.dumps({"doc_id": doc_id, "trace": trace}, sort_keys=True),
                )
                # Deliberately issue the mutation without get_latest,
                # get_inference_view, or ledger_snapshot.  Its write-side
                # recovery must durably append the natural 1->2 event before
                # publishing the 2->3 mutation.
                if final_operation == "rebase":
                    final_result = store.rebase_document(
                        "native-test",
                        doc_id,
                        "cpu-after-natural",
                        expected_revision=int(patched["revision"]),
                        expected_epoch=int(patched["document_epoch"]),
                        expected_generation=int(created["generation"]) + 1,
                        expected_content_sha256=str(patched["sha256"]),
                        reason="publication-order-regression",
                    )
                else:
                    final_result = store.delete_document(
                        "native-test",
                        doc_id,
                        "delete-after-natural",
                        expected_revision=int(patched["revision"]),
                        expected_epoch=int(patched["document_epoch"]),
                        expected_content_sha256=str(patched["sha256"]),
                    )
                self.assertEqual(int(final_result["generation"]), 3)

                ledger = store.ledger_snapshot()
                records = [
                    json.loads(str(item["record_json"]))
                    for item in ledger["outbox"]
                ]
                natural = [
                    item
                    for item in records
                    if item.get("doc_id") == doc_id
                    and item.get("operation") == "natural_rebase"
                ]
                final = [
                    item
                    for item in records
                    if item.get("doc_id") == doc_id
                    and item.get("operation") == final_operation
                ]
                self.assertEqual(len(natural), 1, records)
                self.assertEqual(len(final), 1, records)
                self.assertEqual(natural[0]["source"]["generation"], 1)
                self.assertEqual(natural[0]["target"]["generation"], 2)
                self.assertEqual(final[0]["source"]["generation"], 2)
                self.assertEqual(final[0]["target"]["generation"], 3)

                recovered = [
                    event
                    for event in store.trace(clear=False)["events"]
                    if event.get("event") == "PUBLICATION_OUTBOX_RECOVERED"
                ]
                self.assertEqual(len(recovered), 1)
                repeated = store.ledger_snapshot()
                self.assertEqual(repeated["sequence"], ledger["sequence"])
                self.assertEqual(repeated["outbox"], ledger["outbox"])
                store.close()

    def test_later_ordinary_patch_invalidates_frozen_natural_intent(self) -> None:
        """A newer mutation wins even if the older operand requested Rebase."""

        database = Path(self.temp.name) / "ordinary-natural-race.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document(
                "native-test",
                "ordinary-race",
                "A" * (384 * 1024),
                "put-race",
            )
            # Put the Base in an earlier SST before freezing the first patch
            # operand.  The bounded driver below can then flush both patch
            # operands in one overlapping, same-width SST and create one
            # deterministic ordinary picker opportunity.
            for index in range(4):
                store.put_document(
                    "native-test",
                    f"ordinary-race-preflush-{index}",
                    str(index) * (384 * 1024),
                    f"put-race-preflush-{index}",
                )
            preflush_deadline = time.monotonic() + 10.0
            while len(list(database.glob("*.sst"))) < 2:
                self.assertLess(
                    time.monotonic(),
                    preflush_deadline,
                    "ordinary race Base did not reach durable SST output",
                )
                time.sleep(0.02)
            first = store.patch_document(
                "native-test",
                "ordinary-race",
                int(created["revision"]),
                1,
                2,
                "X",
                "patch-race-arm",
                expected_epoch=int(created["document_epoch"]),
                arm_natural_rebase_after_patch=True,
            )
            second = store.patch_document(
                "native-test",
                "ordinary-race",
                int(first["revision"]),
                3,
                4,
                "Y",
                "patch-race-newer",
                expected_epoch=int(created["document_epoch"]),
                arm_natural_rebase_after_patch=False,
            )
            store.trace(clear=True)
            trace = _drive_ordinary_natural_job(
                store,
                "ordinary-race",
                serial=3,
                completion_event="JOB_INSTALLED_NO_REBASE",
            )
            natural_jobs = [
                event
                for event in trace["events"]
                if event.get("event") == "CANDIDATE_JOB"
                and event.get("mode") == "NATURAL"
            ]
            self.assertTrue(natural_jobs, trace)
            self.assertTrue(
                any(
                    event.get("event") == "KEEP"
                    and event.get("reason") == "POLICY_KEEP"
                    for event in trace["events"]
                ),
                trace,
            )

            view = store.get_inference_view("native-test", "ordinary-race")
            self.assertEqual(view["generation"], created["generation"])
            self.assertEqual(view["revision"], second["revision"])
            self.assertEqual(len(view["ordered_patches"]), 2)
            self.assertFalse(view["maintenance"]["natural_rebase_intent"])
            self.assertFalse(
                any(event.get("event") == "MATERIALIZED" for event in trace["events"]),
                trace,
            )

    def test_targeted_compaction_isolates_other_eligible_document(self) -> None:
        """A document-scoped job cannot fuse another eligible patch chain."""
        database = Path(self.temp.name) / "targeted.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            def first_patch(doc_id: str, value: str):
                created = store.put_document(
                    "native-test", doc_id, "abcdef", f"put-{doc_id}"
                )
                first = store.patch_document(
                    "native-test",
                    doc_id,
                    int(created["revision"]),
                    1,
                    2,
                    value,
                    f"patch-1-{doc_id}",
                    expected_epoch=int(created["document_epoch"]),
                )
                return created, first

            target_created, target_first = first_patch("target", "X")
            other_created, other_first = first_patch("other", "M")
            seeded = store.compact()
            self.assertFalse(seeded["integrated"])
            self.assertEqual(seeded["scope"], "column_family")
            self.assertEqual(int(seeded["published"]), 0)
            store.patch_document(
                "native-test",
                "target",
                int(target_first["revision"]),
                3,
                4,
                "Y",
                "patch-2-target",
                expected_epoch=int(target_created["document_epoch"]),
            )
            store.patch_document(
                "native-test",
                "other",
                int(other_first["revision"]),
                3,
                4,
                "N",
                "patch-2-other",
                expected_epoch=int(other_created["document_epoch"]),
            )
            target_before = store.get_inference_view("native-test", "target")
            other_before = store.get_inference_view("native-test", "other")

            compacted = store.compact(
                tenant_id="native-test",
                doc_id="target",
                integrated=True,
                **_compaction_identity(target_before),
            )
            self.assertEqual(compacted["scope"], "document")
            self.assertEqual(
                compacted["counter_semantics"], "call_window_delta"
            )
            self.assertGreaterEqual(int(compacted["jobs_seen"]), 1)
            self.assertEqual(int(compacted["published"]), 1)
            self.assertGreaterEqual(
                int(compacted["published_total"]), int(compacted["published"])
            )

            target_after = store.get_inference_view("native-test", "target")
            other_after = store.get_inference_view("native-test", "other")
            self.assertEqual(
                int(target_after["generation"]),
                int(target_created["generation"]) + 1,
            )
            self.assertEqual(target_after["ordered_patches"], [])
            self.assertEqual(target_after["revision"], target_before["revision"])
            self.assertEqual(target_after["sha256"], target_before["sha256"])
            self.assertEqual(other_after, other_before)
            self.assertEqual(
                int(other_after["generation"]), int(other_created["generation"])
            )

            # The public wrapper and native request both fail closed to a
            # physical-only exact-range compaction.
            physical = store.compact(tenant_id="native-test", doc_id="other")
            self.assertFalse(physical["integrated"])
            self.assertEqual(physical["scope"], "document")
            self.assertEqual(int(physical["published"]), 0)
            self.assertEqual(
                store.get_inference_view("native-test", "other"), other_before
            )

            # A second call reports its own window, not the prior publication.
            # Clearing the public trace cannot reset the monotonic counters
            # used to delimit that window.
            store.trace(clear=True)
            repeated = store.compact(
                tenant_id="native-test",
                doc_id="target",
                integrated=True,
                **_compaction_identity(
                    store.get_inference_view("native-test", "target")
                ),
            )
            self.assertEqual(repeated["counter_semantics"], "call_window_delta")
            self.assertEqual(int(repeated["published"]), 0)
            self.assertGreaterEqual(
                int(repeated["published_total"]),
                int(compacted["published_total"]),
            )

    def test_native_compaction_scope_rejects_partial_or_empty_identity(self) -> None:
        database = Path(self.temp.name) / "invalid-compaction-scope.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            with self.assertRaises(NativeInvalidArgument) as partial:
                store._call(
                    "compact", {"integrated": True, "tenant_id": "tenant"}
                )
            self.assertEqual(partial.exception.native_code, "INCOMPLETE_IDENTITY")

            with self.assertRaises(NativeInvalidArgument) as empty:
                store._call(
                    "compact",
                    {"doc_id": "", "integrated": True, "tenant_id": ""},
                )
            self.assertEqual(empty.exception.native_code, "EMPTY_IDENTITY")

            with self.assertRaises(NativeInvalidArgument) as unscoped:
                store._call("compact", {"integrated": True})
            self.assertEqual(
                unscoped.exception.native_code, "INTEGRATED_SCOPE_REQUIRED"
            )

            with self.assertRaises(NativeInvalidArgument) as unfenced:
                store._call(
                    "compact",
                    {
                        "integrated": True,
                        "tenant_id": "tenant",
                        "doc_id": "doc",
                    },
                )
            self.assertEqual(
                unfenced.exception.native_code,
                "COMPACTION_SOURCE_IDENTITY_REQUIRED",
            )

    def test_inference_lease_closes_view_to_attach_mutation_window(self) -> None:
        database = Path(self.temp.name) / "inference-lease.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document("tenant", "doc", "abcdef", "put")
            lease = store.begin_inference("tenant", "doc")
            self.assertEqual(lease["view"]["revision"], created["revision"])
            with self.assertRaises(NativeBusy) as blocked:
                store.patch_document(
                    "tenant",
                    "doc",
                    int(created["revision"]),
                    1,
                    2,
                    "X",
                    "patch",
                    expected_epoch=int(created["document_epoch"]),
                )
            self.assertEqual(blocked.exception.native_code, "INFERENCE_LEASE_ACTIVE")
            with self.assertRaises(NativeBusy):
                store.compact(
                    tenant_id="tenant",
                    doc_id="doc",
                    integrated=True,
                    **_compaction_identity(dict(lease["view"])),
                )
            ended = store.end_inference(int(lease["lease_id"]))
            self.assertTrue(ended["ended"])
            patched = store.patch_document(
                "tenant",
                "doc",
                int(created["revision"]),
                1,
                2,
                "X",
                "patch",
                expected_epoch=int(created["document_epoch"]),
            )
            self.assertEqual(patched["revision"], int(created["revision"]) + 1)
            with self.assertRaises(NativeNotFound) as duplicate_end:
                store.end_inference(int(lease["lease_id"]))
            self.assertEqual(
                duplicate_end.exception.native_code, "INFERENCE_LEASE_NOT_FOUND"
            )

    def test_unarmed_background_compaction_keeps_semantic_representation(self) -> None:
        """Natural jobs cannot publish Base without a persisted policy intent."""
        database = Path(self.temp.name) / "background-physical.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            window_created = store.put_document(
                "native-test", "window", "abcdef", "put-window"
            )
            window_first = store.patch_document(
                "native-test",
                "window",
                int(window_created["revision"]),
                1,
                2,
                "W",
                "patch-1-window",
                expected_epoch=int(window_created["document_epoch"]),
            )
            store.compact()
            store.patch_document(
                "native-test",
                "window",
                int(window_first["revision"]),
                3,
                4,
                "Q",
                "patch-2-window",
                expected_epoch=int(window_created["document_epoch"]),
            )
            closed_window = store.compact(
                tenant_id="native-test",
                doc_id="window",
                integrated=True,
                **_compaction_identity(
                    store.get_inference_view("native-test", "window")
                ),
            )
            self.assertEqual(int(closed_window["published"]), 1)

            created = store.put_document(
                "native-test", "background", "abcdef", "put-background"
            )
            first = store.patch_document(
                "native-test",
                "background",
                int(created["revision"]),
                1,
                2,
                "X",
                "patch-1-background",
                expected_epoch=int(created["document_epoch"]),
            )
            seeded = store.compact()
            self.assertFalse(seeded["integrated"])
            store.patch_document(
                "native-test",
                "background",
                int(first["revision"]),
                3,
                4,
                "Y",
                "patch-2-background",
                expected_epoch=int(created["document_epoch"]),
            )
            before = store.get_inference_view("native-test", "background")
            self.assertEqual(len(before["ordered_patches"]), 2)
            store.trace(clear=True)

            # Cross the 256 KiB write buffer repeatedly.  With the native CF's
            # L0 trigger of two this schedules background flush/compaction,
            # without opening an integrated maintenance window.
            filler = "z" * (180 * 1024)
            for index in range(8):
                store.put_document(
                    "native-test",
                    f"filler-{index}",
                    filler,
                    f"put-filler-{index}",
                )

            deadline = time.monotonic() + 5.0
            trace = store.trace(clear=False)
            while int(trace["jobs_seen"]) == 0 and time.monotonic() < deadline:
                time.sleep(0.02)
                trace = store.trace(clear=False)
            self.assertGreaterEqual(int(trace["jobs_seen"]), 1, trace)
            self.assertEqual(int(trace["published"]), 0, trace)
            self.assertTrue(
                any(
                    (
                        event.get("event") == "CANDIDATE_JOB"
                        and event.get("mode") == "NATURAL"
                    )
                    or (
                        event.get("event") == "KEEP_JOB"
                        and event.get("reason")
                        in {"EXCLUSIVE_GATE_BUSY", "PIN_PRESENT", "SNAPSHOT_PRESENT"}
                    )
                    for event in trace["events"]
                ),
                trace,
            )
            self.assertEqual(
                store.get_inference_view("native-test", "background"), before
            )

    def test_utf8_conflict_idempotency_delete_and_recreate_epoch(self) -> None:
        """The native authority rejects stale/invalid edits and fences epochs."""
        database = Path(self.temp.name) / "mutation.rocksdb"
        with NativeDocumentStore.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as store:
            created = store.put_document("tenant", "doc", "A🙂B", "put-1")
            patched = store.patch_document(
                "tenant",
                "doc",
                int(created["revision"]),
                1,
                5,
                "中",
                "patch-1",
                expected_old="🙂",
                expected_epoch=int(created["document_epoch"]),
            )
            replay = store.patch_document(
                "tenant",
                "doc",
                int(created["revision"]),
                1,
                5,
                "中",
                "patch-1",
                expected_old="🙂",
                expected_epoch=int(created["document_epoch"]),
            )
            self.assertTrue(replay["idempotent_replay"])
            with self.assertRaises(NativeConflict):
                store.patch_document(
                    "tenant",
                    "doc",
                    int(created["revision"]),
                    1,
                    4,
                    "X",
                    "bad",
                    expected_epoch=int(created["document_epoch"]),
                )
            with self.assertRaises(NativeConflict):
                store.patch_document(
                    "tenant",
                    "doc",
                    int(created["revision"]),
                    1,
                    5,
                    "X",
                    "stale",
                    expected_epoch=int(created["document_epoch"]),
                )

            deleted = store.delete_document(
                "tenant",
                "doc",
                "delete-1",
                expected_revision=int(patched["revision"]),
                expected_epoch=int(patched["document_epoch"]),
            )
            with self.assertRaises(NativeNotFound):
                store.get_latest("tenant", "doc")
            recreated = store.put_document("tenant", "doc", "new", "put-2")
            self.assertEqual(
                recreated["document_epoch"], deleted["document_epoch"] + 1
            )
            self.assertEqual(recreated["generation"], 1)

    def test_ec13_qar_executes_source_bound_cpu_first_lazy_rebase(self) -> None:
        """QAR is not only a shadow argmin: it publishes through native CAS."""

        database = Path(self.temp.name) / "ec13-qar-live.rocksdb"
        interval = CostInterval(0.0, 0.0, 0.0)
        estimates = {
            action: LiveActionEstimate(
                action=action,
                native_valid=True,
                projection_supported=True,
                owner_fenced=True,
                context_fits=True,
                risk_upper=0.2 if action != "REBASE_LAZY" else 0.01,
                risk_method=RISK_METHOD,
                maintenance=interval,
                warm_request=interval,
                first_excess=interval,
                eviction_penalty=interval,
                transition_peak_hbm_bytes=0,
                transition_peak_dram_bytes=0,
                transition_peak_nvme_bytes=0,
                source="INTEGRATION_TEST_CALIBRATION",
            )
            for action in LIVE_ACTIONS
        }
        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as service:
            created = service.create("native-test", "ec13-live", "alpha=old\n", "put")
            patched = service.patch(
                "native-test",
                "ec13-live",
                int(created["revision"]),
                "patch",
                "new",
                start_byte=6,
                end_byte=9,
                expected_old="old",
                expected_epoch=int(created["document_epoch"]),
            )
            execution = service.unified_policy_apply(
                "native-test",
                "ec13-live",
                "ec13-qar-rebase",
                strategy="QAR",
                estimates=estimates,
                pending_requests=1,
                query_rate_per_second=0.0,
                update_rate_per_second=0.0,
                hbm_budget_bytes=1,
                dram_budget_bytes=1,
                nvme_budget_bytes=1,
            )
            self.assertEqual(execution["action_executed"], "REBASE_LAZY")
            self.assertEqual(execution["decision"]["trigger"], "QUALITY_OR_CAPACITY_GATE")
            self.assertTrue(execution["cpu_base_published"])
            self.assertEqual(execution["gpu_build_policy"], "LAZY_ON_FIRST_REAL_QUERY")
            self.assertEqual(execution["source_identity"]["revision"], patched["revision"])
            self.assertGreater(
                execution["result_identity"]["generation"],
                execution["source_identity"]["generation"],
            )
            self.assertEqual(service.get("native-test", "ec13-live")["content_utf8"], "alpha=new\n")
            self.assertEqual(
                service.inference_view("native-test", "ec13-live")["ordered_patches"], []
            )
        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as reopened:
            self.assertEqual(reopened.get("native-test", "ec13-live")["content_utf8"], "alpha=new\n")
            self.assertEqual(
                reopened.inference_view("native-test", "ec13-live")["generation"],
                execution["result_identity"]["generation"],
            )

    def test_ec19_qstop2_executes_source_bound_cpu_first_lazy_rebase(self) -> None:
        """A qualified two-event decision uses the same native CAS boundary."""

        database = Path(self.temp.name) / "ec19-qstop2-live.rocksdb"
        zero = CostInterval(0.0, 0.0, 0.0)
        estimates = {
            action: LiveActionEstimate(
                action=action,
                native_valid=True,
                projection_supported=True,
                owner_fenced=True,
                context_fits=True,
                risk_upper=0.2 if action != "REBASE_LAZY" else 0.01,
                risk_method=RISK_METHOD,
                maintenance=zero,
                warm_request=zero,
                first_excess=zero,
                eviction_penalty=zero,
                transition_peak_hbm_bytes=0,
                transition_peak_dram_bytes=0,
                transition_peak_nvme_bytes=0,
                source="EC19_TEST_PAST_ONLY_CALIBRATION",
            )
            for action in LIVE_ACTIONS
        }
        states = {}
        root_transitions = {}
        for action in LIVE_ACTIONS:
            root_transitions[action] = {}
            for event in ("query", "edit", "eligible_compaction"):
                level1_id = f"l1:{action}:{event}"
                root_transitions[action][event] = level1_id
                level1_transitions = {}
                for next_action in LIVE_ACTIONS:
                    level1_transitions[next_action] = {}
                    for next_event in ("query", "edit", "eligible_compaction"):
                        level2_id = f"l2:{action}:{event}:{next_action}:{next_event}"
                        level1_transitions[next_action][next_event] = level2_id
                        states[level2_id] = QStop2Node(
                            state_id=level2_id,
                            estimates=estimates,
                            pending_requests=1 if next_event == "query" else 0,
                            elapsed_seconds=10.0,
                            generation_delta=int(action == "REBASE_LAZY")
                            + int(next_action == "REBASE_LAZY"),
                            chain_length=int(event == "edit")
                            + int(next_event == "edit"),
                            cache_state="COLD",
                            lazy_build_pending=False,
                            maintenance_source="INTEGRATION_TEST",
                            eligible_compaction=next_event == "eligible_compaction",
                            paid_components={},
                            transitions={},
                        )
                states[level1_id] = QStop2Node(
                    state_id=level1_id,
                    estimates=estimates,
                    pending_requests=1 if event == "query" else 0,
                    elapsed_seconds=5.0,
                    generation_delta=int(action == "REBASE_LAZY"),
                    chain_length=int(event == "edit"),
                    cache_state="COLD",
                    lazy_build_pending=False,
                    maintenance_source="INTEGRATION_TEST",
                    eligible_compaction=event == "eligible_compaction",
                    paid_components={},
                    transitions=level1_transitions,
                )
        states["root"] = QStop2Node(
            state_id="root",
            estimates=estimates,
            pending_requests=1,
            elapsed_seconds=0.0,
            generation_delta=0,
            chain_length=1,
            cache_state="COLD",
            lazy_build_pending=False,
            maintenance_source="INTEGRATION_TEST",
            eligible_compaction=False,
            paid_components={},
            transitions=root_transitions,
        )
        calibration = QStop2Calibration(
            calibration_id="ec19-native-test-v1",
            source="FROZEN_TEST_HISTORY_NOT_REPLAY_TRACE",
            past_only=True,
            event_probabilities={
                "query": 0.5,
                "edit": 0.4,
                "eligible_compaction": 0.1,
            },
            root_state_id="root",
            states=states,
            terminal_horizon_seconds=30.0,
        )
        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as service:
            created = service.create("native-test", "ec19-qstop2", "value=old\n", "put")
            patched = service.patch(
                "native-test",
                "ec19-qstop2",
                int(created["revision"]),
                "patch",
                "new",
                start_byte=6,
                end_byte=9,
                expected_old="old",
                expected_epoch=int(created["document_epoch"]),
            )
            execution = service.unified_policy_apply(
                "native-test",
                "ec19-qstop2",
                "ec19-qstop2-rebase",
                strategy="QSTOP2",
                estimates=estimates,
                qstop2_calibration=calibration,
                pending_requests=1,
                query_rate_per_second=0.1,
                update_rate_per_second=0.1,
                hbm_budget_bytes=1,
                dram_budget_bytes=1,
                nvme_budget_bytes=1,
            )
            self.assertEqual(execution["action_executed"], "REBASE_LAZY")
            self.assertTrue(execution["decision"]["future_trace_read"] is False)
            self.assertTrue(execution["cpu_base_published"])
            self.assertEqual(execution["source_identity"]["revision"], patched["revision"])
            self.assertGreater(
                execution["result_identity"]["generation"],
                execution["source_identity"]["generation"],
            )
            self.assertEqual(service.get("native-test", "ec19-qstop2")["content_utf8"], "value=new\n")

    def test_ec14_qrent_debt_is_durable_idempotent_and_identity_bound(self) -> None:
        """Arrived-query rent survives reopen without double charging a retry."""

        database = Path(self.temp.name) / "ec14-qrent-live.rocksdb"
        zero = CostInterval(0.0, 0.0, 0.0)
        warm = CostInterval(10.0, 10.0, 10.0)
        buy = CostInterval(100.0, 90.0, 100.0)
        estimates = {}
        for action in LIVE_ACTIONS:
            estimates[action] = LiveActionEstimate(
                action=action,
                native_valid=True,
                projection_supported=True,
                owner_fenced=True,
                context_fits=True,
                risk_upper=0.01,
                risk_method=RISK_METHOD,
                maintenance=buy if action == "REBASE_LAZY" else zero,
                warm_request=zero if action == "REBASE_LAZY" else warm,
                first_excess=zero,
                eviction_penalty=zero,
                transition_peak_hbm_bytes=0,
                transition_peak_dram_bytes=0,
                transition_peak_nvme_bytes=0,
                source="EC14_TEST_MEASURED_PROFILE",
            )

        def apply(service: NativeRevKVService, request_id: str) -> dict[str, object]:
            return service.unified_policy_apply(
                "native-test",
                "ec14-qrent",
                request_id,
                strategy="QRENT",
                estimates=estimates,
                pending_requests=1,
                query_rate_per_second=None,
                update_rate_per_second=None,
                hbm_budget_bytes=1,
                dram_budget_bytes=1,
                nvme_budget_bytes=1,
            )

        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as service:
            created = service.create("native-test", "ec14-qrent", "value=old\n", "put")
            service.patch(
                "native-test",
                "ec14-qrent",
                int(created["revision"]),
                "patch",
                "new",
                start_byte=6,
                end_byte=9,
                expected_old="old",
                expected_epoch=int(created["document_epoch"]),
            )
            first = apply(service, "query-1")
            self.assertEqual(first["action_executed"], "KEEP_ORDERED")
            self.assertEqual(first["next_rent_state"]["debt_ms"], 10.0)
            self.assertEqual(
                first["qrent_persistence"]["authority"], "ROCKSDB_DOCUMENT_CAS"
            )

        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=False,
        ) as service:
            second = apply(service, "query-2")
            self.assertEqual(second["next_rent_state"]["debt_ms"], 20.0)
            replay = apply(service, "query-2")
            self.assertTrue(replay["idempotent_replay"])
            self.assertEqual(replay["next_rent_state"]["debt_ms"], 20.0)
            current = service.inference_view("native-test", "ec14-qrent")
            service.patch(
                "native-test",
                "ec14-qrent",
                int(current["revision"]),
                "patch-2",
                "latest",
                start_byte=6,
                end_byte=9,
                expected_old="new",
                expected_epoch=int(current["document_epoch"]),
            )
            # Reusing the old request id after an ordinary Patch remains a
            # strict source-identity violation even though economic rent moved
            # forward across that Patch.
            with self.assertRaisesRegex(Exception, "reused for a different"):
                apply(service, "query-2")

            continued = apply(service, "query-3")
            self.assertEqual(continued["decision"]["debt_before_ms"], 20.0)
            self.assertEqual(continued["next_rent_state"]["debt_ms"], 30.0)
            self.assertEqual(
                continued["qrent_persistence"]["authority"],
                "ROCKSDB_DOCUMENT_CAS",
            )

            current = service.get("native-test", "ec14-qrent")
            service.compact(
                "native-test",
                "ec14-qrent",
                "rebase-generation",
                expected_revision=int(current["revision"]),
                expected_epoch=int(current["document_epoch"]),
                expected_generation=int(current["generation"]),
            )
            reset = apply(service, "query-after-generation")
            self.assertEqual(reset["decision"]["debt_before_ms"], 0.0)
            self.assertEqual(reset["next_rent_state"]["debt_ms"], 10.0)

    def test_three_factor_policy_drives_integrated_rebase_and_keep_jobs(self) -> None:
        """The service policy controls the native job's integrated switch."""

        database = Path(self.temp.name) / "policy.rocksdb"
        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as service:
            created = service.create("native-test", "policy-rebase", "abcdef", "put-r")
            revision = int(created["revision"])
            for index, replacement in enumerate("WXYZ", start=1):
                result = service.patch(
                    "native-test",
                    "policy-rebase",
                    revision,
                    f"patch-r-{index}",
                    replacement,
                    start_byte=index,
                    end_byte=index + 1,
                    expected_epoch=int(created["document_epoch"]),
                )
                revision = int(result["revision"])
                if index == 2:
                    service.store.compact(
                        tenant_id="native-test",
                        doc_id="policy-rebase",
                        integrated=False,
                    )
            rebased = service.opportunity_compact(
                "native-test", "policy-rebase", semantic_risk="UNKNOWN"
            )
            self.assertEqual(rebased["decision"]["decision"], "REBASE")
            self.assertTrue(rebased["integrated_rebase_enabled"])
            self.assertGreaterEqual(
                int(rebased["native_compaction"]["published"]), 1
            )
            rebased_view = service.inference_view("native-test", "policy-rebase")
            self.assertEqual(rebased_view["ordered_patches"], [])

            kept_created = service.create(
                "native-test", "policy-keep", "abcdef", "put-k"
            )
            service.patch(
                "native-test",
                "policy-keep",
                int(kept_created["revision"]),
                "patch-k-1",
                "Q",
                start_byte=1,
                end_byte=2,
                expected_epoch=int(kept_created["document_epoch"]),
            )
            kept = service.opportunity_compact(
                "native-test", "policy-keep", semantic_risk="LOW"
            )
            self.assertEqual(kept["decision"]["decision"], "KEEP")
            self.assertFalse(kept["integrated_rebase_enabled"])
            kept_view = service.inference_view("native-test", "policy-keep")
            self.assertEqual(len(kept_view["ordered_patches"]), 1)

    def test_opportunity_compaction_rejects_edit_after_policy_snapshot(self) -> None:
        """An edit between policy and native execution fails closed."""

        database = Path(self.temp.name) / "policy-race.rocksdb"
        with NativeRevKVService.open(
            database,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        ) as service:
            created = service.create(
                "native-test", "policy-race", "abcdef", "put-race"
            )
            revision = int(created["revision"])
            for index, replacement in enumerate("WXYZ"):
                patched = service.patch(
                    "native-test",
                    "policy-race",
                    revision,
                    f"patch-race-{index}",
                    replacement,
                    start_byte=index,
                    end_byte=index + 1,
                    expected_epoch=int(created["document_epoch"]),
                )
                revision = int(patched["revision"])

            policy_source = service.inference_view("native-test", "policy-race")
            original_compact = service.store.compact
            captured_request: dict[str, object] = {}

            def compact_after_interleaved_patch(**values: object) -> dict[str, object]:
                captured_request.update(values)
                current = service.inference_view("native-test", "policy-race")
                service.patch(
                    "native-test",
                    "policy-race",
                    int(current["revision"]),
                    "patch-race-interleaved",
                    "!",
                    start_byte=4,
                    end_byte=5,
                    expected_content_sha256=str(current["sha256"]),
                    expected_epoch=int(current["document_epoch"]),
                    expected_generation=int(current["generation"]),
                )
                return original_compact(**values)  # type: ignore[arg-type]

            service.store.compact = compact_after_interleaved_patch  # type: ignore[method-assign]
            service.trace(clear=True)
            with self.assertRaises(NativeConflict) as stale:
                service.opportunity_compact("native-test", "policy-race")
            self.assertEqual(
                stale.exception.native_code, "COMPACTION_SOURCE_CONFLICT"
            )
            self.assertEqual(
                captured_request["expected_revision"], policy_source["revision"]
            )
            self.assertEqual(
                captured_request["expected_generation"], policy_source["generation"]
            )
            after = service.inference_view("native-test", "policy-race")
            self.assertEqual(int(after["revision"]), revision + 1)
            self.assertEqual(after["generation"], policy_source["generation"])
            self.assertEqual(len(after["ordered_patches"]), 5)
            self.assertEqual(int(service.trace(clear=False)["published"]), 0)


if __name__ == "__main__":
    unittest.main()
