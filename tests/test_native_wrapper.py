from __future__ import annotations

import base64
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from revkv.native.abi import (
    BUILD_IDENTITY_SCHEMA,
    ENGINE_NAME,
    NativeABI,
    NativeBuildExpectation,
    ROCKSDB_UPSTREAM_SHA,
    RevKVNativeBuffer,
)
from revkv.native.errors import (
    NativeABIMismatch,
    NativeConflict,
    NativeLibraryUnavailable,
    NativeProtocolError,
    NativeStoreClosed,
    NativeUnsupported,
)
from revkv.native.service import NativeRevKVService
from revkv.native.store import NativeDocumentStore
from revkv.native.policy import RebasePolicyConfig, ThreeFactorRebasePolicy


PATCH_SHA = "a" * 64


class FakeFunction:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


class FakeNativeLibrary:
    """In-memory C-ABI double; it never implements document semantics."""

    OPERATIONS = (
        "put",
        "patch",
        "patch_multi",
        "mutation_replay",
        "get_latest",
        "get_inference_view",
        "get_policy_metadata",
        "get_projection_bundle",
        "begin_inference",
        "end_inference",
        "rebase",
        "delete",
        "compact",
        "snapshot",
        "trace",
        "ledger_apply",
        "ledger_snapshot",
    )

    def __init__(self, *, identity=None, missing_symbol: str | None = None):
        self.identity = identity or {
            "schema": BUILD_IDENTITY_SCHEMA,
            "abi_version": 1,
            "engine": ENGINE_NAME,
            "upstream_sha": ROCKSDB_UPSTREAM_SHA,
            "patch_sha256": PATCH_SHA,
            "native_authority": True,
            "python_fallback": False,
            "build_id": "fake-only-not-native-evidence",
        }
        self.requests: list[tuple[str, dict]] = []
        self.allocations: dict[int, object] = {}
        self.free_count = 0
        self.next_error: dict[str, tuple[int, object]] = {}
        self.next_raw: dict[str, tuple[int, bytes]] = {}
        self.ledger_sequence = 0
        self.ledger_owners: dict[str, str] = {}
        self.ledger_outbox: dict[str, str] = {}
        self.revkv_native_buffer_free = FakeFunction(self._free)
        self.revkv_native_build_identity = FakeFunction(self._build_identity)
        self.revkv_native_open = FakeFunction(self._open)
        self.revkv_native_close = FakeFunction(self._close)
        for operation in self.OPERATIONS:
            setattr(
                self,
                f"revkv_native_{operation}",
                FakeFunction(self._operation(operation)),
            )
        if missing_symbol is not None:
            delattr(self, f"revkv_native_{missing_symbol}")

    @staticmethod
    def _input(pointer, length) -> dict:
        encoded = ctypes.string_at(pointer, int(length))
        return json.loads(encoded.decode("utf-8"))

    def _write_raw(self, pointer, encoded: bytes) -> None:
        allocation = ctypes.create_string_buffer(encoded)
        address = ctypes.addressof(allocation)
        self.allocations[address] = allocation
        output = ctypes.cast(pointer, ctypes.POINTER(RevKVNativeBuffer)).contents
        output.data = ctypes.cast(allocation, ctypes.POINTER(ctypes.c_uint8))
        output.len = len(encoded)

    def _write(self, pointer, value: object) -> None:
        self._write_raw(
            pointer,
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8"),
        )

    def _free(self, pointer) -> None:
        output = ctypes.cast(pointer, ctypes.POINTER(RevKVNativeBuffer)).contents
        address = ctypes.cast(output.data, ctypes.c_void_p).value
        if address is not None:
            self.allocations.pop(address, None)
        output.data = ctypes.POINTER(ctypes.c_uint8)()
        output.len = 0
        self.free_count += 1

    def _build_identity(self, output) -> int:
        self._write(output, self.identity)
        return 0

    def _open(self, pointer, length, handle, output) -> int:
        request = self._input(pointer, length)
        self.requests.append(("open", request))
        ctypes.cast(handle, ctypes.POINTER(ctypes.c_void_p)).contents.value = 0xC0FFEE
        self._write(
            output,
            {
                "schema": "revkv.native.open-result.v1",
                "opened": True,
                "database_id": "fake-native-database-id",
            },
        )
        return 0

    def _close(self, handle, output) -> int:
        handle_value = handle.value if isinstance(handle, ctypes.c_void_p) else handle
        self.requests.append(("close", {"handle": int(handle_value or 0)}))
        self._write(output, {"closed": True, "idempotent": False})
        return 0

    def _operation(self, operation: str):
        def callback(handle, pointer, length, output) -> int:
            request = self._input(pointer, length)
            self.requests.append((operation, request))
            if operation in self.next_raw:
                status, raw = self.next_raw.pop(operation)
                self._write_raw(output, raw)
                return status
            if operation in self.next_error:
                status, value = self.next_error.pop(operation)
                self._write(output, value)
                return status
            if operation == "mutation_replay":
                value = {"found": False}
            elif operation == "get_latest":
                value = {
                    "tenant_id": request["tenant_id"],
                    "doc_id": request["doc_id"],
                    "document_epoch": 1,
                    "revision": 2,
                    "generation": 1,
                    "content_base64": base64.b64encode("A🙂B".encode()).decode(),
                    "sha256": "b" * 64,
                    "size_bytes": len("A🙂B".encode()),
                }
            elif operation == "get_policy_metadata":
                value = {
                    "tenant_id": request["tenant_id"],
                    "doc_id": request["doc_id"],
                    "document_epoch": 1,
                    "revision": 2,
                    "base_revision": 1,
                    "generation": 1,
                    "sha256": "b" * 64,
                    "hunk_count": 1,
                    "logical_revision_count": 1,
                }
            elif operation in {"get_inference_view", "begin_inference"}:
                value = {
                    "tenant_id": request["tenant_id"],
                    "doc_id": request["doc_id"],
                    "document_epoch": 1,
                    "revision": 2,
                    "generation": 1,
                    "sha256": "b" * 64,
                    "base_content_base64": base64.b64encode(b"base").decode(),
                    "ordered_patches": [],
                }
                if operation == "begin_inference":
                    value = {"lease_id": 1, "view": value}
            elif operation == "get_projection_bundle":
                identity = {
                    "tenant_id": request["tenant_id"],
                    "doc_id": request["doc_id"],
                    "document_epoch": 1,
                    "base_revision": 1,
                    "revision": 2,
                    "generation": 1,
                    "sha256": "b" * 64,
                }
                value = {
                    "schema": "rockskv.native.projection-bundle.v1",
                    "identity": identity,
                    "representations": {
                        "ORDERED": {
                            "representation_kind": "ORDERED",
                            "renderer_version": "rockskv.ordered.v1",
                            "view": {**identity, "ordered_patches": []},
                        },
                        "LATEST_BLOCKS": {
                            "representation_kind": "LATEST_BLOCKS",
                            "renderer_version": "rockskv.latest-blocks.v1",
                            "status": "SUPPORTED",
                            "affected_blocks": [],
                            "block_map": [],
                            "fallback": None,
                        },
                        "FOLDED_UPDATES_V2": {
                            "representation_kind": "FOLDED_UPDATES_V2",
                            "renderer_version": "rockskv.folded-updates.v6",
                            "status": "SUPPORTED",
                            "history_semantics": "CURRENT_EFFECTIVE_ONLY",
                            "effective_updates": [],
                            "oracle": {"verified": True},
                            "fallback": None,
                        },
                        "FULL_LATEST": {
                            "representation_kind": "FULL_LATEST",
                            "renderer_version": "rockskv.full-latest.v1",
                            "content_base64": base64.b64encode(b"latest").decode(),
                        },
                    },
                    "work_counters": {
                        "state_decode_count": 1,
                        "patch_chain_replay_count": 1,
                        "patch_replay_step_count": 0,
                    },
                }
            elif operation == "end_inference":
                value = {
                    "lease_id": request["lease_id"],
                    "released": True,
                }
            elif operation == "ledger_apply":
                if request["expected_sequence"] != self.ledger_sequence:
                    self._write(
                        output,
                        {
                            "code": "OWNER_LEDGER_SEQUENCE_CONFLICT",
                            "message": "stale fake ledger sequence",
                            "details": {"sequence": self.ledger_sequence},
                        },
                    )
                    return 2
                destination = (
                    self.ledger_owners
                    if request["kind"] == "owner"
                    else self.ledger_outbox
                )
                destination[request["record_id"]] = request["record_json"]
                self.ledger_sequence += 1
                value = {"sequence": self.ledger_sequence}
            elif operation == "ledger_snapshot":
                value = {
                    "schema": "revkv.native.owner-ledger.v2",
                    "authority": "ROCKSDB_COLUMN_FAMILY",
                    "column_family": "revkv_owner_ledger_v2",
                    "sequence": self.ledger_sequence,
                    "owners": [
                        {"record_id": record_id, "record_json": record_json}
                        for record_id, record_json in sorted(
                            self.ledger_owners.items()
                        )
                    ],
                    "outbox": [
                        {"record_id": record_id, "record_json": record_json}
                        for record_id, record_json in sorted(
                            self.ledger_outbox.items()
                        )
                    ],
                }
            else:
                value = {
                    "operation": operation,
                    "tenant_id": request.get("tenant_id"),
                    "doc_id": request.get("doc_id"),
                    "document_epoch": 1,
                    "revision": 2,
                    "generation": 1,
                    "sha256": "b" * 64,
                    "idempotent_replay": False,
                }
            self._write(output, value)
            return 0

        return callback


class NativeWrapperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="revkv-native-wrapper-")
        self.root = Path(self.temp.name)
        self.library_path = self.root / "librevkv_document.so"
        self.library_path.write_bytes(b"fake-test-placeholder")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def load(self, fake: FakeNativeLibrary | None = None) -> tuple[NativeABI, FakeNativeLibrary]:
        library = fake or FakeNativeLibrary()
        abi = NativeABI.load(
            self.library_path,
            expectation=NativeBuildExpectation(PATCH_SHA),
            cdll_factory=lambda _path, **_kwargs: library,
        )
        return abi, library

    def open_store(self, fake: FakeNativeLibrary | None = None):
        library = fake or FakeNativeLibrary()
        store = NativeDocumentStore.open(
            self.root / "documents.rocksdb",
            library_path=self.library_path,
            expected_patch_sha256=PATCH_SHA,
            cdll_factory=lambda _path, **_kwargs: library,
        )
        return store, library

    def test_absolute_existing_library_and_exact_identity_are_mandatory(self) -> None:
        with self.assertRaises(NativeLibraryUnavailable):
            NativeABI.load(
                "librevkv_document.so",
                expectation=NativeBuildExpectation(PATCH_SHA),
            )
        with self.assertRaises(NativeLibraryUnavailable):
            NativeABI.load(
                self.root / "missing.so",
                expectation=NativeBuildExpectation(PATCH_SHA),
            )
        bad = FakeNativeLibrary(identity={
            **FakeNativeLibrary().identity,
            "python_fallback": True,
        })
        with self.assertRaises(NativeABIMismatch):
            self.load(bad)
        with self.assertRaises(NativeABIMismatch):
            self.load(FakeNativeLibrary(missing_symbol="patch"))
        numeric_boolean = FakeNativeLibrary(identity={
            **FakeNativeLibrary().identity,
            "native_authority": 1,
        })
        with self.assertRaises(NativeABIMismatch):
            self.load(numeric_boolean)

    def test_store_marshals_binary_as_base64_and_never_reconstructs(self) -> None:
        store, fake = self.open_store()
        try:
            result = store.put_document("tenant", "文档", "A🙂", "put-1")
            self.assertEqual(result["operation"], "put")
            operation, request = fake.requests[-1]
            self.assertEqual(operation, "put")
            self.assertEqual(request["schema"], "revkv.native.request.v1")
            self.assertEqual(
                base64.b64decode(request["content_base64"]), "A🙂".encode()
            )
            store.put_document("tenant", "binary", b"\xff\x00", "put-binary")
            _, binary_put = fake.requests[-1]
            self.assertEqual(
                base64.b64decode(binary_put["content_base64"]), b"\xff\x00"
            )
            store.patch_document(
                "tenant",
                "文档",
                1,
                1,
                5,
                "X",
                "patch-1",
                expected_old="🙂",
                expected_content_sha256="c" * 64,
                expected_epoch=1,
                expected_generation=1,
            )
            _, patch = fake.requests[-1]
            self.assertEqual(base64.b64decode(patch["replacement_base64"]), b"X")
            self.assertEqual(
                base64.b64decode(patch["expected_old_base64"]), "🙂".encode()
            )
            self.assertEqual(patch["expected_revision"], 1)
            self.assertEqual(store.get_latest("tenant", "文档")["revision"], 2)
            self.assertEqual(
                store.get_inference_view("tenant", "文档")["generation"], 1
            )
            bundle = store.get_projection_bundle("tenant", "文档")
            self.assertEqual(
                bundle["schema"], "rockskv.native.projection-bundle.v1"
            )
            self.assertEqual(
                store.get_read_view("tenant", "文档", "LATEST_BLOCKS")[
                    "status"
                ],
                "SUPPORTED",
            )
            with self.assertRaises(TypeError):
                store.get_read_view("tenant", "文档", "latest")
            lease = store.begin_inference("tenant", "文档")
            self.assertEqual(lease["lease_id"], 1)
            self.assertEqual(lease["view"]["revision"], 2)
            self.assertTrue(store.end_inference(lease["lease_id"])["released"])
            store.rebase_document(
                "tenant", "文档", "rebase-1", expected_epoch=1, expected_revision=2
            )
            store.delete_document(
                "tenant", "文档", "delete-1", expected_epoch=1, expected_revision=2
            )
            store.compact(tenant_id="tenant", doc_id="文档")
            _, compact = fake.requests[-1]
            self.assertFalse(compact["integrated"])
            store.compact(
                tenant_id="tenant",
                doc_id="文档",
                integrated=True,
                expected_revision=2,
                expected_epoch=1,
                expected_generation=1,
                expected_content_sha256="c" * 64,
            )
            _, integrated = fake.requests[-1]
            self.assertTrue(integrated["integrated"])
            self.assertEqual(integrated["expected_revision"], 2)
            self.assertEqual(integrated["expected_epoch"], 1)
            self.assertEqual(integrated["expected_generation"], 1)
            self.assertEqual(integrated["expected_content_sha256"], "c" * 64)
            with self.assertRaises(TypeError):
                store.compact(integrated=True)
            store.snapshot(tenant_id="tenant", doc_id="文档")
            store.trace(clear=False)
        finally:
            self.assertFalse(store.close()["idempotent"])
        self.assertTrue(store.closed)
        self.assertTrue(store.close()["idempotent"])
        with self.assertRaises(NativeStoreClosed):
            store.get_latest("tenant", "文档")
        self.assertEqual(fake.allocations, {})

    def test_native_status_maps_to_typed_error_and_always_frees_buffer(self) -> None:
        store, fake = self.open_store()
        try:
            baseline = fake.free_count
            fake.next_error["patch"] = (
                2,
                {
                    "code": "REVISION_CONFLICT",
                    "message": "stale revision",
                    "details": {"current_revision": 2},
                },
            )
            with self.assertRaises(NativeConflict) as caught:
                store.patch_document(
                    "t", "d", 1, 0, 0, "x", "request", expected_epoch=1
                )
            self.assertEqual(caught.exception.code, "REVISION_CONFLICT")
            self.assertEqual(caught.exception.status, 2)
            self.assertEqual(fake.free_count, baseline + 1)

            fake.next_raw["trace"] = (0, b"{")
            with self.assertRaises(NativeProtocolError):
                store.trace()
            self.assertEqual(fake.free_count, baseline + 2)

            fake.next_error["trace"] = (
                99,
                {"code": "UNKNOWN", "message": "bad status", "details": {}},
            )
            with self.assertRaises(NativeProtocolError):
                store.trace()
            self.assertEqual(fake.free_count, baseline + 3)

            fake.next_raw["trace"] = (0, b'{"z":1,"a":2}')
            with self.assertRaises(NativeProtocolError):
                store.trace()
            self.assertEqual(fake.free_count, baseline + 4)
            self.assertEqual(fake.allocations, {})
        finally:
            store.close()

    def test_close_waits_for_active_native_call_and_fences_new_admission(self) -> None:
        store, fake = self.open_store()
        entered = threading.Event()
        release = threading.Event()
        operation = store._abi._operations["get_latest"]

        def blocked_get(*args: object) -> int:
            entered.set()
            if not release.wait(timeout=2.0):
                raise AssertionError("test did not release the active native call")
            return operation(*args)

        store._abi._operations["get_latest"] = FakeFunction(blocked_get)
        call_result: list[dict[str, object]] = []
        call_error: list[BaseException] = []
        close_result: list[dict[str, object]] = []

        def invoke() -> None:
            try:
                call_result.append(store.get_latest("tenant", "doc"))
            except BaseException as exc:  # retained for bounded assertion
                call_error.append(exc)

        caller = threading.Thread(target=invoke)
        caller.start()
        self.assertTrue(entered.wait(timeout=1.0))
        closer = threading.Thread(target=lambda: close_result.append(store.close()))
        closer.start()
        with store._lifecycle_condition:
            self.assertTrue(
                store._lifecycle_condition.wait_for(
                    lambda: store._closing, timeout=1.0
                )
            )
        with self.assertRaises(NativeStoreClosed):
            store.get_latest("tenant", "late")
        self.assertFalse(any(name == "close" for name, _ in fake.requests))

        release.set()
        caller.join(timeout=2.0)
        closer.join(timeout=2.0)
        self.assertFalse(caller.is_alive())
        self.assertFalse(closer.is_alive())
        self.assertEqual(call_error, [])
        self.assertEqual(call_result[0]["revision"], 2)
        self.assertEqual(close_result, [{"closed": True, "idempotent": False}])
        self.assertEqual([name for name, _ in fake.requests][-2:], ["get_latest", "close"])

    def test_close_protocol_failure_still_consumes_native_handle(self) -> None:
        store, _fake = self.open_store()

        def consuming_close(_handle: ctypes.c_void_p) -> dict[str, object]:
            raise NativeProtocolError("malformed response after native close")

        store._abi.close_handle = consuming_close  # type: ignore[method-assign]
        with self.assertRaisesRegex(NativeProtocolError, "malformed response"):
            store.close()
        self.assertTrue(store.closed)
        self.assertEqual(store.close(), {"closed": True, "idempotent": True})

    def test_service_is_explicitly_native_and_only_marshals_byte_range(self) -> None:
        store, fake = self.open_store()
        service = NativeRevKVService(store)
        try:
            health = service.health()
            self.assertEqual(health["storage"], "MODIFIED_ROCKSDB_NATIVE")
            self.assertFalse(health["python_document_authority"])
            self.assertFalse(health["legacy_fallback"])
            service.patch(
                "t",
                "d",
                2,
                "patch-char",
                "X",
                start_byte=1,
                end_byte=5,
                expected_old="🙂",
                expected_epoch=1,
            )
            operation, request = fake.requests[-1]
            self.assertEqual(operation, "patch")
            self.assertEqual((request["start_byte"], request["end_byte"]), (1, 5))
            self.assertEqual(service.snapshot("t", "d")["operation"], "snapshot")
            self.assertEqual(service.trace()["operation"], "trace")
            with self.assertRaises(NativeUnsupported):
                service.get("t", "d", revision=1)
        finally:
            service.close()

    def test_product_patch_projects_policy_into_native_merge_operand(self) -> None:
        store, fake = self.open_store()
        service = NativeRevKVService(
            store,
            natural_compaction_on_patch=True,
            policy=ThreeFactorRebasePolicy(
                RebasePolicyConfig(
                    soft_patch_count=1,
                    hard_patch_count=12,
                    hard_patch_bytes=64 * 1024,
                    hard_read_cost_us=5_000,
                )
            ),
        )
        try:
            result = service.patch(
                "t",
                "d",
                2,
                "patch-natural",
                "X",
                start_byte=1,
                end_byte=2,
                expected_epoch=1,
            )
            patch_requests = [
                request for operation, request in fake.requests if operation == "patch"
            ]
            self.assertEqual(len(patch_requests), 1)
            self.assertTrue(
                patch_requests[0]["arm_natural_rebase_after_patch"]
            )
            self.assertTrue(result["natural_rebase_armed"])
            decision = result["natural_compaction_policy"]
            self.assertEqual(decision["decision"], "REBASE")
            self.assertEqual(
                decision["projection"],
                {
                    "patch_count_delta": 1,
                    "patch_bytes_delta": 2,
                    "source_is_pre_mutation": True,
                    "remote_status_lookup_allowed": False,
                },
            )
        finally:
            service.close()

    def test_editor_epoch_fences_delete_recreate_aba_and_reaches_patch(self) -> None:
        store, fake = self.open_store()
        service = NativeRevKVService(store)
        values = {
            "tenant_id": "tenant",
            "doc_id": "doc",
            "expected_revision": 2,
            "expected_content_sha256": "b" * 64,
            "expected_generation": 1,
            "proposed_text": "A🙂C",
            "semantic_risk": "HIGH",
        }
        try:
            with self.assertRaises(NativeConflict):
                service.preview_document_edit(**values, expected_epoch=2)
            self.assertFalse(
                any(name in {"patch", "patch_multi"} for name, _ in fake.requests)
            )

            preview = service.preview_document_edit(**values, expected_epoch=1)
            self.assertEqual(preview["expected_epoch"], 1)
            self.assertEqual(preview["expected_generation"], 1)
            saved = service.save_document(
                request_id="save-epoch-fenced",
                **values,
                expected_epoch=1,
            )
            self.assertFalse(saved["idempotent_replay"])
            patch_request = next(
                request for name, request in fake.requests if name == "patch_multi"
            )
            self.assertEqual(patch_request["expected_epoch"], 1)
            self.assertEqual(patch_request["expected_generation"], 1)
        finally:
            service.close()

    def test_import_path_does_not_probe_or_import_rocksdict(self) -> None:
        script = r'''
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == "rocksdict" or name.startswith("rocksdict."):
        raise AssertionError("native package attempted legacy import")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
import revkv.native
print("NATIVE_IMPORT_OK")
'''
        root = Path(__file__).resolve().parents[1]
        environment = dict(__import__("os").environ)
        environment["PYTHONPATH"] = str(root / "src")
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "NATIVE_IMPORT_OK")


if __name__ == "__main__":
    unittest.main()
