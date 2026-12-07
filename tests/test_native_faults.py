"""Real native fault, concurrency, snapshot, and restart qualification.

These tests intentionally exercise ``librevkv_document.so`` rather than a
Python double.  A missing library is reported as NOT_RUN/SKIP, never PASS.

Snapshot characterization: ABI v1 exposes a one-shot ``snapshot`` operation.
The native engine acquires a RocksDB snapshot, reads the requested state, and
releases it before returning (``released=true``).  There is no snapshot handle
or revision-read operation with which Python could retain and later reread an
old version.  The test below therefore proves the observable boundary without
claiming long-lived snapshot semantics that the API cannot express.

Fault characterization: rejected native mutations verify that neither logical
state nor representation identity is partially published.  A test-only native
hook also terminates an owned subprocess after the natural compaction Manifest
install but before the publication outbox acknowledgement.  Reopen must recover
that durable envelope exactly once.  This is process-crash evidence, not a
claim about power-loss durability of the host storage stack.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from revkv.native.errors import NativeConflict
from revkv.native.store import NativeDocumentStore


def _content(result: dict[str, object]) -> bytes:
    return base64.b64decode(str(result["content_base64"]), validate=True)


def _logical_identity(result: dict[str, object]) -> tuple[object, ...]:
    return (
        result["document_epoch"],
        result["revision"],
        result["generation"],
        result["sha256"],
        result["content_base64"],
    )


def _compaction_identity(value: dict[str, object]) -> dict[str, object]:
    return {
        "expected_revision": int(value["revision"]),
        "expected_epoch": int(value["document_epoch"]),
        "expected_generation": int(value["generation"]),
        "expected_content_sha256": str(value["sha256"]),
    }


class NativeFaultConcurrencyTests(unittest.TestCase):
    """Native-only N2 qualification with explicit unsupported boundaries."""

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
            self.skipTest("NOT_RUN: REVKV_NATIVE_LIBRARY is not an existing absolute file")
        self.library = path
        self.patch_sha = patch_sha
        self.temp = tempfile.TemporaryDirectory(prefix="revkv-native-faults-")

    def tearDown(self) -> None:
        temporary = getattr(self, "temp", None)
        if temporary is not None:
            temporary.cleanup()

    def open_store(self, name: str, *, create_if_missing: bool = True) -> NativeDocumentStore:
        return NativeDocumentStore.open(
            Path(self.temp.name) / name,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
            create_if_missing=create_if_missing,
        )

    def test_concurrent_expected_revision_allows_exactly_one_winner(self) -> None:
        """Two native Merge attempts at the same revision are serialized CAS."""
        with self.open_store("concurrent.rocksdb") as store:
            created = store.put_document("tenant", "doc", "abcdef", "put")
            barrier = threading.Barrier(2)

            def patch(replacement: str, request_id: str) -> tuple[str, object]:
                barrier.wait(timeout=5)
                try:
                    result = store.patch_document(
                        "tenant",
                        "doc",
                        int(created["revision"]),
                        1,
                        2,
                        replacement,
                        request_id,
                        expected_old="b",
                        expected_content_sha256=str(created["sha256"]),
                        expected_epoch=int(created["document_epoch"]),
                        expected_generation=int(created["generation"]),
                    )
                except NativeConflict as exc:
                    return "conflict", exc
                return "success", result

            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(patch, "X", "concurrent-x"),
                    executor.submit(patch, "Y", "concurrent-y"),
                ]
                outcomes = [future.result(timeout=10) for future in futures]

            self.assertEqual(
                sorted(outcome[0] for outcome in outcomes),
                ["conflict", "success"],
            )
            conflict = next(value for kind, value in outcomes if kind == "conflict")
            self.assertEqual(conflict.native_code, "PATCH_CONFLICT")
            latest = store.get_latest("tenant", "doc")
            self.assertEqual(latest["revision"], int(created["revision"]) + 1)
            self.assertIn(_content(latest), (b"aXcdef", b"aYcdef"))
            view = store.get_inference_view("tenant", "doc")
            self.assertEqual(len(view["ordered_patches"]), 1)

    def test_compact_read_and_ledger_lock_order_has_bounded_completion(self) -> None:
        """Compact publication cannot invert write and representation locks."""

        database = Path(self.temp.name) / "compact-read-ledger-lock-order.rocksdb"
        child = r'''
import json
import os
import sys
import threading
import time
from pathlib import Path

from revkv.native.store import NativeDocumentStore

database, library, patch_sha = sys.argv[1:]
os.environ["REVKV_NATIVE_TEST_ONLY_PAUSE_AFTER_COMPACT_GATE_UNLOCK"] = "1"
errors = []
results = {}

with NativeDocumentStore.open(
    Path(database),
    library_path=Path(library),
    expected_patch_sha256=patch_sha,
) as store:
    created = store.put_document("tenant", "doc", "abcdef", "put")
    first = store.patch_document(
        "tenant", "doc", int(created["revision"]), 1, 2, "X", "patch-1",
        expected_epoch=int(created["document_epoch"]),
    )
    store.compact(tenant_id="tenant", doc_id="doc")
    store.patch_document(
        "tenant", "doc", int(first["revision"]), 3, 4, "Y", "patch-2",
        expected_epoch=int(first["document_epoch"]),
    )
    view = store.get_inference_view("tenant", "doc")

    def capture(name, function):
        try:
            results[name] = function()
        except BaseException as exc:
            errors.append(f"{name}:{type(exc).__name__}:{exc}")

    compact = threading.Thread(
        target=capture,
        args=(
            "compact",
            lambda: store.compact(
                tenant_id="tenant",
                doc_id="doc",
                integrated=True,
                expected_revision=int(view["revision"]),
                expected_epoch=int(view["document_epoch"]),
                expected_generation=int(view["generation"]),
                expected_content_sha256=str(view["sha256"]),
            ),
        ),
        daemon=True,
    )
    compact.start()
    deadline = time.monotonic() + 5.0
    while not any(
        event.get("event") == "NATURAL_REBASE_ARMED"
        for event in store.trace(clear=False)["events"]
    ):
        if time.monotonic() >= deadline:
            raise SystemExit("compact did not enter the controlled lock window")
        time.sleep(0.005)

    readers = [
        threading.Thread(
            target=capture,
            args=("latest", lambda: store.get_latest("tenant", "doc")),
            daemon=True,
        ),
        threading.Thread(
            target=capture,
            args=("view", lambda: store.get_inference_view("tenant", "doc")),
            daemon=True,
        ),
        threading.Thread(
            target=capture,
            args=("ledger", store.ledger_snapshot),
            daemon=True,
        ),
    ]
    for thread in readers:
        thread.start()
    all_threads = [compact, *readers]
    for thread in all_threads:
        thread.join(timeout=6.0)
    alive = [thread.name for thread in all_threads if thread.is_alive()]
    if alive:
        print(json.dumps({"alive": alive, "errors": errors}, sort_keys=True))
        raise SystemExit(73)
    if errors:
        print(json.dumps({"errors": errors}, sort_keys=True))
        raise SystemExit(74)
    if int(results["compact"]["published"]) != 1:
        print(json.dumps(results["compact"], sort_keys=True))
        raise SystemExit(75)
    if int(results["latest"]["generation"]) != 2:
        raise SystemExit(76)
    if int(results["view"]["generation"]) != 2:
        raise SystemExit(77)
    natural = [
        json.loads(str(item["record_json"]))
        for item in results["ledger"]["outbox"]
        if json.loads(str(item["record_json"])).get("operation")
        == "natural_rebase"
    ]
    if len(natural) != 1:
        print(json.dumps({"natural": natural}, sort_keys=True))
        raise SystemExit(78)
'''
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                child,
                str(database),
                str(self.library),
                self.patch_sha,
            ],
            env=dict(os.environ),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout={completed.stdout!r} stderr={completed.stderr!r}",
        )

    def test_rejected_mutations_publish_no_partial_state(self) -> None:
        """Native conflicts leave both latest bytes and Base+Patch identity intact."""
        with self.open_store("failed-mutations.rocksdb") as store:
            created = store.put_document("tenant", "doc", "A🙂B", "put")
            before = store.get_latest("tenant", "doc")
            before_view = store.get_inference_view("tenant", "doc")

            # Bytes 2..4 split the four-byte UTF-8 encoding of the emoji.
            with self.assertRaises(NativeConflict) as invalid_boundary:
                store.patch_document(
                    "tenant",
                    "doc",
                    int(created["revision"]),
                    2,
                    4,
                    "X",
                    "bad-utf8",
                    expected_epoch=int(created["document_epoch"]),
                )
            self.assertEqual(invalid_boundary.exception.native_code, "PATCH_CONFLICT")
            self.assertEqual(
                _logical_identity(store.get_latest("tenant", "doc")),
                _logical_identity(before),
            )
            self.assertEqual(store.get_inference_view("tenant", "doc"), before_view)

            with self.assertRaises(NativeConflict) as stale_rebase:
                store.rebase_document(
                    "tenant",
                    "doc",
                    "stale-rebase",
                    expected_revision=int(created["revision"]),
                    expected_epoch=int(created["document_epoch"]),
                    expected_generation=int(created["generation"]) + 1,
                    expected_content_sha256=str(created["sha256"]),
                )
            self.assertEqual(stale_rebase.exception.native_code, "REBASE_SOURCE_CONFLICT")
            self.assertEqual(
                _logical_identity(store.get_latest("tenant", "doc")),
                _logical_identity(before),
            )
            self.assertEqual(store.get_inference_view("tenant", "doc"), before_view)

            trace = store.trace(clear=False)
            self.assertEqual(int(trace["db_merge_calls"]), 0)
            self.assertEqual(int(trace["cpu_rebases"]), 0)

    def test_one_shot_snapshot_boundary_compaction_and_reopen(self) -> None:
        """Observe snapshot revisions, native rebase publication, and durability."""
        database_name = "snapshot-reopen.rocksdb"
        with self.open_store(database_name) as store:
            created = store.put_document("tenant", "doc", "abcdef", "put")
            old_snapshot = store.snapshot(tenant_id="tenant", doc_id="doc")
            self.assertTrue(old_snapshot["released"])
            self.assertEqual(old_snapshot["state"]["revision"], created["revision"])

            first = store.patch_document(
                "tenant",
                "doc",
                int(created["revision"]),
                1,
                2,
                "X",
                "patch-1",
                expected_epoch=int(created["document_epoch"]),
            )
            new_snapshot = store.snapshot(tenant_id="tenant", doc_id="doc")
            self.assertTrue(new_snapshot["released"])
            self.assertEqual(new_snapshot["state"]["revision"], first["revision"])
            self.assertEqual(old_snapshot["state"]["revision"], created["revision"])

            # A physical-only rewrite has no persisted policy intent and must
            # KEEP the one-patch representation.  The next policy-authorized
            # call uses regular Flush/L0 picking for the semantic publication.
            kept = store.compact(
                tenant_id="tenant",
                doc_id="doc",
            )
            self.assertGreaterEqual(int(kept["jobs_seen"]), 1)
            self.assertFalse(kept["integrated"])
            self.assertEqual(int(kept["published"]), 0)
            kept_view = store.get_inference_view("tenant", "doc")
            self.assertEqual(len(kept_view["ordered_patches"]), 1)

            second = store.patch_document(
                "tenant",
                "doc",
                int(first["revision"]),
                3,
                4,
                "Y",
                "patch-2",
                expected_epoch=int(first["document_epoch"]),
            )
            before_compaction = store.get_latest("tenant", "doc")
            compacted = store.compact(
                tenant_id="tenant",
                doc_id="doc",
                integrated=True,
                **_compaction_identity(
                    store.get_inference_view("tenant", "doc")
                ),
            )
            self.assertGreaterEqual(int(compacted["published"]), 1)
            after_compaction = store.get_latest("tenant", "doc")
            self.assertEqual(after_compaction["revision"], second["revision"])
            self.assertEqual(after_compaction["sha256"], before_compaction["sha256"])
            self.assertEqual(_content(after_compaction), b"aXcYef")
            self.assertEqual(
                int(after_compaction["generation"]),
                int(before_compaction["generation"]) + 1,
            )
            view = store.get_inference_view("tenant", "doc")
            self.assertEqual(view["ordered_patches"], [])
            self.assertEqual(view["base_revision"], after_compaction["revision"])
            durable_identity = _logical_identity(after_compaction)

        with self.open_store(database_name, create_if_missing=False) as reopened:
            durable = reopened.get_latest("tenant", "doc")
            self.assertEqual(_logical_identity(durable), durable_identity)
            self.assertEqual(_content(durable), b"aXcYef")
            durable_view = reopened.get_inference_view("tenant", "doc")
            self.assertEqual(durable_view["ordered_patches"], [])
            self.assertEqual(durable_view["base_revision"], durable["revision"])

    def test_crash_after_natural_install_recovers_publication_outbox_once(self) -> None:
        """Manifest-installed Base survives and open repairs its outbox exactly once."""
        self._natural_crash(
            "REVKV_NATIVE_TEST_ONLY_CRASH_AFTER_NATURAL_INSTALL", 86,
            startup_recovers=True,
        )

    def test_crash_after_ack_before_workset_erase_preserves_one_outbox(self) -> None:
        with self.open_store("point-capability") as store:
            if not store.supports_ledger_get:
                self.skipTest("point Ledger library required")
        self._natural_crash(
            "REVKV_NATIVE_TEST_ONLY_CRASH_AFTER_PUBLICATION_ACK", 88,
            startup_recovers=False,
        )

    def _natural_crash(self, flag: str, exit_code: int, *, startup_recovers: bool) -> None:
        database = Path(self.temp.name) / "crash-after-install.rocksdb"
        child = r'''
import sys
from pathlib import Path

from revkv.native.store import NativeDocumentStore

database, library, patch_sha = sys.argv[1:]
with NativeDocumentStore.open(
    Path(database),
    library_path=Path(library),
    expected_patch_sha256=patch_sha,
) as store:
    created = store.put_document("tenant", "doc", "abcdef", "put")
    first = store.patch_document(
        "tenant", "doc", int(created["revision"]), 1, 2, "X", "patch-1",
        expected_epoch=int(created["document_epoch"]),
    )
    store.patch_document(
        "tenant", "doc", int(first["revision"]), 3, 4, "Y", "patch-2",
        expected_epoch=int(first["document_epoch"]),
    )
    view = store.get_inference_view("tenant", "doc")
    store.compact(
        tenant_id="tenant",
        doc_id="doc",
        integrated=True,
        expected_revision=int(view["revision"]),
        expected_epoch=int(view["document_epoch"]),
        expected_generation=int(view["generation"]),
        expected_content_sha256=str(view["sha256"]),
    )
raise SystemExit(91)
'''
        environment = dict(os.environ)
        environment[flag] = "1"
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                child,
                str(database),
                str(self.library),
                self.patch_sha,
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            exit_code,
            msg=f"stdout={completed.stdout!r} stderr={completed.stderr!r}",
        )

        def assert_recovered_once() -> tuple[tuple[object, ...], list[str]]:
            with self.open_store(
                "crash-after-install.rocksdb", create_if_missing=False
            ) as reopened:
                latest = reopened.get_latest("tenant", "doc")
                self.assertEqual(_content(latest), b"aXcYef")
                self.assertEqual(latest["revision"], 3)
                self.assertEqual(latest["generation"], 2)
                view = reopened.get_inference_view("tenant", "doc")
                self.assertEqual(view["ordered_patches"], [])
                self.assertFalse(
                    view["maintenance"]["rebase_publication_pending"]
                )
                outbox = [
                    json.loads(str(item["record_json"]))
                    for item in reopened.ledger_snapshot()["outbox"]
                ]
                natural = [
                    item
                    for item in outbox
                    if item.get("operation") == "natural_rebase"
                ]
                self.assertEqual(len(natural), 1)
                self.assertEqual(natural[0]["source"]["generation"], 1)
                self.assertEqual(natural[0]["target"]["generation"], 2)
                events = [
                    str(event.get("event"))
                    for event in reopened.trace(clear=False)["events"]
                ]
                return _logical_identity(latest), events

        first_identity, first_events = assert_recovered_once()
        self.assertEqual("PUBLICATION_OUTBOX_RECOVERED" in first_events, startup_recovers)
        second_identity, second_events = assert_recovered_once()
        self.assertEqual(second_identity, first_identity)
        self.assertNotIn("PUBLICATION_OUTBOX_RECOVERED", second_events)


if __name__ == "__main__":
    unittest.main()
