from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest

from revkv.native.errors import NativeBusy
from revkv.native.service import NativeRevKVService
from revkv.native.store import NativeDocumentStore


def _reconstruct(base: bytes, latest_blocks: dict[str, object]) -> bytes:
    affected = {
        str(row["block_id"]): base64.b64decode(str(row["content_base64"]))
        for row in latest_blocks["affected_blocks"]  # type: ignore[index]
    }
    output = bytearray()
    cursor = 0
    for block in latest_blocks["block_map"]:  # type: ignore[index]
        start = int(block["base_start_byte"])
        end = int(block["base_end_byte"])
        output.extend(base[cursor:start])
        output.extend(affected.get(str(block["block_id"]), base[start:end]))
        cursor = end
    output.extend(base[cursor:])
    return bytes(output)


def _apply_folded(base: bytes, folded: dict[str, object]) -> bytes:
    output = bytearray()
    cursor = 0
    for raw in folded["effective_updates"]:  # type: ignore[index]
        start = int(raw["base_start_byte"])
        end = int(raw["base_end_byte"])
        expected = base64.b64decode(str(raw["expected_base_base64"]))
        if start < cursor or base[start:end] != expected:
            raise AssertionError("Folded update does not match immutable Base")
        output.extend(base[cursor:start])
        output.extend(base64.b64decode(str(raw["current_base64"])))
        cursor = end
    output.extend(base[cursor:])
    return bytes(output)


class NativeLatestBlocksTests(unittest.TestCase):
    """Real native qualification for the bounded deterministic block grammar."""

    def setUp(self) -> None:
        library = os.environ.get("REVKV_NATIVE_LIBRARY")
        patch_sha = os.environ.get("REVKV_NATIVE_EXPECTED_PATCH_SHA256")
        if not library or not patch_sha:
            self.skipTest(
                "NOT_RUN: set REVKV_NATIVE_LIBRARY and "
                "REVKV_NATIVE_EXPECTED_PATCH_SHA256"
            )
        if not Path(library).is_absolute() or not Path(library).is_file():
            self.skipTest("NOT_RUN: native library path is not usable")
        self.library = library
        self.patch_sha = patch_sha
        self.temp = tempfile.TemporaryDirectory(prefix="rockskv-latest-blocks-")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _open(self, name: str = "documents.rocksdb") -> NativeDocumentStore:
        return NativeDocumentStore.open(
            Path(self.temp.name) / name,
            library_path=self.library,
            expected_patch_sha256=self.patch_sha,
        )

    def test_duplicate_blocks_utf8_and_repeated_updates_match_independent_oracle(
        self,
    ) -> None:
        base = "条款 A\n相同文字\n\n条款 A\n相同文字\n\n结尾🙂".encode()
        with self._open() as store:
            created = store.put_document("租户", "重复", base, "put")
            current = base
            first_start = current.find("相同文字".encode())
            first_end = first_start + len("相同文字".encode())
            first = store.patch_document(
                "租户",
                "重复",
                int(created["revision"]),
                first_start,
                first_end,
                "第一版🙂",
                "patch-first",
                expected_epoch=int(created["document_epoch"]),
            )
            current = current[:first_start] + "第一版🙂".encode() + current[first_end:]
            second_start = current.rfind("相同文字".encode())
            second_end = second_start + len("相同文字".encode())
            second = store.patch_document(
                "租户",
                "重复",
                int(first["revision"]),
                second_start,
                second_end,
                "第二版🙂",
                "patch-second",
                expected_epoch=int(created["document_epoch"]),
            )
            current = (
                current[:second_start] + "第二版🙂".encode() + current[second_end:]
            )
            bundle = store.get_projection_bundle("租户", "重复")
            latest = bundle["representations"]["LATEST_BLOCKS"]
            full = bundle["representations"]["FULL_LATEST"]

            self.assertEqual(bundle["identity"]["revision"], second["revision"])
            self.assertEqual(bundle["identity"]["generation"], 1)
            self.assertEqual(latest["status"], "SUPPORTED")
            self.assertTrue(latest["oracle"]["verified"])
            self.assertEqual(_reconstruct(base, latest), current)
            self.assertEqual(base64.b64decode(full["content_base64"]), current)
            affected = latest["affected_blocks"]
            self.assertEqual([row["ordinal"] for row in affected], [0, 1])
            self.assertEqual(len({row["block_id"] for row in affected}), 2)
            self.assertEqual(
                bundle["work_counters"]["patch_chain_replay_count"], 1
            )
            self.assertEqual(bundle["work_counters"]["patch_replay_step_count"], 2)
            self.assertEqual(bundle["work_counters"]["ordered_json_build_count"], 1)
            self.assertEqual(
                bundle["work_counters"]["ordered_patch_serialization_count"], 2
            )
            self.assertEqual(
                len(bundle["representations"]["ORDERED"]["view"]["ordered_patches"]),
                2,
            )

    def test_insert_and_complete_block_content_delete_emit_tombstone(self) -> None:
        base = b"one\n\ntwo\n\nthree"
        with self._open("insert-delete.rocksdb") as store:
            created = store.put_document("t", "d", base, "put")
            inserted = store.patch_document(
                "t",
                "d",
                1,
                3,
                3,
                b"!",
                "insert",
                expected_epoch=int(created["document_epoch"]),
            )
            after_insert = b"one!\n\ntwo\n\nthree"
            start = after_insert.index(b"two")
            store.patch_document(
                "t",
                "d",
                int(inserted["revision"]),
                start,
                start + 3,
                b"",
                "delete-block-content",
                expected_epoch=int(created["document_epoch"]),
            )
            bundle = store.get_projection_bundle("t", "d")
            view = bundle["representations"]["LATEST_BLOCKS"]
            expected = b"one!\n\n\n\nthree"
            self.assertEqual(view["status"], "SUPPORTED")
            self.assertEqual(_reconstruct(base, view), expected)
            tombstones = [row for row in view["affected_blocks"] if row["tombstone"]]
            self.assertEqual(len(tombstones), 1)
            self.assertEqual(tombstones[0]["ordinal"], 1)
            self.assertEqual(bundle["identity"]["generation"], 1)

    def test_cross_block_and_block_split_keep_latest_blocks_fallback_but_fold(
        self,
    ) -> None:
        for name, start, end, replacement, reason in (
            (
                "cross",
                1,
                7,
                b"X",
                "PATCH_TOUCHES_SEPARATOR_OR_CROSSES_BLOCK",
            ),
            ("split", 1, 2, b"x\n\ny", "PATCH_SPLITS_BLOCK"),
        ):
            with self.subTest(name=name), self._open(f"{name}.rocksdb") as store:
                base = b"abc\n\ndef"
                created = store.put_document("t", name, base, "put")
                store.patch_document(
                    "t",
                    name,
                    1,
                    start,
                    end,
                    replacement,
                    "patch",
                    expected_epoch=int(created["document_epoch"]),
                )
                bundle = store.get_projection_bundle("t", name)
                latest = store.get_latest("t", name)
                view = bundle["representations"]["LATEST_BLOCKS"]
                folded = bundle["representations"]["FOLDED_UPDATES_V2"]
                self.assertEqual(view["status"], "UNSUPPORTED")
                self.assertFalse(view["map_complete"])
                self.assertEqual(view["affected_blocks"], [])
                self.assertEqual(view["fallback"]["reason_code"], reason)
                self.assertEqual(
                    base64.b64decode(view["fallback"]["content_base64"]),
                    base64.b64decode(latest["content_base64"]),
                )
                self.assertEqual(folded["status"], "SUPPORTED", folded)
                self.assertIsNone(folded["fallback"])
                self.assertTrue(folded["oracle"]["verified"])
                self.assertEqual(
                    folded["summary"]["derivation"],
                    "PATCH_INTERVAL_MAP",
                )
                self.assertEqual(
                    folded["effective_updates"][0]["granularity"],
                    "EXACT_WITH_CONTEXT",
                )
                self.assertEqual(
                    _apply_folded(base, folded),
                    base64.b64decode(latest["content_base64"]),
                )
                self.assertEqual(
                    base64.b64decode(
                        bundle["representations"]["FULL_LATEST"]["content_base64"]
                    ),
                    base64.b64decode(latest["content_base64"]),
                )
                self.assertEqual(
                    len(
                        bundle["representations"]["ORDERED"]["view"][
                            "ordered_patches"
                        ]
                    ),
                    1,
                )

    def test_coalesced_fold_survives_successive_cross_block_edits_and_reopen(
        self,
    ) -> None:
        database = "coalesced-reopen.rocksdb"
        base = "字段: 3.2.0\n\n保留: yes\n\n删除: old🙂".encode()
        with self._open(database) as store:
            created = store.put_document("t", "d", base, "put")
            current = base
            start = current.index(b"3.2.0")
            first = store.patch_document(
                "t",
                "d",
                int(created["revision"]),
                start,
                start + len(b"3.2.0"),
                b"3.3.0",
                "overwrite",
                expected_epoch=int(created["document_epoch"]),
            )
            current = current[:start] + b"3.3.0" + current[start + len(b"3.2.0") :]
            delete_start = current.index("\n\n删除".encode())
            second = store.patch_document(
                "t",
                "d",
                int(first["revision"]),
                delete_start,
                len(current),
                b"",
                "cross-block-delete",
                expected_epoch=int(created["document_epoch"]),
            )
            current = current[:delete_start]
            bundle = store.get_projection_bundle("t", "d")
            latest_blocks = bundle["representations"]["LATEST_BLOCKS"]
            folded = bundle["representations"]["FOLDED_UPDATES_V2"]
            self.assertEqual(latest_blocks["status"], "UNSUPPORTED")
            self.assertEqual(folded["status"], "SUPPORTED")
            self.assertEqual(folded["summary"]["derivation"], "PATCH_INTERVAL_MAP")
            self.assertEqual(folded["summary"]["effective_update_count"], 2)
            self.assertFalse(folded["summary"]["whole_base_range"])
            self.assertEqual(_apply_folded(base, folded), current)
            self.assertEqual(bundle["identity"]["revision"], second["revision"])
            expected_folded = folded
        with self._open(database) as reopened:
            after = reopened.get_projection_bundle("t", "d")
            self.assertEqual(
                after["representations"]["FOLDED_UPDATES_V2"], expected_folded
            )
            self.assertEqual(
                _apply_folded(base, after["representations"]["FOLDED_UPDATES_V2"]),
                current,
            )

    def test_large_coalesced_fold_keeps_complete_current_line_prefix(self) -> None:
        """A wide coalesced span must not expose ``accelerator`` without ``torch``."""

        middle = ("unchanged diagnostic material " * 120).encode()
        base = (
            b"Before initializing, avoid torch.cuda.set_device.\n\n"
            + middle
            + b"\n\nCurrent backend: OLD.\n"
        )
        start = base.index(b"cuda")
        end = base.index(b"OLD") + len(b"OLD")
        replacement = base[start:end].replace(
            b"cuda.set_device", b"accelerator.set_device_index", 1
        ).replace(b"OLD", b"NEW", 1)
        current = base[:start] + replacement + base[end:]
        with self._open("large-coalesced-context.rocksdb") as store:
            created = store.put_document("t", "d", base, "put")
            store.patch_document(
                "t",
                "d",
                int(created["revision"]),
                start,
                end,
                replacement,
                "wide-cross-block-update",
                expected_epoch=int(created["document_epoch"]),
            )
            folded = store.get_projection_bundle("t", "d")["representations"][
                "FOLDED_UPDATES_V2"
            ]
            self.assertEqual(folded["status"], "SUPPORTED", folded)
            self.assertEqual(folded["summary"]["derivation"], "PATCH_INTERVAL_MAP")
            update = folded["effective_updates"][0]
            self.assertEqual(update["granularity"], "EXACT_FRAGMENT")
            context = base64.b64decode(update["context_before_base64"])
            self.assertTrue(context.endswith(b"torch."), context)
            current_region = context + base64.b64decode(update["current_base64"])
            self.assertIn(b"torch.accelerator.set_device_index", current_region)
            self.assertEqual(_apply_folded(base, folded), current)

    def test_reopen_preserves_block_identity_and_bundle_read_is_non_mutating(
        self,
    ) -> None:
        database = "reopen.rocksdb"
        with self._open(database) as store:
            created = store.put_document("t", "d", b"aa\n\nbb", "put")
            patched = store.patch_document(
                "t", "d", 1, 0, 2, b"AA", "patch", expected_epoch=1
            )
            before = store.get_projection_bundle("t", "d")
            ids = [
                row["block_id"]
                for row in before["representations"]["LATEST_BLOCKS"]["block_map"]
            ]
            self.assertEqual(before["identity"]["generation"], created["generation"])
            self.assertEqual(before["identity"]["revision"], patched["revision"])
        with self._open(database) as reopened:
            after = reopened.get_projection_bundle("t", "d")
            self.assertEqual(after["identity"], before["identity"])
            self.assertEqual(
                [
                    row["block_id"]
                    for row in after["representations"]["LATEST_BLOCKS"][
                        "block_map"
                    ]
                ],
                ids,
            )

    def test_concurrent_patch_exposes_only_complete_revision_bundles(self) -> None:
        with self._open("concurrent.rocksdb") as store:
            created = store.put_document("t", "d", b"old\n\nstable", "put")
            barrier = threading.Barrier(2)
            observed: list[dict[str, object]] = []

            def reader() -> None:
                barrier.wait()
                for _ in range(30):
                    observed.append(store.get_projection_bundle("t", "d"))

            thread = threading.Thread(target=reader)
            thread.start()
            barrier.wait()
            for _ in range(100):
                try:
                    patched = store.patch_document(
                        "t", "d", 1, 0, 3, b"new", "patch", expected_epoch=1
                    )
                    break
                except NativeBusy:
                    time.sleep(0.001)
            else:  # pragma: no cover - bounded failure is asserted below
                self.fail("projection read pin did not drain")
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())
            expected = {
                1: hashlib.sha256(b"old\n\nstable").hexdigest(),
                int(patched["revision"]): hashlib.sha256(b"new\n\nstable").hexdigest(),
            }
            self.assertTrue(observed)
            for bundle in observed:
                identity = bundle["identity"]  # type: ignore[index]
                revision = int(identity["revision"])
                self.assertIn(revision, expected)
                self.assertEqual(identity["sha256"], expected[revision])
                self.assertEqual(identity["generation"], created["generation"])

    def test_trace_proves_one_decode_and_one_replay_per_bundle(self) -> None:
        with self._open("counters.rocksdb") as store:
            store.put_document("t", "d", b"abc", "put")
            store.patch_document("t", "d", 1, 0, 1, b"A", "p1", expected_epoch=1)
            store.patch_document("t", "d", 2, 1, 2, b"B", "p2", expected_epoch=1)
            before = store.trace(clear=False)
            response = store.get_projection_bundle("t", "d")
            after = store.trace(clear=False)
            self.assertEqual(
                after["projection_bundle_calls"]
                - before["projection_bundle_calls"],
                1,
            )
            self.assertEqual(
                after["projection_bundle_state_decodes"]
                - before["projection_bundle_state_decodes"],
                1,
            )
            self.assertEqual(
                after["projection_bundle_patch_chain_replays"]
                - before["projection_bundle_patch_chain_replays"],
                1,
            )
            self.assertEqual(
                after["projection_bundle_patch_steps"]
                - before["projection_bundle_patch_steps"],
                2,
            )
            self.assertEqual(
                after["dbimpl_read_calls"] - before["dbimpl_read_calls"], 1
            )
            self.assertEqual(
                after["projection_ordered_json_builds"]
                - before["projection_ordered_json_builds"],
                1,
            )
            self.assertEqual(
                after["projection_ordered_patch_serializations"]
                - before["projection_ordered_patch_serializations"],
                2,
            )
            counters = response["work_counters"]
            self.assertEqual(counters["state_decode_count"], 1)
            self.assertEqual(counters["patch_chain_replay_count"], 1)
            self.assertEqual(counters["patch_replay_step_count"], 2)
            self.assertEqual(counters["ordered_json_build_count"], 1)
            self.assertEqual(counters["ordered_patch_serialization_count"], 2)
            for field in ("state_decode_ns", "replay_ns", "overlay_ns"):
                self.assertIsInstance(counters[field], int)
                self.assertGreaterEqual(counters[field], 0)

    def test_direct_reads_decode_once_and_only_ordered_views_serialize(self) -> None:
        with self._open("direct-read-counters.rocksdb") as store:
            store.put_document("t", "d", b"abc", "put")
            store.patch_document("t", "d", 1, 0, 1, b"A", "p1", expected_epoch=1)
            store.patch_document("t", "d", 2, 1, 2, b"B", "p2", expected_epoch=1)

            before = store.trace(clear=False)
            metadata = store.get_policy_metadata("t", "d")
            after = store.trace(clear=False)
            self.assertEqual(metadata["revision"], 3)
            self.assertEqual(metadata["base_revision"], 1)
            self.assertEqual(metadata["hunk_count"], 2)
            self.assertEqual(metadata["logical_revision_count"], 2)
            self.assertNotIn("base_content_base64", metadata)
            self.assertNotIn("ordered_patches", metadata)
            self.assertEqual(
                after["dbimpl_read_calls"] - before["dbimpl_read_calls"], 1
            )
            self.assertEqual(
                after["projection_ordered_json_builds"]
                - before["projection_ordered_json_builds"],
                0,
            )
            self.assertEqual(
                after["projection_bundle_patch_chain_replays"]
                - before["projection_bundle_patch_chain_replays"],
                0,
            )

            before = after
            latest = store.get_latest("t", "d")
            after = store.trace(clear=False)
            self.assertEqual(base64.b64decode(latest["content_base64"]), b"ABc")
            self.assertEqual(
                after["dbimpl_read_calls"] - before["dbimpl_read_calls"], 1
            )
            # GetLatest/Materialize performs validation and replay only.  It
            # must not extract removed substrings or Base64/JSON serialize the
            # ordered Patch payload.
            self.assertEqual(
                after["projection_ordered_json_builds"]
                - before["projection_ordered_json_builds"],
                0,
            )
            self.assertEqual(
                after["projection_ordered_patch_serializations"]
                - before["projection_ordered_patch_serializations"],
                0,
            )

            before = after
            view = store.get_inference_view("t", "d")
            after = store.trace(clear=False)
            self.assertEqual(len(view["ordered_patches"]), 2)
            self.assertEqual(
                after["dbimpl_read_calls"] - before["dbimpl_read_calls"], 1
            )
            self.assertEqual(
                after["projection_ordered_json_builds"]
                - before["projection_ordered_json_builds"],
                1,
            )
            self.assertEqual(
                after["projection_ordered_patch_serializations"]
                - before["projection_ordered_patch_serializations"],
                2,
            )

            before = after
            lease = store.begin_inference("t", "d")
            after = store.trace(clear=False)
            try:
                self.assertEqual(len(lease["view"]["ordered_patches"]), 2)
                self.assertEqual(
                    after["dbimpl_read_calls"] - before["dbimpl_read_calls"], 1
                )
                self.assertEqual(
                    after["projection_ordered_json_builds"]
                    - before["projection_ordered_json_builds"],
                    1,
                )
                self.assertEqual(
                    after["projection_ordered_patch_serializations"]
                    - before["projection_ordered_patch_serializations"],
                    2,
                )
            finally:
                store.end_inference(int(lease["lease_id"]))

    def test_product_get_uses_one_projection_bundle_snapshot(self) -> None:
        store = self._open("product-get-single-pass.rocksdb")
        service = NativeRevKVService(store)
        try:
            service.create("t", "d", "abc", "put")
            service.patch(
                "t",
                "d",
                1,
                "p1",
                "A",
                start_byte=0,
                end_byte=1,
                expected_epoch=1,
            )
            before = store.trace(clear=False)
            latest = service.get("t", "d")
            after = store.trace(clear=False)
            self.assertEqual(latest["content_utf8"], "Abc")
            self.assertEqual(latest["active_update_count"], 1)
            self.assertEqual(
                after["projection_bundle_calls"]
                - before["projection_bundle_calls"],
                1,
            )
            self.assertEqual(
                after["projection_bundle_state_decodes"]
                - before["projection_bundle_state_decodes"],
                1,
            )
            self.assertEqual(
                after["projection_bundle_patch_chain_replays"]
                - before["projection_bundle_patch_chain_replays"],
                1,
            )
        finally:
            service.close()


if __name__ == "__main__":
    unittest.main()
