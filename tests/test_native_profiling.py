from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from revkv.native.owners import OwnerLedger
from revkv.native.profiling import (
    PROFILE_MODE_BOUNDED_ASYNC,
    PROFILE_MODE_LEGACY_SYNC,
    StructuredProfiler,
    profiled,
)
from revkv.native.service import NativeRevKVService
from revkv.native.tasks import CacheTaskIdentity


class _ProfiledTarget:
    def __init__(self, profiler: StructuredProfiler) -> None:
        self.profiler = profiler

    @profiled("outer")
    def outer(self) -> int:
        with self.profiler.span("inner", {"endpoint": "/status"}):
            return 7

    @profiled("mutation")
    def mutation(self, value: int, request_id: str) -> int:
        return value


class NativeProfilingTests(unittest.TestCase):
    def test_disabled_profiler_does_not_create_a_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "disabled.jsonl"
            target = _ProfiledTarget(StructuredProfiler())
            self.assertEqual(target.outer(), 7)
            self.assertFalse(path.exists())

    def test_nested_spans_share_request_and_record_parent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            target = _ProfiledTarget(StructuredProfiler(path))
            self.assertEqual(target.outer(), 7)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual({row["name"] for row in rows}, {"outer", "inner"})
            self.assertEqual(len({row["request_id"] for row in rows}), 1)
            outer = next(row for row in rows if row["name"] == "outer")
            inner = next(row for row in rows if row["name"] == "inner")
            self.assertEqual(inner["parent_span_id"], outer["span_id"])
            self.assertEqual(inner["attributes"]["endpoint"], "/status")
            self.assertEqual(outer["status"], "OK")
            self.assertEqual(outer["process_boot_id"], inner["process_boot_id"])
            self.assertEqual(
                outer["time_domain"],
                f"process-monotonic:{outer['process_boot_id']}",
            )
            self.assertGreaterEqual(outer["thread_cpu_duration_ns"], 0)
            self.assertGreaterEqual(outer["thread_cpu_duration_ms"], 0.0)
            self.assertGreaterEqual(outer["wall_minus_thread_cpu_ms"], 0.0)
            self.assertLessEqual(
                outer["thread_cpu_duration_ns"], outer["duration_ns"] * 2
            )
            self.assertIsInstance(outer["thread_native_id"], int)
            self.assertEqual(outer["thread_name"], "MainThread")

    def test_external_request_and_trace_links_are_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            profiler = StructuredProfiler(path)
            target = _ProfiledTarget(profiler)
            with profiler.bind_request(
                "source-request-7",
                links=("daser-request-9", "connector-child-11"),
            ):
                self.assertEqual(target.outer(), 7)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual({row["request_id"] for row in rows}, {"source-request-7"})
            self.assertEqual(
                {tuple(row["trace_links"]) for row in rows},
                {("daser-request-9", "connector-child-11")},
            )

    def test_external_request_binding_rejects_ambiguous_identity(self) -> None:
        profiler = StructuredProfiler()
        with self.assertRaises(ValueError):
            with profiler.bind_request(""):
                pass
        with self.assertRaises(ValueError):
            with profiler.bind_request("source", links=("",)):
                pass

    def test_profiled_method_uses_business_request_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            target = _ProfiledTarget(StructuredProfiler(path))
            self.assertEqual(target.mutation(3, request_id="mutation-request-3"), 3)
            row = json.loads(path.read_text().strip())
            self.assertEqual(row["request_id"], "mutation-request-3")

    def test_slow_profiler_emission_is_diagnostic_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            profiler = StructuredProfiler(path, slow_emit_threshold_ms=0.0)
            with profiler.span("measured"):
                pass
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            span = next(row for row in rows if row.get("name") == "measured")
            diagnostic = next(
                row
                for row in rows
                if row.get("schema") == "rockskv.native.profile-emission.v1"
            )
            self.assertEqual(diagnostic["source_span_id"], span["span_id"])
            self.assertGreaterEqual(diagnostic["emit_total_ms"], 0.0)
            self.assertGreaterEqual(diagnostic["emit_lock_wait_ms"], 0.0)
            self.assertGreaterEqual(diagnostic["emit_write_ms"], 0.0)

    def test_owner_handoff_records_post_acquire_gap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            ledger = OwnerLedger(
                Path(directory) / "owners.json",
                profiler=StructuredProfiler(path, slow_emit_threshold_ms=None),
            )
            ledger.observe(
                CacheTaskIdentity("owner", 1, 1, "sig"),
                tenant_id="tenant",
                doc_id="doc",
                representation="DELTA",
                revision=1,
                content_sha256="a" * 64,
            )
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            handoff = next(
                row
                for row in rows
                if row.get("name") == "owner_ledger.post_acquire_handoff"
            )
            mutation = next(
                row for row in rows if row.get("name") == "owner_ledger.mutate"
            )
            self.assertGreaterEqual(
                handoff["attributes"]["lock_acquire_to_handoff_wall_ms"], 0.0
            )
            self.assertGreaterEqual(
                mutation["attributes"]["lock_acquire_to_mutate_entry_wall_ms"],
                handoff["attributes"]["lock_acquire_to_handoff_wall_ms"],
            )

    def test_bounded_async_preserves_identity_and_closes_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "async.jsonl"
            profiler = StructuredProfiler(
                path, mode=PROFILE_MODE_BOUNDED_ASYNC, queue_capacity=16
            )
            target = _ProfiledTarget(profiler)
            with profiler.bind_request("async-request", links=("remote-1",)):
                self.assertEqual(target.outer(), 7)
            close = profiler.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            spans = [row for row in rows if row.get("name") in {"outer", "inner"}]
            self.assertEqual(len(spans), 2)
            self.assertEqual({row["profile_sink_mode"] for row in spans}, {"bounded_async"})
            self.assertEqual({row["request_id"] for row in spans}, {"async-request"})
            outer = next(row for row in spans if row["name"] == "outer")
            inner = next(row for row in spans if row["name"] == "inner")
            self.assertEqual(inner["parent_span_id"], outer["span_id"])
            self.assertEqual(close["qualification"], "COMPLETE")
            self.assertEqual(close["counters"]["produced_spans"], 2)
            self.assertEqual(close["counters"]["written_spans"], 2)
            self.assertTrue(Path(f"{path}.status.json").exists())
            self.assertTrue(profiler.close()["idempotent"])

    def test_async_slow_sink_does_not_block_owner_lock_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sink_entered = threading.Event()
            release_sink = threading.Event()

            def slow_sink(_: bytes) -> None:
                sink_entered.set()
                release_sink.wait(timeout=2.0)

            profiler = StructuredProfiler(
                Path(directory) / "slow.jsonl",
                mode=PROFILE_MODE_BOUNDED_ASYNC,
                queue_capacity=32,
                sink_write=slow_sink,
                slow_emit_threshold_ms=None,
            )
            ledger = OwnerLedger(
                Path(directory) / "owners.json", profiler=profiler
            )
            started = time.perf_counter()
            ledger.observe(
                CacheTaskIdentity("owner", 1, 1, "sig"),
                tenant_id="tenant",
                doc_id="doc",
                representation="DELTA",
                revision=1,
                content_sha256="a" * 64,
            )
            business_ms = (time.perf_counter() - started) * 1000.0
            self.assertTrue(sink_entered.wait(timeout=1.0))
            self.assertLess(business_ms, 250.0)
            release_sink.set()
            close = profiler.close(timeout_seconds=3.0)
            self.assertEqual(close["qualification"], "COMPLETE")
            self.assertGreater(close["counters"]["worker_write_wall_ns"], 0)

    def test_legacy_slow_sink_remains_explicit_blocking_control(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            def slow_sink(_: bytes) -> None:
                time.sleep(0.05)

            profiler = StructuredProfiler(
                Path(directory) / "legacy.jsonl",
                mode=PROFILE_MODE_LEGACY_SYNC,
                sink_write=slow_sink,
                slow_emit_threshold_ms=None,
            )
            started = time.perf_counter()
            with profiler.span("legacy"):
                pass
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.assertGreaterEqual(elapsed_ms, 45.0)
            self.assertEqual(profiler.close()["qualification"], "COMPLETE")

    def test_queue_overflow_is_fail_open_and_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sink_entered = threading.Event()
            release_sink = threading.Event()

            def blocked_sink(_: bytes) -> None:
                sink_entered.set()
                release_sink.wait(timeout=2.0)

            profiler = StructuredProfiler(
                Path(directory) / "overflow.jsonl",
                mode=PROFILE_MODE_BOUNDED_ASYNC,
                queue_capacity=1,
                sink_write=blocked_sink,
                slow_emit_threshold_ms=None,
            )
            with profiler.span("first"):
                pass
            self.assertTrue(sink_entered.wait(timeout=1.0))
            for index in range(20):
                with profiler.span("overflow", {"index": index}):
                    pass
            status = profiler.status()
            self.assertGreater(status["counters"]["dropped_queue_full"], 0)
            self.assertEqual(status["qualification"], "TRACE_INCOMPLETE")
            release_sink.set()
            close = profiler.close(timeout_seconds=3.0)
            self.assertEqual(close["qualification"], "TRACE_INCOMPLETE")
            self.assertGreater(close["counters"]["dropped_queue_full"], 0)

    def test_async_file_error_does_not_fail_business(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            def broken_sink(_: bytes) -> None:
                raise OSError("injected sink failure")

            profiler = StructuredProfiler(
                Path(directory) / "broken.jsonl",
                mode=PROFILE_MODE_BOUNDED_ASYNC,
                sink_write=broken_sink,
                slow_emit_threshold_ms=None,
            )
            with profiler.span("business-still-succeeds"):
                value = 9
            self.assertEqual(value, 9)
            close = profiler.close()
            self.assertEqual(close["qualification"], "TRACE_INCOMPLETE")
            self.assertEqual(close["counters"]["sink_errors"], 1)
            self.assertEqual(close["last_error"]["kind"], "SINK_WRITE")

    def test_worker_crash_is_visible_and_never_falls_back_inline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            crashed = threading.Event()

            def crashing_sink(_: bytes) -> None:
                crashed.set()
                raise KeyboardInterrupt("injected worker crash")

            profiler = StructuredProfiler(
                Path(directory) / "crash.jsonl",
                mode=PROFILE_MODE_BOUNDED_ASYNC,
                queue_capacity=4,
                sink_write=crashing_sink,
            )
            with profiler.span("crash-worker"):
                pass
            self.assertTrue(crashed.wait(timeout=1.0))
            for _ in range(100):
                if not profiler.status()["worker_alive"]:
                    break
                time.sleep(0.005)
            with profiler.span("after-crash"):
                pass
            close = profiler.close(timeout_seconds=0.1)
            self.assertEqual(close["qualification"], "TRACE_INCOMPLETE")
            self.assertEqual(close["counters"]["worker_exceptions"], 1)
            self.assertGreaterEqual(
                close["counters"]["dropped_worker_unavailable"], 1
            )

    def test_serialization_error_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profiler = StructuredProfiler(
                Path(directory) / "nan.jsonl",
                mode=PROFILE_MODE_BOUNDED_ASYNC,
            )
            with profiler.span("nan", {"value": float("nan")}):
                pass
            close = profiler.close()
            self.assertEqual(close["qualification"], "TRACE_INCOMPLETE")
            self.assertEqual(close["counters"]["serialization_errors"], 1)

    def test_concurrent_writers_produce_valid_json_lines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "concurrent.jsonl"
            profiler = StructuredProfiler(
                path, mode=PROFILE_MODE_BOUNDED_ASYNC, queue_capacity=256
            )

            def produce(worker: int) -> None:
                with profiler.bind_request(f"worker-{worker}"):
                    for index in range(20):
                        with profiler.span("concurrent", {"index": index}):
                            pass

            threads = [threading.Thread(target=produce, args=(index,)) for index in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            close = profiler.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 80)
            self.assertEqual(close["qualification"], "COMPLETE")
            self.assertEqual(len({row["span_id"] for row in rows}), 80)

    @unittest.skipUnless(hasattr(os, "fork"), "requires POSIX fork")
    def test_forked_child_disables_inherited_profiler_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            profiler = StructuredProfiler(
                Path(directory) / "fork.jsonl",
                mode=PROFILE_MODE_BOUNDED_ASYNC,
            )
            read_fd, write_fd = os.pipe()
            child = os.fork()
            if child == 0:  # pragma: no cover - asserted through pipe payload
                try:
                    os.close(read_fd)
                    with profiler.span("child-span"):
                        pass
                    payload = json.dumps(profiler.status()).encode("utf-8")
                    os.write(write_fd, payload)
                finally:
                    os.close(write_fd)
                    os._exit(0)
            os.close(write_fd)
            payload = os.read(read_fd, 65536)
            os.close(read_fd)
            _, status = os.waitpid(child, 0)
            self.assertEqual(status, 0)
            child_status = json.loads(payload)
            self.assertTrue(child_status["forked_child_disabled"])
            self.assertEqual(
                child_status["qualification"], "TRACE_INCOMPLETE"
            )
            self.assertEqual(profiler.close()["qualification"], "COMPLETE")

    def test_service_open_failure_closes_owned_async_profiler(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "failed-open.jsonl"
            with self.assertRaises(Exception):
                NativeRevKVService.open(
                    Path(directory) / "db",
                    library_path=Path(directory) / "missing-native.so",
                    expected_patch_sha256="a" * 64,
                    profile_trace_path=trace,
                )
            status_path = Path(f"{trace}.status.json")
            self.assertTrue(status_path.exists())
            status = json.loads(status_path.read_text())
            self.assertEqual(status["mode"], "bounded_async")
            self.assertTrue(status["worker_joined"])


if __name__ == "__main__":
    unittest.main()
