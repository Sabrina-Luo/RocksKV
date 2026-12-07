"""Bounded, opt-in structured profiling for the native product path.

Trace data is diagnostic evidence only. It never participates in document,
owner, or cache decisions. Product services use ``bounded_async`` so JSON
serialization and file I/O do not run in a lock-holding business thread.
``legacy_sync`` remains available only for controlled historical comparisons.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import json
import os
import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ParamSpec, TypeVar


_P = ParamSpec("_P")
_R = TypeVar("_R")
PROFILE_MODE_DISABLED = "disabled"
PROFILE_MODE_LEGACY_SYNC = "legacy_sync"
PROFILE_MODE_BOUNDED_ASYNC = "bounded_async"
_PROFILE_MODES = {
    PROFILE_MODE_DISABLED,
    PROFILE_MODE_LEGACY_SYNC,
    PROFILE_MODE_BOUNDED_ASYNC,
}
_CURRENT_SPAN: contextvars.ContextVar[tuple[str, str] | None] = (
    contextvars.ContextVar("revkv_profile_current_span", default=None)
)
_PROCESS_BOOT_ID = uuid.uuid4().hex


@dataclass(frozen=True)
class _TraceBinding:
    request_id: str
    links: tuple[str, ...]


@dataclass(frozen=True)
class _FlushCommand:
    completed: threading.Event


@dataclass(frozen=True)
class _StopCommand:
    pass


_TRACE_BINDING: contextvars.ContextVar[_TraceBinding | None] = (
    contextvars.ContextVar("revkv_profile_trace_binding", default=None)
)


def _safe_attributes(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Take a bounded, immutable-by-convention snapshot of trace metadata."""

    if value is None:
        return {}
    safe: dict[str, Any] = {}
    for key, item in value.items():
        name = str(key)[:96]
        if item is None or isinstance(item, (bool, int, float)):
            safe[name] = item
        elif isinstance(item, str):
            safe[name] = item[:512]
        elif isinstance(item, (list, tuple)) and len(item) <= 32:
            safe[name] = [
                entry
                if entry is None or isinstance(entry, (bool, int, float))
                else str(entry)[:128]
                for entry in item
            ]
        else:
            safe[name] = str(item)[:512]
    return safe


class StructuredProfiler:
    """Structured JSONL recorder with explicit disabled/sync/async modes.

    ``bounded_async`` uses ``put_nowait`` on a fixed-capacity queue. A full
    queue or failed worker drops trace evidence with explicit counters; it
    never falls back to serializing or writing in the producer. ``sink_write``
    is a test/diagnostic injection point and is invoked only by the sink thread
    in async mode.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        mode: str = PROFILE_MODE_LEGACY_SYNC,
        queue_capacity: int = 4096,
        slow_emit_threshold_ms: float | None = 50.0,
        sink_write: Callable[[bytes], None] | None = None,
    ) -> None:
        if mode not in _PROFILE_MODES:
            raise ValueError(f"unsupported profiler mode: {mode}")
        if isinstance(queue_capacity, bool) or not isinstance(queue_capacity, int):
            raise TypeError("queue_capacity must be an integer")
        if queue_capacity < 1:
            raise ValueError("queue_capacity must be positive")
        if slow_emit_threshold_ms is not None:
            if (
                isinstance(slow_emit_threshold_ms, bool)
                or not isinstance(slow_emit_threshold_ms, (int, float))
                or slow_emit_threshold_ms < 0
            ):
                raise ValueError(
                    "slow_emit_threshold_ms must be nonnegative or None"
                )
            self._slow_emit_threshold_ns = int(slow_emit_threshold_ms * 1_000_000)
        else:
            self._slow_emit_threshold_ns = None

        self.path = None if path is None else Path(path).resolve(strict=False)
        self.requested_mode = mode
        self.mode = (
            PROFILE_MODE_DISABLED
            if self.path is None or mode == PROFILE_MODE_DISABLED
            else mode
        )
        self.queue_capacity = queue_capacity
        self._sink_write = sink_write
        self._write_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._queue: queue.Queue[dict[str, Any] | _FlushCommand | _StopCommand] | None = None
        self._worker: threading.Thread | None = None
        self._accepting = self.mode != PROFILE_MODE_DISABLED
        self._closed = self.mode == PROFILE_MODE_DISABLED
        self._creator_pid = os.getpid()
        self._forked_child = False
        self._close_result: dict[str, Any] | None = None
        self._counters: dict[str, int] = {
            "produced_spans": 0,
            "enqueued_spans": 0,
            "written_spans": 0,
            "written_diagnostics": 0,
            "dropped_queue_full": 0,
            "dropped_after_close": 0,
            "dropped_worker_unavailable": 0,
            "serialization_errors": 0,
            "sink_errors": 0,
            "worker_exceptions": 0,
            "bytes_written": 0,
            "queue_high_watermark": 0,
            "producer_enqueue_wall_ns": 0,
            "producer_enqueue_thread_cpu_ns": 0,
            "worker_serialize_wall_ns": 0,
            "worker_serialize_thread_cpu_ns": 0,
            "worker_write_wall_ns": 0,
            "worker_write_thread_cpu_ns": 0,
            "flush_attempts": 0,
            "flush_timeouts": 0,
            "close_attempts": 0,
        }
        self._last_error: dict[str, Any] | None = None
        self._last_written_sequence = 0

        if self.path is not None and self.mode != PROFILE_MODE_DISABLED:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.mode == PROFILE_MODE_BOUNDED_ASYNC:
            self._queue = queue.Queue(maxsize=queue_capacity)
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="rockskv-profile-sink",
                daemon=True,
            )
            self._worker.start()
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._after_fork_child)

    @property
    def enabled(self) -> bool:
        return self.mode != PROFILE_MODE_DISABLED and not self._forked_child

    def _after_fork_child(self) -> None:
        # A worker and its locks cannot be inherited safely. Profiling fails
        # open in the child and explicitly reports that its trace is incomplete.
        self._creator_pid = os.getpid()
        self._stats_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._queue = None
        self._worker = None
        self._accepting = False
        self._closed = True
        self._forked_child = True
        self._close_result = None
        self._last_error = {
            "kind": "FORKED_CHILD_PROFILER_DISABLED",
            "type": None,
            "message": "inherited profiler is disabled after fork",
        }

    def _record_error(self, kind: str, error: BaseException) -> None:
        with self._stats_lock:
            self._last_error = {
                "kind": kind,
                "type": type(error).__name__,
                "message": str(error)[:512],
            }

    @contextmanager
    def bind_request(
        self,
        request_id: str,
        *,
        links: tuple[str, ...] | list[str] = (),
    ) -> Iterator[None]:
        normalized_request_id = str(request_id).strip()
        if not normalized_request_id or len(normalized_request_id) > 256:
            raise ValueError("request_id must contain 1..256 characters")
        normalized_links = tuple(str(link).strip() for link in links)
        if len(normalized_links) > 32 or any(
            not link or len(link) > 256 for link in normalized_links
        ):
            raise ValueError("links must contain at most 32 non-empty identifiers")
        token = _TRACE_BINDING.set(
            _TraceBinding(normalized_request_id, normalized_links)
        )
        try:
            yield
        finally:
            _TRACE_BINDING.reset(token)

    @contextmanager
    def span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        parent = _CURRENT_SPAN.get()
        binding = _TRACE_BINDING.get()
        request_id = (
            parent[0]
            if parent is not None
            else binding.request_id
            if binding is not None
            else uuid.uuid4().hex
        )
        parent_span_id = parent[1] if parent is not None else None
        span_id = uuid.uuid4().hex[:16]
        started_wall_ns = time.time_ns()
        started_ns = time.perf_counter_ns()
        started_thread_cpu_ns = time.thread_time_ns()
        token = _CURRENT_SPAN.set((request_id, span_id))
        error: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            error = exc
            raise
        finally:
            thread_cpu_duration_ns = time.thread_time_ns() - started_thread_cpu_ns
            duration_ns = time.perf_counter_ns() - started_ns
            _CURRENT_SPAN.reset(token)
            with self._stats_lock:
                self._counters["produced_spans"] += 1
                sequence = self._counters["produced_spans"]
            event = {
                "schema": "rockskv.native.profile-span.v1",
                "profile_sink_schema": "rockskv.native.profile-sink.v2",
                "profile_sink_mode": self.mode,
                "trace_sequence": sequence,
                "request_id": request_id,
                "span_id": span_id,
                "parent_span_id": parent_span_id,
                "name": str(name),
                "start_unix_ns": started_wall_ns,
                "duration_ns": duration_ns,
                "duration_ms": duration_ns / 1_000_000,
                "thread_cpu_duration_ns": thread_cpu_duration_ns,
                "thread_cpu_duration_ms": thread_cpu_duration_ns / 1_000_000,
                "wall_minus_thread_cpu_ms": max(
                    0, duration_ns - thread_cpu_duration_ns
                )
                / 1_000_000,
                "status": "ERROR" if error is not None else "OK",
                "error_type": None if error is None else type(error).__name__,
                "pid": os.getpid(),
                "thread_id": threading.get_ident(),
                "thread_native_id": threading.get_native_id(),
                "thread_name": threading.current_thread().name,
                "process_boot_id": _PROCESS_BOOT_ID,
                "time_domain": f"process-monotonic:{_PROCESS_BOOT_ID}",
                "trace_links": [] if binding is None else list(binding.links),
                "attributes": _safe_attributes(attributes),
            }
            if self.mode == PROFILE_MODE_LEGACY_SYNC:
                self._emit_sync(event)
            else:
                self._enqueue(event)

    @staticmethod
    def _encode(event: Mapping[str, Any]) -> bytes:
        return (
            json.dumps(
                event,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

    def _write_bytes(self, encoded: bytes) -> None:
        if self._sink_write is not None:
            self._sink_write(encoded)
            return
        assert self.path is not None
        with self.path.open("ab") as stream:
            stream.write(encoded)

    def _emit_sync(self, event: dict[str, Any]) -> None:
        encoded = self._encode(event)
        emit_started_ns = time.perf_counter_ns()
        emit_started_cpu_ns = time.thread_time_ns()
        try:
            with self._write_lock:
                lock_acquired_ns = time.perf_counter_ns()
                self._write_bytes(encoded)
                write_finished_ns = time.perf_counter_ns()
                with self._stats_lock:
                    self._counters["written_spans"] += 1
                    self._counters["bytes_written"] += len(encoded)
                    self._last_written_sequence = int(event["trace_sequence"])
                emit_total_ns = write_finished_ns - emit_started_ns
                if (
                    self._slow_emit_threshold_ns is not None
                    and emit_total_ns >= self._slow_emit_threshold_ns
                ):
                    diagnostic = {
                        "schema": "rockskv.native.profile-emission.v1",
                        "request_id": event["request_id"],
                        "source_span_id": event["span_id"],
                        "source_span_name": event["name"],
                        "profile_sink_mode": self.mode,
                        "emit_lock_wait_ns": lock_acquired_ns - emit_started_ns,
                        "emit_lock_wait_ms": (lock_acquired_ns - emit_started_ns)
                        / 1_000_000,
                        "emit_write_ns": write_finished_ns - lock_acquired_ns,
                        "emit_write_ms": (write_finished_ns - lock_acquired_ns)
                        / 1_000_000,
                        "emit_total_ns": emit_total_ns,
                        "emit_total_ms": emit_total_ns / 1_000_000,
                        "emit_thread_cpu_ns": time.thread_time_ns()
                        - emit_started_cpu_ns,
                        "emit_thread_cpu_ms": (
                            time.thread_time_ns() - emit_started_cpu_ns
                        )
                        / 1_000_000,
                        "pid": os.getpid(),
                        "thread_id": threading.get_ident(),
                        "thread_native_id": threading.get_native_id(),
                        "thread_name": threading.current_thread().name,
                        "process_boot_id": _PROCESS_BOOT_ID,
                        "time_domain": f"process-monotonic:{_PROCESS_BOOT_ID}",
                    }
                    diagnostic_encoded = self._encode(diagnostic)
                    self._write_bytes(diagnostic_encoded)
                    with self._stats_lock:
                        self._counters["written_diagnostics"] += 1
                        self._counters["bytes_written"] += len(diagnostic_encoded)
        except BaseException as exc:
            with self._stats_lock:
                self._counters["sink_errors"] += 1
            self._record_error("LEGACY_SYNC_EMIT", exc)
            raise

    def _enqueue(self, event: dict[str, Any]) -> None:
        queue_ref = self._queue
        started_ns = time.perf_counter_ns()
        started_cpu_ns = time.thread_time_ns()
        if queue_ref is None or not self._accepting:
            with self._stats_lock:
                key = (
                    "dropped_worker_unavailable"
                    if self._worker is not None and not self._worker.is_alive()
                    else "dropped_after_close"
                )
                self._counters[key] += 1
            return
        try:
            queue_ref.put_nowait(event)
        except queue.Full:
            with self._stats_lock:
                self._counters["dropped_queue_full"] += 1
        else:
            with self._stats_lock:
                self._counters["enqueued_spans"] += 1
                self._counters["queue_high_watermark"] = max(
                    self._counters["queue_high_watermark"], queue_ref.qsize()
                )
        finally:
            with self._stats_lock:
                self._counters["producer_enqueue_wall_ns"] += (
                    time.perf_counter_ns() - started_ns
                )
                self._counters["producer_enqueue_thread_cpu_ns"] += (
                    time.thread_time_ns() - started_cpu_ns
                )

    def _emit_async_event(self, event: dict[str, Any]) -> None:
        serialize_started_ns = time.perf_counter_ns()
        serialize_started_cpu_ns = time.thread_time_ns()
        try:
            encoded = self._encode(event)
        except Exception as exc:
            with self._stats_lock:
                self._counters["serialization_errors"] += 1
            self._record_error("SERIALIZATION", exc)
            return
        finally:
            with self._stats_lock:
                self._counters["worker_serialize_wall_ns"] += (
                    time.perf_counter_ns() - serialize_started_ns
                )
                self._counters["worker_serialize_thread_cpu_ns"] += (
                    time.thread_time_ns() - serialize_started_cpu_ns
                )

        write_started_ns = time.perf_counter_ns()
        write_started_cpu_ns = time.thread_time_ns()
        try:
            self._write_bytes(encoded)
        except Exception as exc:
            with self._stats_lock:
                self._counters["sink_errors"] += 1
            self._record_error("SINK_WRITE", exc)
            return
        write_finished_ns = time.perf_counter_ns()
        write_finished_cpu_ns = time.thread_time_ns()
        with self._stats_lock:
            self._counters["written_spans"] += 1
            self._counters["bytes_written"] += len(encoded)
            self._counters["worker_write_wall_ns"] += (
                write_finished_ns - write_started_ns
            )
            self._counters["worker_write_thread_cpu_ns"] += (
                write_finished_cpu_ns - write_started_cpu_ns
            )
            self._last_written_sequence = int(event["trace_sequence"])

        if (
            self._slow_emit_threshold_ns is not None
            and write_finished_ns - write_started_ns >= self._slow_emit_threshold_ns
        ):
            diagnostic = {
                "schema": "rockskv.native.profile-emission.v2",
                "request_id": event["request_id"],
                "source_span_id": event["span_id"],
                "source_span_name": event["name"],
                "profile_sink_mode": self.mode,
                "emit_write_ns": write_finished_ns - write_started_ns,
                "emit_write_ms": (write_finished_ns - write_started_ns)
                / 1_000_000,
                "emit_thread_cpu_ns": write_finished_cpu_ns - write_started_cpu_ns,
                "emit_thread_cpu_ms": (
                    write_finished_cpu_ns - write_started_cpu_ns
                )
                / 1_000_000,
                "pid": os.getpid(),
                "thread_id": threading.get_ident(),
                "thread_native_id": threading.get_native_id(),
                "thread_name": threading.current_thread().name,
                "process_boot_id": _PROCESS_BOOT_ID,
                "time_domain": f"process-monotonic:{_PROCESS_BOOT_ID}",
            }
            try:
                diagnostic_encoded = self._encode(diagnostic)
                self._write_bytes(diagnostic_encoded)
            except Exception as exc:
                with self._stats_lock:
                    self._counters["sink_errors"] += 1
                self._record_error("SINK_DIAGNOSTIC_WRITE", exc)
            else:
                with self._stats_lock:
                    self._counters["written_diagnostics"] += 1
                    self._counters["bytes_written"] += len(diagnostic_encoded)

    def _drain_after_worker_failure(self) -> None:
        assert self._queue is not None
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            try:
                if isinstance(item, _FlushCommand):
                    item.completed.set()
                elif isinstance(item, dict):
                    with self._stats_lock:
                        self._counters["dropped_worker_unavailable"] += 1
            finally:
                self._queue.task_done()

    def _worker_loop(self) -> None:
        assert self._queue is not None
        try:
            while True:
                item = self._queue.get()
                try:
                    if isinstance(item, _StopCommand):
                        return
                    if isinstance(item, _FlushCommand):
                        item.completed.set()
                        continue
                    self._emit_async_event(item)
                finally:
                    self._queue.task_done()
        except BaseException as exc:
            with self._stats_lock:
                self._counters["worker_exceptions"] += 1
                self._accepting = False
            self._record_error("WORKER_EXCEPTION", exc)
            self._drain_after_worker_failure()

    def flush(self, *, timeout_seconds: float = 30.0) -> dict[str, Any]:
        started_ns = time.perf_counter_ns()
        with self._stats_lock:
            self._counters["flush_attempts"] += 1
        if self.mode != PROFILE_MODE_BOUNDED_ASYNC or self._queue is None:
            result = self.status()
            result.update({"flush_completed": True, "flush_wait_ms": 0.0})
            return result
        worker = self._worker
        if worker is None or not worker.is_alive():
            with self._stats_lock:
                self._counters["flush_timeouts"] += 1
            result = self.status()
            result.update({"flush_completed": False, "flush_wait_ms": 0.0})
            return result
        completed = threading.Event()
        command = _FlushCommand(completed)
        deadline = time.monotonic() + timeout_seconds
        try:
            self._queue.put(command, timeout=max(0.0, timeout_seconds))
        except queue.Full:
            done = False
        else:
            done = completed.wait(timeout=max(0.0, deadline - time.monotonic()))
        if not done:
            with self._stats_lock:
                self._counters["flush_timeouts"] += 1
        result = self.status()
        result.update(
            {
                "flush_completed": done,
                "flush_wait_ms": (time.perf_counter_ns() - started_ns) / 1_000_000,
            }
        )
        return result

    def status(self) -> dict[str, Any]:
        with self._stats_lock:
            counters = dict(self._counters)
            accepting = self._accepting
            closed = self._closed
            last_error = None if self._last_error is None else dict(self._last_error)
            last_written_sequence = self._last_written_sequence
        pending = 0 if self._queue is None else self._queue.qsize()
        worker_alive = bool(self._worker is not None and self._worker.is_alive())
        trace_complete = (
            not self._forked_child
            and
            counters["produced_spans"] == counters["written_spans"]
            and counters["dropped_queue_full"] == 0
            and counters["dropped_after_close"] == 0
            and counters["dropped_worker_unavailable"] == 0
            and counters["serialization_errors"] == 0
            and counters["sink_errors"] == 0
            and counters["worker_exceptions"] == 0
            and pending == 0
        )
        return {
            "schema": "rockskv.native.profile-status.v2",
            "requested_mode": self.requested_mode,
            "mode": self.mode,
            "path": None if self.path is None else str(self.path),
            "status_path": None if self.path is None else f"{self.path}.status.json",
            "queue_capacity": self.queue_capacity,
            "pending_queue_items": pending,
            "accepting": accepting,
            "closed": closed,
            "worker_alive": worker_alive,
            "forked_child_disabled": self._forked_child,
            "creator_pid": self._creator_pid,
            "last_written_sequence": last_written_sequence,
            "trace_complete": trace_complete,
            "qualification": "COMPLETE" if trace_complete else "TRACE_INCOMPLETE",
            "last_error": last_error,
            "counters": counters,
        }

    def _write_status_sidecar(
        self, status: Mapping[str, Any]
    ) -> tuple[bool, float, str | None]:
        if self.path is None:
            return True, 0.0, None
        started_ns = time.perf_counter_ns()
        status_path = Path(f"{self.path}.status.json")
        try:
            encoded = (
                json.dumps(
                    status,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n"
            )
            status_path.write_text(encoded, encoding="utf-8")
        except Exception as exc:
            self._record_error("STATUS_SIDECAR_WRITE", exc)
            return (
                False,
                (time.perf_counter_ns() - started_ns) / 1_000_000,
                type(exc).__name__,
            )
        return True, (time.perf_counter_ns() - started_ns) / 1_000_000, None

    def close(self, *, timeout_seconds: float = 30.0) -> dict[str, Any]:
        with self._stats_lock:
            self._counters["close_attempts"] += 1
            if self._close_result is not None:
                return {**self._close_result, "idempotent": True}
            self._accepting = False
        started_ns = time.perf_counter_ns()
        flush_result = self.flush(timeout_seconds=timeout_seconds)
        worker_joined = True
        if self.mode == PROFILE_MODE_BOUNDED_ASYNC and self._queue is not None:
            worker = self._worker
            if worker is not None and worker.is_alive():
                try:
                    self._queue.put(_StopCommand(), timeout=max(0.0, timeout_seconds))
                except queue.Full:
                    worker_joined = False
                else:
                    worker.join(timeout=max(0.0, timeout_seconds))
                    worker_joined = not worker.is_alive()
        self._closed = True
        status = self.status()
        status.update(
            {
                "flush": flush_result,
                "worker_joined": worker_joined,
                "close_wait_ms": (time.perf_counter_ns() - started_ns) / 1_000_000,
                "idempotent": False,
            }
        )
        sidecar_ok, sidecar_ms, sidecar_error = self._write_status_sidecar(status)
        if not sidecar_ok:
            status["trace_complete"] = False
            status["qualification"] = "TRACE_INCOMPLETE"
            status["last_error"] = self.status()["last_error"]
        status["status_sidecar"] = {
            "written": sidecar_ok,
            "write_ms": sidecar_ms,
            "error_type": sidecar_error,
        }
        self._close_result = status
        return dict(status)


def profiled(name: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Wrap a method using its ``self.profiler`` recorder when present."""

    def decorate(function: Callable[_P, _R]) -> Callable[_P, _R]:
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            owner = args[0] if args else None
            recorder = getattr(owner, "profiler", None)
            if not isinstance(recorder, StructuredProfiler):
                return function(*args, **kwargs)
            if _CURRENT_SPAN.get() is not None or _TRACE_BINDING.get() is not None:
                with recorder.span(name):
                    return function(*args, **kwargs)
            bound = signature.bind_partial(*args, **kwargs)
            request_id = bound.arguments.get("profile_request_id")
            if request_id is None:
                request_id = bound.arguments.get("request_id")
            if isinstance(request_id, str) and request_id:
                with recorder.bind_request(request_id):
                    with recorder.span(name):
                        return function(*args, **kwargs)
            with recorder.span(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate


__all__ = [
    "PROFILE_MODE_BOUNDED_ASYNC",
    "PROFILE_MODE_DISABLED",
    "PROFILE_MODE_LEGACY_SYNC",
    "StructuredProfiler",
    "profiled",
]
