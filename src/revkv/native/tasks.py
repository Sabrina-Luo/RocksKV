"""Bounded cache task orchestration for Lazy/Eager native generations."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .errors import NativeBusy, NativeStoreClosed


@dataclass(frozen=True, order=True)
class CacheTaskIdentity:
    key: str
    epoch: int
    generation: int
    compute_signature: str
    cache_incarnation: int = 1

    def __post_init__(self) -> None:
        if (
            isinstance(self.cache_incarnation, bool)
            or not isinstance(self.cache_incarnation, int)
            or self.cache_incarnation < 1
        ):
            raise TypeError("cache incarnation must be a positive integer")

    @property
    def artifact_identity(self) -> str:
        """Logical cache artifact shared by all physical incarnations."""

        return self.key

    def with_cache_incarnation(self, incarnation: int) -> "CacheTaskIdentity":
        if (
            isinstance(incarnation, bool)
            or not isinstance(incarnation, int)
            or incarnation < 1
        ):
            raise TypeError("cache incarnation must be a positive integer")
        return CacheTaskIdentity(
            key=self.artifact_identity,
            epoch=self.epoch,
            generation=self.generation,
            compute_signature=self.compute_signature,
            cache_incarnation=incarnation,
        )

    def to_owner(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "epoch": self.epoch,
            "generation": self.generation,
            "compute_signature": self.compute_signature,
            "cache_incarnation": self.cache_incarnation,
        }


class CacheTaskState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    READY = "READY"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    STALE = "STALE"


@dataclass
class _TaskRecord:
    identity: CacheTaskIdentity
    work_artifact: str
    state: CacheTaskState
    submitted_ns: int
    started_ns: int | None = None
    finished_ns: int | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    operation_wall_ns: int | None = None
    operation_thread_cpu_ns: int | None = None
    callback_wall_ns: int | None = None

    def public(self) -> dict[str, Any]:
        return {
            "identity": self.identity.to_owner(),
            "artifact_identity": self.identity.artifact_identity,
            "work_artifact": self.work_artifact,
            "cache_incarnation": self.identity.cache_incarnation,
            "state": self.state.value,
            "submitted_ns": self.submitted_ns,
            "started_ns": self.started_ns,
            "finished_ns": self.finished_ns,
            "result": self.result,
            "error": self.error,
            "operation_wall_ns": self.operation_wall_ns,
            "operation_thread_cpu_ns": self.operation_thread_cpu_ns,
            "callback_wall_ns": self.callback_wall_ns,
        }


class CacheTaskManager:
    """One-worker, bounded Eager queue with foreground admission priority."""

    def __init__(self, *, max_pending: int = 8) -> None:
        if isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1:
            raise TypeError("max_pending must be a positive integer")
        self._max_pending = max_pending
        self._condition = threading.Condition(threading.RLock())
        self._records: dict[tuple[CacheTaskIdentity, str], _TaskRecord] = {}
        self._queue: deque[
            tuple[
                _TaskRecord,
                Callable[[], Mapping[str, Any]],
                Callable[[Mapping[str, Any]], None] | None,
            ]
        ] = deque()
        self._active_record: _TaskRecord | None = None
        self._foreground = 0
        self._counters = {
            "scheduled": 0,
            "deduplicated": 0,
            "queue_full": 0,
            "started": 0,
            "ready": 0,
            "failed": 0,
            "stale": 0,
            "invalidated": 0,
            "cancelled_on_close": 0,
            "foreground_entries": 0,
            "foreground_overlapped_running_background": 0,
        }
        self._closed = False
        self._worker_stopped = threading.Event()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="revkv-eager",
            daemon=True,
        )
        self._worker.start()

    @contextmanager
    def foreground(self) -> Iterator[None]:
        """Let an interactive request bypass and pause queued Eager work."""

        with self._condition:
            if self._closed:
                raise NativeStoreClosed("cache task manager is closed")
            self._foreground += 1
            self._counters["foreground_entries"] += 1
            if self._active_record is not None:
                self._counters["foreground_overlapped_running_background"] += 1
        try:
            yield
        finally:
            with self._condition:
                self._foreground -= 1
                self._condition.notify_all()

    def schedule(
        self,
        identity: CacheTaskIdentity,
        operation: Callable[[], Mapping[str, Any]],
        *,
        work_artifact: str = "",
        on_ready: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Submit one task per exact owner *and required prefix artifact*.

        A DELTA owner intentionally survives same-generation Patch growth.
        Consequently owner identity alone is not a safe work-deduplication
        key: a READY task for revision N must not suppress the extension for
        revision N+1.  Callers bind the immutable required prefix through
        ``work_artifact``; the empty value preserves the narrow manager API
        used by callers that have no finer-grained artifact.
        """

        if (
            not isinstance(identity, CacheTaskIdentity)
            or not isinstance(work_artifact, str)
            or "\x00" in work_artifact
            or not callable(operation)
            or (on_ready is not None and not callable(on_ready))
        ):
            raise TypeError("schedule requires a cache identity and callable")
        with self._condition:
            if self._closed:
                raise NativeStoreClosed("cache task manager is closed")
            record_key = (identity, work_artifact)
            current = self._records.get(record_key)
            if current is not None and current.state in {
                CacheTaskState.PENDING,
                CacheTaskState.RUNNING,
                CacheTaskState.READY,
            }:
                value = current.public()
                value["deduplicated"] = True
                self._counters["deduplicated"] += 1
                return value
            live = sum(
                record.state in {CacheTaskState.PENDING, CacheTaskState.RUNNING}
                for record in self._records.values()
            )
            if live >= self._max_pending:
                self._counters["queue_full"] += 1
                raise NativeBusy(
                    "bounded Eager queue is full",
                    status=6,
                    native_code="EAGER_QUEUE_FULL",
                    details={"max_pending": self._max_pending},
                )
            record = _TaskRecord(
                identity=identity,
                work_artifact=work_artifact,
                state=CacheTaskState.PENDING,
                submitted_ns=time.time_ns(),
            )
            self._records[record_key] = record
            self._queue.append((record, operation, on_ready))
            self._counters["scheduled"] += 1
            self._condition.notify_all()
            value = record.public()
            value["deduplicated"] = False
            return value

    def _worker_loop(self) -> None:
        try:
            while True:
                with self._condition:
                    while True:
                        if self._closed:
                            return
                        while self._queue and self._queue[0][0].state != CacheTaskState.PENDING:
                            self._queue.popleft()
                        if self._foreground or not self._queue:
                            self._condition.wait()
                            continue
                        record, operation, on_ready = self._queue.popleft()
                        if record.state != CacheTaskState.PENDING:
                            continue
                        record.state = CacheTaskState.RUNNING
                        record.started_ns = time.time_ns()
                        self._active_record = record
                        self._counters["started"] += 1
                        break
                self._run(record, operation, on_ready)
        finally:
            with self._condition:
                self._active_record = None
                self._condition.notify_all()
            self._worker_stopped.set()

    def _run(
        self,
        record: _TaskRecord,
        operation: Callable[[], Mapping[str, Any]],
        on_ready: Callable[[Mapping[str, Any]], None] | None,
    ) -> None:
        operation_started = time.perf_counter_ns()
        operation_cpu_started = time.thread_time_ns()
        try:
            result = dict(operation())
        except Exception as exc:  # noqa: BLE001 - persisted background state
            with self._condition:
                record.operation_wall_ns = time.perf_counter_ns() - operation_started
                record.operation_thread_cpu_ns = (
                    time.thread_time_ns() - operation_cpu_started
                )
                if record.state == CacheTaskState.RUNNING:
                    record.state = CacheTaskState.FAILED
                    record.error = {
                        "code": str(getattr(exc, "code", type(exc).__name__)),
                        "message": str(exc),
                    }
                    record.finished_ns = time.time_ns()
                    self._counters["failed"] += 1
                if self._active_record is record:
                    self._active_record = None
                self._condition.notify_all()
            return
        operation_finished = time.perf_counter_ns()
        operation_cpu_finished = time.thread_time_ns()
        callback_started: int | None = None
        callback_error: Exception | None = None
        publish_callback = False
        with self._condition:
            record.operation_wall_ns = operation_finished - operation_started
            record.operation_thread_cpu_ns = (
                operation_cpu_finished - operation_cpu_started
            )
            publish_callback = record.state == CacheTaskState.RUNNING

        # Owner publication can include a native lease, durable ledger update,
        # and remote status validation.  It must not run while holding the
        # queue condition: foreground admission, status, cancellation, and
        # close are queue-control operations and must not inherit that I/O.
        # A source-bound publication that races cancellation is still fenced
        # by the service's Generation/Owner/Fence checks; the final task state
        # below never resurrects a record marked STALE in the meantime.
        if publish_callback:
            callback_started = time.perf_counter_ns()
            try:
                if on_ready is not None:
                    on_ready(result)
            except Exception as exc:  # noqa: BLE001 - persisted background state
                callback_error = exc

        with self._condition:
            if callback_started is not None:
                record.callback_wall_ns = time.perf_counter_ns() - callback_started
            if record.state == CacheTaskState.RUNNING:
                if callback_error is not None:
                    record.state = CacheTaskState.FAILED
                    record.error = {
                        "code": str(
                            getattr(
                                callback_error,
                                "code",
                                type(callback_error).__name__,
                            )
                        ),
                        "message": str(callback_error),
                    }
                    self._counters["failed"] += 1
                else:
                    record.state = CacheTaskState.READY
                    record.result = result
                    self._counters["ready"] += 1
                record.finished_ns = time.time_ns()
            if self._active_record is record:
                self._active_record = None
            self._condition.notify_all()

    def cancel_stale(
        self,
        identity: CacheTaskIdentity,
        *,
        work_artifact: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fence every other generation/configuration for the same document key."""

        changed: list[dict[str, Any]] = []
        with self._condition:
            for (candidate, candidate_artifact), record in self._records.items():
                if (
                    candidate.artifact_identity != identity.artifact_identity
                    or (
                        candidate == identity
                        and (
                            work_artifact is None
                            or candidate_artifact == work_artifact
                        )
                    )
                ):
                    continue
                if record.state in {CacheTaskState.PENDING, CacheTaskState.RUNNING}:
                    record.state = CacheTaskState.STALE
                    record.finished_ns = time.time_ns()
                    self._counters["stale"] += 1
                    changed.append(record.public())
            self._condition.notify_all()
        return changed

    def invalidate(
        self,
        identity: CacheTaskIdentity,
        *,
        work_artifact: str | None = None,
    ) -> dict[str, Any] | None:
        """Make one exact task record ineligible for READY deduplication.

        A remote owner can be retired, evicted, or lost while the local task
        record remains READY.  Marking the exact record STALE lets a caller
        schedule a replacement without allowing the old future to publish a
        late READY result.
        """

        if not isinstance(identity, CacheTaskIdentity):
            raise TypeError("invalidate requires a cache identity")
        with self._condition:
            record = self._record_for_identity_locked(identity, work_artifact)
            if record is None:
                return None
            if record.state in {
                CacheTaskState.PENDING,
                CacheTaskState.RUNNING,
                CacheTaskState.READY,
            }:
                record.state = CacheTaskState.STALE
                record.finished_ns = time.time_ns()
                self._counters["invalidated"] += 1
                self._condition.notify_all()
            return record.public()

    def _record_for_identity_locked(
        self,
        identity: CacheTaskIdentity,
        work_artifact: str | None,
    ) -> _TaskRecord | None:
        if work_artifact is not None:
            return self._records.get((identity, work_artifact))
        candidates = [
            record
            for (candidate, _), record in self._records.items()
            if candidate == identity
        ]
        return max(candidates, key=lambda value: value.submitted_ns, default=None)

    def status(
        self,
        identity: CacheTaskIdentity,
        *,
        work_artifact: str | None = None,
    ) -> dict[str, Any] | None:
        with self._condition:
            record = self._record_for_identity_locked(identity, work_artifact)
            return None if record is None else record.public()

    def snapshot(self) -> dict[str, Any]:
        """Return bounded queue/resource evidence without waiting for work.

        Durations are worker-local resource measurements.  They are not added
        to foreground request wall time and a RUNNING task remains explicitly
        visible instead of being reported as completed background work.
        """

        with self._condition:
            records = list(self._records.values())
            state_counts = {
                state.value: sum(record.state == state for record in records)
                for state in CacheTaskState
            }
            completed = [record for record in records if record.operation_wall_ns is not None]
            return {
                "schema": "revkv.native.cache-task-snapshot.v1",
                "closed": self._closed,
                "max_pending": self._max_pending,
                "foreground_active": self._foreground,
                "queue_depth": sum(
                    record.state == CacheTaskState.PENDING for record in records
                ),
                "active": (
                    None if self._active_record is None else self._active_record.public()
                ),
                "state_counts": state_counts,
                "counters": dict(self._counters),
                "resource": {
                    "completed_operation_wall_ns": sum(
                        int(record.operation_wall_ns or 0) for record in completed
                    ),
                    "completed_operation_thread_cpu_ns": sum(
                        int(record.operation_thread_cpu_ns or 0) for record in completed
                    ),
                    "completed_callback_wall_ns": sum(
                        int(record.callback_wall_ns or 0) for record in completed
                    ),
                    "accounting": "BACKGROUND_RESOURCE_ONLY_NOT_FOREGROUND_WALL",
                },
            }

    def _detached_work_locked(self) -> list[dict[str, Any]]:
        if self._active_record is None or not self._worker.is_alive():
            return []
        return [self._active_record.public()]

    def close(self) -> dict[str, Any]:
        with self._condition:
            if self._closed:
                pending = self._detached_work_locked()
                return {
                    "closed": True,
                    "idempotent": True,
                    "cancelled": 0,
                    "running_detached": 0,
                    "worker_alive": self._worker.is_alive(),
                    "pending_count": len(pending),
                    "pending": pending,
                }
            self._closed = True
            cancelled = 0
            running_detached = 0
            for record in self._records.values():
                if record.state == CacheTaskState.PENDING:
                    record.state = CacheTaskState.CANCELLED
                    record.finished_ns = time.time_ns()
                    cancelled += 1
                    self._counters["cancelled_on_close"] += 1
                elif record.state == CacheTaskState.RUNNING:
                    # Python cannot cancel an already-running remote call.  Do
                    # not let an optional DaseR warm block service close for its
                    # full network timeout; fence its late result as STALE.
                    record.state = CacheTaskState.STALE
                    record.finished_ns = time.time_ns()
                    running_detached += 1
                    self._counters["stale"] += 1
            self._queue.clear()
            pending = self._detached_work_locked()
            self._condition.notify_all()
        return {
            "closed": True,
            "idempotent": False,
            "cancelled": cancelled,
            "running_detached": running_detached,
            "worker_alive": self._worker.is_alive(),
            "pending_count": len(pending),
            "pending": pending,
        }


__all__ = ["CacheTaskIdentity", "CacheTaskManager", "CacheTaskState"]
