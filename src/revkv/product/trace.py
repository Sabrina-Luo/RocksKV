"""Low-overhead, opt-in E2 tracing for the product path.

Tracing is disabled unless ``REVKV_E2_TRACE`` is truthy.  Enabling tracing only
buffers bounded, content-free span records in memory; callers must explicitly
call :func:`flush_trace` (and configure ``REVKV_E2_TRACE_FILE`` or pass a path)
before any JSONL file is created.  This keeps the normal product path inert and
allows experiments to place trace I/O outside the measured request interval.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import wraps
import inspect
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Mapping, ParamSpec, Sequence, TypeVar
import uuid


TRACE_SCHEMA = "revkv.e2.trace.span.v1"
DROP_SCHEMA = "revkv.e2.trace.dropped.v1"
CLOCK_DOMAIN = "python.perf_counter_ns"
DEFAULT_MAX_EVENTS = 4096
MAX_ATTRIBUTE_COUNT = 32
MAX_STRING_LENGTH = 160

_FALSE_VALUES = frozenset({"", "0", "false", "no", "off", "disabled"})
_SAFE_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_SAFE_SPAN_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")
_SENSITIVE_KEYS = frozenset(
    {
        "answer",
        "body",
        "content",
        "document",
        "new_text",
        "old_text",
        "payload",
        "prompt",
        "question",
        "rendered_text",
        "system_text",
        "text",
        "token_ids",
        "user_text",
    }
)
_SENSITIVE_KEY_FRAGMENTS = (
    "answer",
    "body",
    "content",
    "document",
    "payload",
    "prompt",
    "question",
    "rendered_text",
    "system_text",
    "token_ids",
    "user_text",
)
_SAFE_SENSITIVE_SUFFIXES = (
    "_bytes",
    "_count",
    "_length",
    "_revision",
    "_sha256",
    "_tokens",
)

P = ParamSpec("P")
R = TypeVar("R")


def _environment_enabled(value: str | None) -> bool:
    return value is not None and value.strip().casefold() not in _FALSE_VALUES


def _environment_max_events(value: str | None) -> int:
    if value is None:
        return DEFAULT_MAX_EVENTS
    try:
        parsed = int(value)
    except ValueError:
        return DEFAULT_MAX_EVENTS
    return parsed if 1 <= parsed <= 1_000_000 else DEFAULT_MAX_EVENTS


def _safe_key(value: object) -> str | None:
    if not isinstance(value, str) or _SAFE_KEY.fullmatch(value) is None:
        return None
    lowered = value.casefold()
    if lowered in _SENSITIVE_KEYS or "token_ids" in lowered:
        return None
    if lowered.endswith("_text") or lowered.endswith("_content"):
        return None
    if any(fragment in lowered for fragment in _SENSITIVE_KEY_FRAGMENTS) and not (
        lowered.endswith(_SAFE_SENSITIVE_SUFFIXES)
    ):
        return None
    return value


def _safe_scalar(value: object) -> bool | int | float | str | None:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value.replace("\x00", "�")[:MAX_STRING_LENGTH]
    return None


def _safe_mapping(value: Mapping[str, object] | None) -> dict[str, object]:
    result: dict[str, object] = {}
    if value is None:
        return result
    for raw_key, raw_value in value.items():
        if len(result) >= MAX_ATTRIBUTE_COUNT:
            break
        key = _safe_key(raw_key)
        if key is None:
            continue
        scalar = _safe_scalar(raw_value)
        if scalar is not None or raw_value is None:
            result[key] = scalar
    return result


def _safe_identifier(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value.replace("\x00", "�")[:MAX_STRING_LENGTH]


@dataclass(frozen=True)
class _ActiveSpan:
    trace_id: str
    span_id: str
    request_id: str | None
    correlation: Mapping[str, object]


_CURRENT_SPAN: ContextVar[_ActiveSpan | None] = ContextVar(
    "revkv_e2_current_span", default=None
)


class _NoopSpan:
    """A shared context manager for the disabled hot path."""

    def __enter__(self) -> "_NoopSpan":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None

    def set_attributes(self, **attributes: object) -> None:
        return None


_NOOP_SPAN = _NoopSpan()


class TraceSpan:
    """One trace-on span; instances are single-use context managers."""

    def __init__(
        self,
        recorder: "TraceRecorder",
        name: str,
        *,
        request_id: str | None = None,
        trace_id: str | None = None,
        correlation: Mapping[str, object] | None = None,
        attributes: Mapping[str, object] | None = None,
    ) -> None:
        self._recorder = recorder
        self._name = name
        self._requested_trace_id = _safe_identifier(trace_id)
        self._requested_request_id = _safe_identifier(request_id)
        self._requested_correlation = _safe_mapping(correlation)
        self._attributes = _safe_mapping(attributes)
        self._active: _ActiveSpan | None = None
        self._parent_span_id: str | None = None
        self._token: Token[_ActiveSpan | None] | None = None
        self._started_perf_counter_ns: int | None = None
        self._started_wall_time_ns: int | None = None

    def __enter__(self) -> "TraceSpan":
        if self._token is not None:
            raise RuntimeError("trace span context managers are single-use")
        parent = _CURRENT_SPAN.get()
        trace_id = (
            parent.trace_id
            if parent is not None
            else self._requested_trace_id or uuid.uuid4().hex
        )
        request_id = self._requested_request_id or (
            parent.request_id if parent is not None else None
        )
        correlation = dict(parent.correlation) if parent is not None else {}
        correlation.update(self._requested_correlation)
        self._parent_span_id = parent.span_id if parent is not None else None
        self._active = _ActiveSpan(
            trace_id=trace_id,
            span_id=uuid.uuid4().hex[:16],
            request_id=request_id,
            correlation=correlation,
        )
        self._started_perf_counter_ns = time.perf_counter_ns()
        self._started_wall_time_ns = time.time_ns()
        self._token = _CURRENT_SPAN.set(self._active)
        return self

    def set_attributes(self, **attributes: object) -> None:
        available = MAX_ATTRIBUTE_COUNT - len(self._attributes)
        if available <= 0:
            return
        additions = _safe_mapping(attributes)
        for key, value in additions.items():
            if key not in self._attributes and available <= 0:
                break
            if key not in self._attributes:
                available -= 1
            self._attributes[key] = value

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if (
            self._token is None
            or self._active is None
            or self._started_perf_counter_ns is None
            or self._started_wall_time_ns is None
        ):
            raise RuntimeError("trace span exited before it was entered")
        completed = time.perf_counter_ns()
        _CURRENT_SPAN.reset(self._token)
        event: dict[str, object] = {
            "schema": TRACE_SCHEMA,
            "record_type": "span",
            "name": self._name,
            "trace_id": self._active.trace_id,
            "span_id": self._active.span_id,
            "parent_span_id": self._parent_span_id,
            "request_id": self._active.request_id,
            "correlation": dict(self._active.correlation),
            "pid": os.getpid(),
            "tid": threading.get_native_id(),
            "clock_domain": CLOCK_DOMAIN,
            "clock_anchor_perf_counter_ns": self._recorder.anchor_perf_counter_ns,
            "clock_anchor_wall_time_ns": self._recorder.anchor_wall_time_ns,
            "started_perf_counter_ns": self._started_perf_counter_ns,
            "started_wall_time_ns": self._started_wall_time_ns,
            "duration_ns": max(0, completed - self._started_perf_counter_ns),
            "status": "ERROR" if exc_type is not None else "OK",
            "attributes": dict(self._attributes),
        }
        if exc_type is not None:
            event["error_type"] = getattr(exc_type, "__name__", "Exception")
        self._recorder._record(event)


class TraceRecorder:
    """Thread-safe bounded recorder with explicit JSONL and Chrome export."""

    def __init__(
        self,
        *,
        enabled: bool,
        max_events: int = DEFAULT_MAX_EVENTS,
        output_path: str | Path | None = None,
    ) -> None:
        if isinstance(max_events, bool) or not isinstance(max_events, int) or max_events < 1:
            raise ValueError("max_events must be a positive integer")
        self.enabled = bool(enabled)
        self.max_events = max_events
        self.output_path = None if output_path is None else Path(output_path)
        self.anchor_perf_counter_ns = time.perf_counter_ns()
        self.anchor_wall_time_ns = time.time_ns()
        self._lock = threading.Lock()
        self._events: list[dict[str, object]] = []
        self._dropped_events = 0

    @classmethod
    def from_environment(cls) -> "TraceRecorder":
        enabled = _environment_enabled(os.environ.get("REVKV_E2_TRACE"))
        output = os.environ.get("REVKV_E2_TRACE_FILE") if enabled else None
        return cls(
            enabled=enabled,
            max_events=_environment_max_events(
                os.environ.get("REVKV_E2_TRACE_MAX_EVENTS")
            ),
            output_path=output,
        )

    def span(
        self,
        name: str,
        *,
        request_id: str | None = None,
        trace_id: str | None = None,
        correlation: Mapping[str, object] | None = None,
        attributes: Mapping[str, object] | None = None,
    ) -> TraceSpan | _NoopSpan:
        if not self.enabled:
            return _NOOP_SPAN
        if not isinstance(name, str) or _SAFE_SPAN_NAME.fullmatch(name) is None:
            raise ValueError("trace span name must use safe dotted-identifier characters")
        return TraceSpan(
            self,
            name,
            request_id=request_id,
            trace_id=trace_id,
            correlation=correlation,
            attributes=attributes,
        )

    def _record(self, event: dict[str, object]) -> None:
        with self._lock:
            if len(self._events) >= self.max_events:
                self._dropped_events += 1
                return
            self._events.append(event)

    def snapshot(self) -> list[dict[str, object]]:
        with self._lock:
            return [dict(event) for event in self._events]

    def stats(self) -> dict[str, object]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "buffered_events": len(self._events),
                "dropped_events": self._dropped_events,
                "max_events": self.max_events,
                "output_path_configured": self.output_path is not None,
            }

    def flush(self, path: str | Path | None = None) -> int:
        """Append buffered records to JSONL and clear only after a successful write."""

        if not self.enabled:
            return 0
        destination = Path(path) if path is not None else self.output_path
        if destination is None:
            return 0
        with self._lock:
            if not self._events and self._dropped_events == 0:
                return 0
            destination.parent.mkdir(parents=True, exist_ok=True)
            records = list(self._events)
            if self._dropped_events:
                records.append(
                    {
                        "schema": DROP_SCHEMA,
                        "record_type": "dropped_events",
                        "pid": os.getpid(),
                        "clock_domain": CLOCK_DOMAIN,
                        "dropped_events": self._dropped_events,
                    }
                )
            with destination.open("a", encoding="utf-8") as stream:
                for event in records:
                    stream.write(
                        json.dumps(
                            event,
                            allow_nan=False,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                stream.flush()
                os.fsync(stream.fileno())
            written = len(self._events)
            self._events.clear()
            self._dropped_events = 0
            return written

    def export_chrome_trace(
        self,
        output_path: str | Path,
        *,
        jsonl_path: str | Path | None = None,
    ) -> int:
        """Export buffered events or an existing JSONL stream as Chrome trace JSON."""

        if jsonl_path is None:
            records: Sequence[Mapping[str, object]] = self.snapshot()
        else:
            parsed: list[Mapping[str, object]] = []
            with Path(jsonl_path).open("r", encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if isinstance(value, Mapping):
                        parsed.append(value)
            records = parsed
        events: list[dict[str, object]] = []
        for record in records:
            if record.get("schema") != TRACE_SCHEMA:
                continue
            started = record.get("started_perf_counter_ns")
            duration = record.get("duration_ns")
            if not isinstance(started, int) or not isinstance(duration, int):
                continue
            arguments = {
                key: value
                for key, value in record.items()
                if key
                not in {
                    "name",
                    "pid",
                    "tid",
                    "started_perf_counter_ns",
                    "duration_ns",
                }
            }
            events.append(
                {
                    "name": record.get("name", "revkv.e2"),
                    "cat": "revkv.e2",
                    "ph": "X",
                    "ts": started / 1_000,
                    "dur": duration / 1_000,
                    "pid": record.get("pid", 0),
                    "tid": record.get("tid", 0),
                    "args": arguments,
                }
            )
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(
                {"traceEvents": events},
                stream,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            stream.write("\n")
        return len(events)


_RECORDER = TraceRecorder.from_environment()


def trace_enabled() -> bool:
    return _RECORDER.enabled


def span(
    name: str,
    *,
    request_id: str | None = None,
    trace_id: str | None = None,
    correlation: Mapping[str, object] | None = None,
    attributes: Mapping[str, object] | None = None,
) -> TraceSpan | _NoopSpan:
    return _RECORDER.span(
        name,
        request_id=request_id,
        trace_id=trace_id,
        correlation=correlation,
        attributes=attributes,
    )


def trace_function(
    name: str,
    *,
    request_id_parameter: str | None = None,
    attribute_parameters: Sequence[str] = (),
    attributes: Mapping[str, object] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate a synchronous function without binding arguments when disabled."""

    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        signature = inspect.signature(function)

        @wraps(function)
        def traced(*args: P.args, **kwargs: P.kwargs) -> R:
            if not trace_enabled():
                return function(*args, **kwargs)
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            request_id = (
                _safe_identifier(bound.arguments.get(request_id_parameter))
                if request_id_parameter is not None
                else None
            )
            dynamic = dict(attributes or {})
            for parameter in attribute_parameters:
                if parameter in bound.arguments:
                    dynamic[parameter] = bound.arguments[parameter]
            with span(name, request_id=request_id, attributes=dynamic):
                return function(*args, **kwargs)

        return traced

    return decorate


def flush_trace(path: str | Path | None = None) -> int:
    return _RECORDER.flush(path)


def trace_stats() -> dict[str, object]:
    return _RECORDER.stats()


def export_chrome_trace(
    output_path: str | Path, *, jsonl_path: str | Path | None = None
) -> int:
    return _RECORDER.export_chrome_trace(output_path, jsonl_path=jsonl_path)


__all__ = [
    "CLOCK_DOMAIN",
    "DROP_SCHEMA",
    "TRACE_SCHEMA",
    "TraceRecorder",
    "TraceSpan",
    "export_chrome_trace",
    "flush_trace",
    "span",
    "trace_enabled",
    "trace_function",
    "trace_stats",
]
