"""Qualified request metrics for a dedicated, loopback-only Demo process.

vLLM and DaseR expose process counters rather than a request-local receipt.
This module therefore exports a value only when one serial request owns a
settled counter window in unchanged process incarnations.  An absent metric,
counter reset, restart, or unsettled IPC remains UNKNOWN.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping


SCHEMA = "rockskv.demo.request-kv-metrics.v1"
_SAMPLE = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{(?P<labels>.*)\})?\s+"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?Inf|NaN)"
    r"(?:\s+\d+)?$"
)
_LABEL = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:\\.|[^"\\])*)"(?:,|$)')


class RequestMetricsError(RuntimeError):
    """The strict measurement contract could not be established."""


@dataclass(frozen=True)
class Metric:
    source: str
    name: str
    labels: Mapping[str, str]
    kind: str


METRICS: Mapping[str, Metric] = {
    "vllm_process_start_time_seconds": Metric("vllm", "process_start_time_seconds", {}, "GAUGE"),
    "vllm_completed_requests": Metric("vllm", "vllm:request_success_total", {}, "COUNTER"),
    "vllm_apc_hit_tokens": Metric("vllm", "vllm:prefix_cache_hits_total", {}, "COUNTER"),
    "vllm_apc_query_tokens": Metric("vllm", "vllm:prefix_cache_queries_total", {}, "COUNTER"),
    "vllm_external_accepted_tokens": Metric("vllm", "vllm:external_prefix_cache_hits_total", {}, "COUNTER"),
    "vllm_external_query_tokens": Metric("vllm", "vllm:external_prefix_cache_queries_total", {}, "COUNTER"),
}


def _labels(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    result: dict[str, str] = {}
    offset = 0
    while offset < len(raw):
        match = _LABEL.match(raw, offset)
        if match is None or match.group(1) in result:
            raise RequestMetricsError("invalid or duplicate Prometheus label")
        try:
            result[match.group(1)] = json.loads('"' + match.group(2) + '"')
        except json.JSONDecodeError as exc:
            raise RequestMetricsError("invalid Prometheus label escape") from exc
        offset = match.end()
    return result


def parse_metrics(payload: bytes | str) -> list[tuple[str, dict[str, str], float]]:
    try:
        text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
    except UnicodeDecodeError as exc:
        raise RequestMetricsError("metrics are not UTF-8") from exc
    if not isinstance(text, str):
        raise RequestMetricsError("metrics payload must be bytes or text")
    result = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _SAMPLE.fullmatch(line)
        if match is None:
            continue
        value = float(match.group("value"))
        if math.isfinite(value):
            result.append((match.group("name"), _labels(match.group("labels")), value))
    return result


def _url(base: str) -> str:
    value = urllib.parse.urlsplit(base)
    if value.scheme != "http" or value.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise RequestMetricsError("metrics endpoint must be explicit HTTP loopback")
    if value.username or value.password or value.query or value.fragment or value.port is None:
        raise RequestMetricsError("metrics endpoint must use an explicit safe port")
    if value.path.rstrip("/") not in {"", "/metrics"}:
        raise RequestMetricsError("metrics endpoint path must be /metrics")
    host = f"[{value.hostname}]" if value.hostname == "::1" else value.hostname
    return f"http://{host}:{value.port}/metrics"


def _fetch(base: str, timeout: float = 10.0) -> tuple[bytes, dict[str, Any]]:
    url = _url(base)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, headers={"Accept": "text/plain"}, method="GET")
    try:
        with opener.open(request, timeout=timeout) as response:
            payload = response.read(16 * 1024 * 1024 + 1)
            status = int(getattr(response, "status", response.getcode()))
    except (OSError, TimeoutError) as exc:
        raise RequestMetricsError(f"metrics request failed: {type(exc).__name__}") from exc
    if status != 200 or len(payload) > 16 * 1024 * 1024:
        raise RequestMetricsError("metrics response failed bounded transport checks")
    return payload, {"url": url, "http_status": status, "size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def snapshot(vllm_url: str, daser_url: str) -> dict[str, Any]:
    # The private telemetry binding is deliberately not distributed.
    from revkv.native.external_dependency import require_external_dependency
    require_external_dependency()
    payloads, sources = {}, {}
    for name, url in (("vllm", vllm_url), ("daser", daser_url)):
        payloads[name], sources[name] = _fetch(url)
    parsed = {name: parse_metrics(payload) for name, payload in payloads.items()}
    values: dict[str, float | None] = {}
    for field, spec in METRICS.items():
        matches = [value for name, labels, value in parsed[spec.source] if name == spec.name and all(labels.get(key) == expected for key, expected in spec.labels.items())]
        values[field] = sum(matches) if matches else None
    return {"schema": SCHEMA, "captured_at_unix_ns": time.time_ns(), "sources": sources, "values": values}


def settled_snapshot(vllm_url: str, daser_url: str, timeout_seconds: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    previous = None
    attempts = 0
    stable_fields = ("daser_transfer_load_bytes", "daser_transfer_store_bytes", "daser_transfer_load_operations")
    while True:
        current = snapshot(vllm_url, daser_url)
        attempts += 1
        values = current["values"]
        idle = values.get("daser_ipc_requests_inflight") == 0
        stable = previous is not None and all(previous["values"].get(field) == values.get(field) for field in stable_fields)
        if idle and stable:
            return {**current, "settled": True, "settle_attempts": attempts}
        if time.monotonic() >= deadline:
            return {**current, "settled": False, "settle_attempts": attempts}
        previous = current
        time.sleep(0.1)


def process_identity_matches(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    return all(before.get(field) is not None and before.get(field) == after.get(field) for field in ("vllm_process_start_time_seconds", "daser_process_start_time_seconds"))


def counter_delta(before: Mapping[str, Any], after: Mapping[str, Any], same_process: bool) -> tuple[dict[str, float | None], dict[str, str]]:
    values, status = {}, {}
    for field, spec in METRICS.items():
        initial, final = before.get(field), after.get(field)
        if initial is None or final is None:
            values[field], status[field] = None, "UNKNOWN_METRIC_ABSENT"
        elif not same_process:
            values[field], status[field] = None, "UNKNOWN_INSTANCE_CHANGED"
        elif spec.kind == "COUNTER" and final < initial:
            values[field], status[field] = None, "UNKNOWN_COUNTER_RESET"
        else:
            values[field], status[field] = float(final) - float(initial), "DIRECT_COUNTER_DELTA" if spec.kind == "COUNTER" else "DIRECT_GAUGE_DELTA"
    return values, status


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return int(numeric) if math.isfinite(numeric) and numeric >= 0 and numeric.is_integer() else None


def _lookup_tokens(result: Mapping[str, Any]) -> int | None:
    hits = result.get("cache_hits")
    if not isinstance(hits, list):
        return None
    total = 0
    for hit in hits:
        if not isinstance(hit, Mapping) or (value := _integer(hit.get("token_count"))) is None:
            return None
        total += value
    return total


class ExclusiveRequestMetrics:
    """Serialize all Demo inference and attach a qualified counter receipt."""

    def __init__(self, *, vllm_url: str, daser_url: str, compute_signature: str):
        _url(vllm_url)
        _url(daser_url)
        if not compute_signature:
            raise ValueError("compute signature is required")
        self.vllm_url = vllm_url
        self.daser_url = daser_url
        self.compute_signature = compute_signature
        self._lock = threading.Lock()

    def run(self, call: Callable[[], Mapping[str, Any]], *, measure: bool, measurement_id: str | None) -> Mapping[str, Any]:
        with self._lock:
            if not measure:
                return call()
            before = settled_snapshot(self.vllm_url, self.daser_url)
            result = dict(call())
            after = settled_snapshot(self.vllm_url, self.daser_url)
        same_process = process_identity_matches(before["values"], after["values"])
        delta, field_status = counter_delta(before["values"], after["values"], same_process)
        reasons = []
        if not before["settled"] or not after["settled"]:
            reasons.append("ASYNC_OR_IPC_NOT_SETTLED")
        if not same_process:
            reasons.append("PROCESS_INCARNATION_CHANGED")
        if any(value == "UNKNOWN_COUNTER_RESET" for value in field_status.values()):
            reasons.append("COUNTER_RESET")
        apc = delta.get("vllm_apc_hit_tokens")
        external = delta.get("vllm_external_accepted_tokens")
        load_bytes = delta.get("daser_transfer_load_bytes")
        if apc is None or external is None or load_bytes is None:
            reasons.append("REQUIRED_METRIC_ABSENT")
        completed_requests = delta.get("vllm_completed_requests")
        if completed_requests != 1:
            reasons.append("REQUEST_COUNT_NOT_ONE")
        prompt_tokens = _integer(result.get("prompt_tokens"))
        remaining = None
        if prompt_tokens is not None and apc is not None and external is not None:
            candidate = float(prompt_tokens) - float(apc) - float(external)
            remaining = candidate if candidate >= 0 else None
            if candidate < 0:
                reasons.append("ACCEPTED_TOKENS_EXCEED_PROMPT")
        status = "DIRECT_REQUEST_WINDOW" if not reasons else "NOT_OBSERVED"
        receipt = {
            "schema": SCHEMA,
            "source_type": "LIVE" if status == "DIRECT_REQUEST_WINDOW" else "NOT_OBSERVED",
            "metrics_status": status,
            "measurement_source": "PROCESS_COUNTER_DELTA",
            "measurement_scope": "DEDICATED_DEMO_PROCESS_EXCLUSIVE_SERIAL_REQUEST",
            "limitations": "Qualified only for this owned single-process Demo; not a general multi-tenant attribution claim.",
            "measurement_id": measurement_id,
            "reasons": reasons,
            "compute_signature": self.compute_signature,
            "process_incarnation_unchanged": same_process,
            "ipc_idle_and_async_settled": before["settled"] and after["settled"],
            "apc_accepted_tokens": apc if status == "DIRECT_REQUEST_WINDOW" else None,
            "external_accepted_tokens": external if status == "DIRECT_REQUEST_WINDOW" else None,
            "remaining_prefill_tokens": remaining if status == "DIRECT_REQUEST_WINDOW" else None,
            "prompt_tokens": prompt_tokens,
            "completed_requests": completed_requests,
            "lookup_candidate_tokens": _lookup_tokens(result),
            "lookup_hit_requests": delta.get("daser_lookup_hit_requests"),
            "lookup_miss_requests": delta.get("daser_lookup_miss_requests"),
            "external_load_bytes": load_bytes,
            "external_store_bytes": delta.get("daser_transfer_store_bytes") if status == "DIRECT_REQUEST_WINDOW" else None,
            "tier_counter_delta": {
                field: delta.get(field) if status == "DIRECT_REQUEST_WINDOW" else None
                for field in ("daser_l1_hit_segments", "daser_l2_hit_segments", "daser_l2_reads", "daser_transfer_load_bytes", "daser_transfer_store_bytes")
            },
            "external_counter_match": None if external is None or delta.get("daser_external_accepted_tokens") is None else external == delta.get("daser_external_accepted_tokens"),
            "prompt_binding": {key: result.get(key) for key in ("prompt_token_ids_sha256", "renderer_version", "prompt_tokens")},
            "document_binding": result.get("document"),
            "window": {
                "before": {"captured_at_unix_ns": before["captured_at_unix_ns"], "sources": before["sources"]},
                "after": {"captured_at_unix_ns": after["captured_at_unix_ns"], "sources": after["sources"]},
                "field_status": field_status,
            },
        }
        result["request_kv_metrics"] = receipt
        return result


__all__ = ["ExclusiveRequestMetrics", "METRICS", "RequestMetricsError", "SCHEMA", "counter_delta", "parse_metrics", "process_identity_matches"]
