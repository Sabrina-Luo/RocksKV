"""Bounded cost and quality snapshot for the V5 shadow advisor.

The request path reuses exact Selector material. It performs no tokenization,
cache RPC, native mutation, or future-trace read. Absolute costs and signed
action deltas have different validators; UNKNOWN is never represented by zero.

Known economic inputs also carry an explicit accounting envelope. A complete
request delta is billable exactly once; Load/Prefill child observations may
explain that envelope but are never added to it again. The primary lifecycle
convention is ``FIRST_QUERY_IN_B``: a first Lazy build/query paid in Rebase
debt cannot also be charged as a steady-state future request saving.
"""
from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence


SCHEMA = "rockskv.cost-aware-shadow-snapshot.v2"
PROVENANCE = {
    "OBSERVED_DIRECT",
    "DERIVED_FROM_EXACT_GEOMETRY",
    "ESTIMATED_WITH_CALIBRATION",
    "UNKNOWN",
}
METRIC_KINDS = {"NONNEGATIVE_MEASURE", "ABSOLUTE_COST", "SIGNED_DELTA"}
COST_SCOPES = {
    "COMPLETE_REQUEST_DELTA",
    "ONE_TIME_REBASE_DEBT",
    "ATTRIBUTION_ONLY",
}
ACCOUNTING_CONVENTIONS = {"FIRST_QUERY_IN_B"}
EMPIRICAL_QUALITY_STATUSES = {"QUALIFIED", "NOT_QUALIFIED", "UNKNOWN"}


class CostSnapshotError(ValueError):
    pass


def _number(value: Any, label: str, *, nonnegative: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CostSnapshotError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise CostSnapshotError(f"{label} must be finite")
    if nonnegative and result < 0:
        raise CostSnapshotError(f"{label} must be nonnegative")
    return result


def _measurement(
    value: int | float | None,
    unit: str,
    provenance: str,
    *,
    source: str,
    metric_kind: str,
    lower: int | float | None = None,
    upper: int | float | None = None,
    reason: str | None = None,
    accounting: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if provenance not in PROVENANCE:
        raise CostSnapshotError("unsupported metric provenance")
    if metric_kind not in METRIC_KINDS:
        raise CostSnapshotError("unsupported metric kind")
    if not isinstance(unit, str) or not unit or not isinstance(source, str) or not source:
        raise CostSnapshotError("metric unit and source are required")
    values = (value, lower, upper)
    if provenance == "UNKNOWN":
        if any(item is not None for item in values) or not reason:
            raise CostSnapshotError("UNKNOWN metric needs a reason and no numeric value")
    else:
        nonnegative = metric_kind != "SIGNED_DELTA"
        point = _number(value, "metric value", nonnegative=nonnegative)
        low = (
            _number(lower, "metric lower bound", nonnegative=nonnegative)
            if lower is not None
            else None
        )
        high = (
            _number(upper, "metric upper bound", nonnegative=nonnegative)
            if upper is not None
            else None
        )
        if low is not None and low > point:
            raise CostSnapshotError("metric lower bound exceeds point")
        if high is not None and high < point:
            raise CostSnapshotError("metric upper bound is below point")
    return {
        "value": value,
        "unit": unit,
        "metric_kind": metric_kind,
        "provenance": provenance,
        "source": source,
        "lower": lower,
        "upper": upper,
        "reason": reason,
        **({"accounting": dict(accounting)} if accounting is not None else {}),
    }


def metric(
    value: int | float | None,
    unit: str,
    provenance: str,
    *,
    source: str,
    lower: int | float | None = None,
    upper: int | float | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Build a generic nonnegative observation (tokens, bytes, durations)."""

    return _measurement(
        value,
        unit,
        provenance,
        source=source,
        metric_kind="NONNEGATIVE_MEASURE",
        lower=lower,
        upper=upper,
        reason=reason,
    )


def _accounting(value: Mapping[str, Any]) -> dict[str, Any]:
    paid = value.get("paid_component_id")
    scope = value.get("cost_scope")
    convention = value.get("accounting_convention")
    if not isinstance(paid, str) or not paid:
        raise CostSnapshotError("known cost needs accounting.paid_component_id")
    if scope not in COST_SCOPES:
        raise CostSnapshotError("known cost has unsupported accounting.cost_scope")
    if convention not in ACCOUNTING_CONVENTIONS:
        raise CostSnapshotError("known cost needs FIRST_QUERY_IN_B accounting")

    source_identity = value.get("source_identity")
    if not isinstance(source_identity, Mapping):
        raise CostSnapshotError("known cost needs accounting.source_identity")
    for field in ("run_id", "execution_commit"):
        if not isinstance(source_identity.get(field), str) or not source_identity[field]:
            raise CostSnapshotError(f"cost source_identity.{field} is required")
    request_ids = source_identity.get("request_ids")
    if (
        not isinstance(request_ids, list)
        or not request_ids
        or any(not isinstance(item, str) or not item for item in request_ids)
    ):
        raise CostSnapshotError("cost source_identity.request_ids is required")

    applicability = value.get("applicability")
    if not isinstance(applicability, Mapping):
        raise CostSnapshotError("known cost needs accounting.applicability")
    for field in ("model", "renderer", "cache_tier"):
        if not isinstance(applicability.get(field), str) or not applicability[field]:
            raise CostSnapshotError(f"cost applicability.{field} is required")
    context = applicability.get("max_model_len")
    if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
        raise CostSnapshotError("cost applicability.max_model_len must be positive")

    time_range = value.get("time_range")
    if not isinstance(time_range, Mapping):
        raise CostSnapshotError("known cost needs accounting.time_range")
    for field in ("clock_domain", "start_marker", "end_marker"):
        if not isinstance(time_range.get(field), str) or not time_range[field]:
            raise CostSnapshotError(f"cost time_range.{field} is required")

    included_by = value.get("included_by_component_id")
    if included_by is not None and (not isinstance(included_by, str) or not included_by):
        raise CostSnapshotError("included_by_component_id must be a non-empty string")
    if scope == "ATTRIBUTION_ONLY" and included_by is None:
        raise CostSnapshotError("attribution-only cost needs its paid envelope identity")
    if scope != "ATTRIBUTION_ONLY" and included_by is not None:
        raise CostSnapshotError("only attribution-only cost may be included by another")
    includes_first = value.get("includes_first_lazy_query")
    if not isinstance(includes_first, bool):
        raise CostSnapshotError("includes_first_lazy_query must be boolean")
    return {
        "paid_component_id": paid,
        "cost_scope": scope,
        "accounting_convention": convention,
        "included_by_component_id": included_by,
        "includes_first_lazy_query": includes_first,
        "source_identity": {
            "run_id": source_identity["run_id"],
            "execution_commit": source_identity["execution_commit"],
            "request_ids": list(request_ids),
        },
        "applicability": {
            "model": applicability["model"],
            "renderer": applicability["renderer"],
            "cache_tier": applicability["cache_tier"],
            "max_model_len": context,
        },
        "time_range": {
            "clock_domain": time_range["clock_domain"],
            "start_marker": time_range["start_marker"],
            "end_marker": time_range["end_marker"],
        },
    }


def absolute_cost(
    value: int | float | None,
    unit: str,
    provenance: str,
    *,
    source: str,
    accounting: Mapping[str, Any] | None = None,
    lower: int | float | None = None,
    upper: int | float | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    normalized = None
    if provenance != "UNKNOWN":
        if accounting is None:
            raise CostSnapshotError("known absolute cost needs accounting")
        normalized = _accounting(accounting)
    elif accounting is not None:
        raise CostSnapshotError("UNKNOWN cost must not claim paid accounting")
    return _measurement(
        value,
        unit,
        provenance,
        source=source,
        metric_kind="ABSOLUTE_COST",
        lower=lower,
        upper=upper,
        reason=reason,
        accounting=normalized,
    )


def signed_delta(
    value: int | float | None,
    unit: str,
    provenance: str,
    *,
    source: str,
    accounting: Mapping[str, Any] | None = None,
    lower: int | float | None = None,
    upper: int | float | None = None,
    reason: str | None = None,
) -> dict[str, Any]:
    normalized = None
    if provenance != "UNKNOWN":
        if accounting is None:
            raise CostSnapshotError("known signed delta needs accounting")
        normalized = _accounting(accounting)
        if normalized["cost_scope"] != "COMPLETE_REQUEST_DELTA":
            raise CostSnapshotError("signed request delta needs COMPLETE_REQUEST_DELTA")
    elif accounting is not None:
        raise CostSnapshotError("UNKNOWN delta must not claim paid accounting")
    return _measurement(
        value,
        unit,
        provenance,
        source=source,
        metric_kind="SIGNED_DELTA",
        lower=lower,
        upper=upper,
        reason=reason,
        accounting=normalized,
    )


def unknown(unit: str, reason: str, *, source: str) -> dict[str, Any]:
    return metric(None, unit, "UNKNOWN", source=source, reason=reason)


def unknown_cost(
    unit: str, reason: str, *, source: str, signed: bool = False
) -> dict[str, Any]:
    builder = signed_delta if signed else absolute_cost
    return builder(None, unit, "UNKNOWN", source=source, reason=reason)


def _candidate_map(selector: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = selector.get("candidates")
    if not isinstance(rows, list):
        raise CostSnapshotError("selector candidates are unavailable")
    output: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("view"), str):
            raise CostSnapshotError("selector candidate is malformed")
        output[str(row["view"])] = row
    expected = {"ORDERED_AFTER_ONLY", "FOLDED_UPDATES_V2", "FULL_LATEST"}
    if set(output) != expected:
        raise CostSnapshotError("selector candidate set is incomplete")
    return output


def _token_metric(row: Mapping[str, Any], field: str, source: str) -> dict[str, Any]:
    value = row.get(field)
    if type(value) is int and value >= 0:
        return metric(value, "tokens", "OBSERVED_DIRECT", source=source)
    return unknown("tokens", f"{field} was not exactly previewed", source=source)


def _cache_tier(row: Mapping[str, Any]) -> dict[str, Any]:
    state = row.get("cache_state")
    if isinstance(state, str) and state.startswith("OBSERVED_"):
        return {
            "value": state,
            "provenance": "OBSERVED_DIRECT",
            "source": "prior exact Owner-bound cache observation",
            "reason": None,
            "observed_at_monotonic_ns": None,
            "observation_identity": None,
            "qualification": "TIER_OBSERVED_BUT_TIMESTAMP_AND_IDENTITY_NOT_EXPORTED",
        }
    return {
        "value": None,
        "provenance": "UNKNOWN",
        "source": "prior exact Owner-bound cache observation",
        "reason": str(state or "cache observation unavailable"),
        "observed_at_monotonic_ns": None,
        "observation_identity": None,
        "qualification": "UNKNOWN_NOT_CURRENT_RESIDENCY_CERTIFICATE",
    }


def _empirical_quality(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {
            "status": "UNKNOWN",
            "qualification_id": None,
            "independent_questions": None,
            "observations": None,
            "error_rate_upper": None,
            "epsilon": 0.05,
            "reason": "NO_APPLICABLE_INDEPENDENT_QUALITY_CALIBRATION",
        }
    status = value.get("status")
    if status not in EMPIRICAL_QUALITY_STATUSES:
        raise CostSnapshotError("empirical quality status is invalid")
    if status == "UNKNOWN":
        if any(
            value.get(field) is not None
            for field in (
                "qualification_id",
                "independent_questions",
                "observations",
                "error_rate_upper",
            )
        ) or not isinstance(value.get("reason"), str) or not value["reason"]:
            raise CostSnapshotError("UNKNOWN empirical quality needs only a reason")
        return {
            "status": status,
            "qualification_id": None,
            "independent_questions": None,
            "observations": None,
            "error_rate_upper": None,
            "epsilon": 0.05,
            "reason": value["reason"],
        }
    qualification_id = value.get("qualification_id")
    independent = value.get("independent_questions")
    observations = value.get("observations")
    upper = value.get("error_rate_upper")
    epsilon = value.get("epsilon")
    if not isinstance(qualification_id, str) or not qualification_id:
        raise CostSnapshotError("empirical qualification_id is required")
    if type(independent) is not int or independent <= 0:
        raise CostSnapshotError("independent_questions must be positive")
    if type(observations) is not int or observations < independent:
        raise CostSnapshotError("observations must cover independent questions")
    upper_number = _number(upper, "error_rate_upper", nonnegative=True)
    epsilon_number = _number(epsilon, "quality epsilon", nonnegative=True)
    if not 0 <= upper_number <= 1 or epsilon_number != 0.05:
        raise CostSnapshotError("empirical quality must preserve epsilon=0.05")
    if status == "QUALIFIED" and upper_number > epsilon_number:
        raise CostSnapshotError("QUALIFIED empirical risk exceeds epsilon")
    if status == "NOT_QUALIFIED" and upper_number <= epsilon_number:
        raise CostSnapshotError("NOT_QUALIFIED empirical risk does not exceed epsilon")
    return {
        "status": status,
        "qualification_id": qualification_id,
        "independent_questions": independent,
        "observations": observations,
        "error_rate_upper": upper_number,
        "epsilon": epsilon_number,
        "reason": value.get("reason"),
    }


_COST_KINDS = {
    "measured_keep_minus_rebase_request_ms": "SIGNED_DELTA",
    "measured_external_load_ms": "ABSOLUTE_COST",
    "measured_remaining_prefill_ms": "ABSOLUTE_COST",
    "cpu_rebase_ms": "ABSOLUTE_COST",
    "first_new_generation_kv_build_ms": "ABSOLUTE_COST",
    "owner_store_gc_incremental_ms": "ABSOLUTE_COST",
}
_DEBT_NAMES = (
    "cpu_rebase_ms",
    "first_new_generation_kv_build_ms",
    "owner_store_gc_incremental_ms",
)
_ATTRIBUTION_NAMES = (
    "measured_external_load_ms",
    "measured_remaining_prefill_ms",
)


def _cost_inputs(
    measured_costs: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    supplied = measured_costs or {}
    extras = set(supplied) - set(_COST_KINDS)
    if extras:
        raise CostSnapshotError("unsupported cost input: " + ",".join(sorted(extras)))
    costs: dict[str, dict[str, Any]] = {}
    for name, kind in _COST_KINDS.items():
        row = supplied.get(name)
        if not isinstance(row, Mapping):
            costs[name] = unknown_cost(
                "ms",
                "no applicable same-identity measurement",
                source="V5 cost calibration boundary",
                signed=kind == "SIGNED_DELTA",
            )
            continue
        builder = signed_delta if kind == "SIGNED_DELTA" else absolute_cost
        costs[name] = builder(
            row.get("value"),
            str(row.get("unit") or "ms"),
            str(row.get("provenance")),
            source=str(row.get("source") or "caller measurement"),
            accounting=(
                row.get("accounting")
                if isinstance(row.get("accounting"), Mapping)
                else None
            ),
            lower=row.get("lower"),
            upper=row.get("upper"),
            reason=row.get("reason"),
        )

    known = [row for row in costs.values() if row["provenance"] != "UNKNOWN"]
    paid = [str(row["accounting"]["paid_component_id"]) for row in known]
    if len(paid) != len(set(paid)):
        raise CostSnapshotError("duplicate paid_component_id in cost snapshot")
    known_ids = set(paid)
    for name in _ATTRIBUTION_NAMES:
        row = costs[name]
        if row["provenance"] == "UNKNOWN":
            continue
        included_by = row["accounting"]["included_by_component_id"]
        if included_by not in known_ids:
            raise CostSnapshotError(
                f"{name} attribution refers to an absent complete request envelope"
            )
    for name in _DEBT_NAMES:
        row = costs[name]
        if row["provenance"] == "UNKNOWN":
            continue
        if row["accounting"]["cost_scope"] != "ONE_TIME_REBASE_DEBT":
            raise CostSnapshotError(f"{name} must be ONE_TIME_REBASE_DEBT")
    delta = costs["measured_keep_minus_rebase_request_ms"]
    if (
        delta["provenance"] != "UNKNOWN"
        and delta["accounting"]["includes_first_lazy_query"]
    ):
        raise CostSnapshotError(
            "steady request delta must exclude the first Lazy query paid in B"
        )
    return costs


def build_snapshot(
    *,
    selector: Mapping[str, Any],
    document: Mapping[str, Any],
    prior_query_monotonic_ns: Sequence[int] = (),
    business_query_contract: Mapping[str, Any] | None = None,
    measured_costs: Mapping[str, Mapping[str, Any]] | None = None,
    empirical_quality: Mapping[str, Any] | None = None,
    observed_at_monotonic_ns: int | None = None,
) -> dict[str, Any]:
    """Build a no-I/O V5 snapshot from already available exact material."""

    started = time.perf_counter_ns()
    observed_at = started if observed_at_monotonic_ns is None else observed_at_monotonic_ns
    if type(observed_at) is not int or observed_at < 0:
        raise CostSnapshotError("observation timestamp must be monotonic nanoseconds")
    history = list(prior_query_monotonic_ns)
    if len(history) > 64 or any(type(value) is not int or value < 0 for value in history):
        raise CostSnapshotError("query history must be a bounded monotonic-ns sequence")
    if history != sorted(history) or any(value > observed_at for value in history):
        raise CostSnapshotError("query history is unordered or from the future")

    rows = _candidate_map(selector)
    selected = selector.get("selected_view")
    if selected not in rows:
        raise CostSnapshotError("selected view is absent from exact candidates")
    rejected = selector.get("rejected_candidates", {})
    selected_rejects = rejected.get(selected, []) if isinstance(rejected, Mapping) else []
    if not isinstance(selected_rejects, list) or any(
        not isinstance(reason, str) for reason in selected_rejects
    ):
        raise CostSnapshotError("selected rejection reasons are malformed")
    structural_eligible = not selected_rejects
    empirical = _empirical_quality(empirical_quality)

    ordered, folded, full = (
        rows["ORDERED_AFTER_ONLY"],
        rows["FOLDED_UPDATES_V2"],
        rows["FULL_LATEST"],
    )
    geometry = {
        "base_tokens": unknown(
            "tokens",
            "stable prefix includes renderer/template framing and is not Base-only",
            source="exact ORDERED preview",
        ),
        "patch_tokens": unknown(
            "tokens",
            "no independent patch-only tokenizer observation was made",
            source="exact ORDERED preview",
        ),
        "ordered_prompt_tokens": _token_metric(
            ordered, "prompt_tokens", "exact DaseR ORDERED preview"
        ),
        "full_prompt_tokens": _token_metric(
            full, "prompt_tokens", "exact DaseR FULL preview"
        ),
        "folded_prompt_tokens": _token_metric(
            folded, "prompt_tokens", "exact DaseR Folded preview"
        ),
        "legal_prefix_tokens": {
            name: _token_metric(
                row, "aligned_prefix_tokens", f"exact DaseR {name} preview"
            )
            for name, row in rows.items()
        },
    }
    intervals_ms = [
        (right - left) / 1_000_000 for left, right in zip(history, history[1:])
    ]
    if business_query_contract is None:
        contract: dict[str, Any] = {
            "status": "UNKNOWN",
            "post_build_steady_queries": None,
            "source": "NO_DECLARED_BUSINESS_QUERY_CONTRACT",
            "accounting_convention": "FIRST_QUERY_IN_B",
        }
    else:
        future = business_query_contract.get(
            "post_build_steady_queries", business_query_contract.get("future_queries")
        )
        contract_id = business_query_contract.get("contract_id")
        if (
            type(future) is not int
            or future < 0
            or not isinstance(contract_id, str)
            or not contract_id
        ):
            raise CostSnapshotError("business query contract is malformed")
        contract = {
            "status": "OBSERVED_DIRECT",
            "post_build_steady_queries": future,
            "source": "CALLER_DECLARED_BUSINESS_CONTRACT",
            "contract_id": contract_id,
            "accounting_convention": "FIRST_QUERY_IN_B",
            "uses_future_trace": False,
        }

    costs = _cost_inputs(measured_costs)
    economic_names = ("measured_keep_minus_rebase_request_ms", *_DEBT_NAMES)
    missing_economic = [
        name for name in economic_names if costs[name]["provenance"] == "UNKNOWN"
    ]
    cache_rows = {name: _cache_tier(row) for name, row in rows.items()}
    cache_current = all(
        row["observed_at_monotonic_ns"] is not None
        and row["observation_identity"] is not None
        for row in cache_rows.values()
        if row["provenance"] != "UNKNOWN"
    )
    blockers: list[str] = []
    if not structural_eligible:
        blockers.append("STRUCTURAL_QUALITY_INELIGIBLE")
    if empirical["status"] == "UNKNOWN":
        blockers.append("EMPIRICAL_QUALITY_UNKNOWN")
    elif empirical["status"] == "NOT_QUALIFIED":
        blockers.append("EMPIRICAL_QUALITY_NOT_QUALIFIED")
    if contract["status"] == "UNKNOWN":
        blockers.append("FUTURE_ACCESS_CONTRACT_UNKNOWN")
    blockers.extend(f"COST_UNKNOWN:{name}" for name in missing_economic)
    if not cache_current:
        blockers.append("CACHE_RESIDENCY_IDENTITY_OR_TIMESTAMP_UNKNOWN")

    action = "KEEP"
    status = "KEEP_UNKNOWN"
    reason = blockers[0] if blockers else "NO_STRICT_MEASURED_BREAK_EVEN"
    economics: dict[str, Any] | None = None
    if structural_eligible and not missing_economic and contract["status"] != "UNKNOWN":
        debt_rows = [costs[name] for name in _DEBT_NAMES]
        debt_point = sum(float(row["value"]) for row in debt_rows)
        debt_lower = sum(
            float(row["lower"] if row["lower"] is not None else row["value"])
            for row in debt_rows
        )
        debt_upper = sum(
            float(row["upper"] if row["upper"] is not None else row["value"])
            for row in debt_rows
        )
        saving = costs["measured_keep_minus_rebase_request_ms"]
        query_count = int(contract["post_build_steady_queries"])
        saving_point = float(saving["value"]) * query_count
        saving_lower = float(
            saving["lower"] if saving["lower"] is not None else saving["value"]
        ) * query_count
        saving_upper = float(
            saving["upper"] if saving["upper"] is not None else saving["value"]
        ) * query_count
        economics = {
            "accounting_convention": "FIRST_QUERY_IN_B",
            "incremental_rebase_point_ms": debt_point,
            "incremental_rebase_lower_ms": debt_lower,
            "incremental_rebase_upper_ms": debt_upper,
            "steady_query_count": query_count,
            "future_saving_point_ms": saving_point,
            "future_saving_lower_ms": saving_lower,
            "future_saving_upper_ms": saving_upper,
            "strict_conservative_margin_ms": saving_lower - debt_upper,
            "request_delta_sign": (
                "REBASE_FASTER"
                if float(saving["value"]) > 0
                else "KEEP_FASTER"
                if float(saving["value"]) < 0
                else "TIE"
            ),
            "attribution_costs_added_to_envelope": False,
        }
        if saving_lower > debt_upper:
            action = "REBASE_LAZY"
            status = "SHADOW_REBASE_DIAGNOSTIC"
            reason = "STRICT_MEASURED_BREAK_EVEN"
        elif saving_upper <= 0:
            status = "KEEP_MEASURED"
            reason = "OBSERVED_KEEP_NOT_SLOWER"
        elif saving_upper <= debt_lower:
            status = "KEEP_MEASURED"
            reason = "NO_MEASURED_BREAK_EVEN"
        else:
            status = "KEEP_UNCERTAIN_INTERVAL"
            reason = "BREAK_EVEN_INTERVAL_OVERLAPS"

    production_quality = structural_eligible and empirical["status"] == "QUALIFIED"
    finished = time.perf_counter_ns()
    return {
        "schema": SCHEMA,
        "qualification": "SHADOW_ONLY_NOT_PRODUCTION_POLICY",
        "decision_axes": {
            "request_representation": selected,
            "maintenance_action": action,
            "independent": True,
        },
        "quality_gate": {
            "structural_eligible": structural_eligible,
            "structural_reasons": list(selected_rejects),
            "empirical": empirical,
            "production_quality_eligible": production_quality,
            "epsilon": 0.05,
        },
        "document_identity": {
            key: document.get(key)
            for key in (
                "tenant_id",
                "doc_id",
                "epoch",
                "generation",
                "revision",
                "sha256",
            )
        },
        "geometry": geometry,
        "cache_state": cache_rows,
        "costs": costs,
        "query_history": {
            "occurred_queries": len(history),
            "recent_arrival_intervals_ms": intervals_ms,
            "history_limit": 64,
            "uses_future_events": False,
            "business_contract": contract,
        },
        "advisor": {
            "action": action,
            "status": status,
            "reason": reason,
            "blocking_reasons": blockers,
            "economics": economics,
            "production_action_allowed": False,
            "recommendation_scope": (
                "QUALITY_QUALIFIED_SHADOW"
                if production_quality
                else "DEVELOPMENT_DIAGNOSTIC_NOT_QUALITY_QUALIFIED"
            ),
            "mutates_native_state": False,
            "production_default_changed": False,
        },
        "observation_monotonic_ns": observed_at,
        "snapshot_cpu_ns": finished - started,
        "extra_tokenization_calls": 0,
        "extra_cache_status_rpc_calls": 0,
    }


__all__ = [
    "ACCOUNTING_CONVENTIONS",
    "COST_SCOPES",
    "CostSnapshotError",
    "PROVENANCE",
    "SCHEMA",
    "absolute_cost",
    "build_snapshot",
    "metric",
    "signed_delta",
    "unknown",
    "unknown_cost",
]
