"""Shadow-only unified decision over *already measured* cost and risk estimates.

This module does not execute native actions or learn quality from future outcomes.
Callers must establish legal projection, owner and context gates independently;
missing or uncalibrated values fail closed.  Never equate fallback with model QA gold.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, isfinite, log
from typing import Any, Mapping

ACTIONS = ("KEEP_ORDERED", "KEEP_FOLDED", "REBASE_LAZY", "REBASE_EAGER", "FULL_SAFE")


@dataclass(frozen=True)
class ActionEstimate:
    action: str
    native_valid: bool
    projection_supported: bool
    owner_fenced: bool
    context_fits: bool
    # Upper confidence bound from independently gold-calibrated development data.
    error_risk_upper: float | None
    # Nonoverlapping, *inclusive* operation envelopes; exclude nested spans.
    maintenance_ms: float | None
    marginal_request_ms: float | None
    off_path_resource_ms: float | None
    hbm_bytes: int | None
    dram_bytes: int | None
    nvme_bytes: int | None


@dataclass(frozen=True)
class State:
    document_id: str
    revision: int
    generation: int
    # Past-only bounded estimate, never actual future query count.
    expected_queries: float | None
    max_error_probability: float
    hbm_budget_bytes: int
    dram_budget_bytes: int
    nvme_budget_bytes: int


def _finite_nonnegative(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and value >= 0


def shadow_decide(state: State, estimates: Mapping[str, ActionEstimate]) -> dict:
    """Return an auditable forecast; do not modify CPU/GPU state.

    `FULL_SAFE` still needs native validity, capacity and complete observed cost;
    its *quality risk* remains UNKNOWN if no independent evidence exists. In that
    case there is no qualified winner, rather than a fictitious safe success.
    """
    if not state.document_id or state.revision < 1 or state.generation < 1:
        raise ValueError("invalid document identity")
    if not _finite_nonnegative(state.max_error_probability) or state.max_error_probability > 1:
        raise ValueError("invalid quality bound")
    if any(not isinstance(b, int) or isinstance(b, bool) or b < 0 for b in (
        state.hbm_budget_bytes, state.dram_budget_bytes, state.nvme_budget_bytes
    )):
        raise ValueError("invalid capacity")
    if set(estimates) != set(ACTIONS):
        raise ValueError("all five candidate estimates must be present")
    rows = []
    feasible = []
    for action in ACTIONS:
        est = estimates[action]
        if est.action != action:
            raise ValueError("mismatched action estimate")
        failures = []
        for name in ("native_valid", "projection_supported", "owner_fenced", "context_fits"):
            if getattr(est, name) is not True:
                failures.append(name)
        if not _finite_nonnegative(est.error_risk_upper) or est.error_risk_upper > 1:
            failures.append("quality_UNKNOWN")
        elif est.error_risk_upper > state.max_error_probability:
            failures.append("quality_bound")
        for name, budget in (("hbm_bytes", state.hbm_budget_bytes),
                             ("dram_bytes", state.dram_budget_bytes),
                             ("nvme_bytes", state.nvme_budget_bytes)):
            value = getattr(est, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                failures.append(name + "_UNKNOWN")
            elif value > budget:
                failures.append(name + "_budget")
        for name in ("maintenance_ms", "marginal_request_ms", "off_path_resource_ms"):
            if not _finite_nonnegative(getattr(est, name)):
                failures.append(name + "_UNKNOWN")
        if not _finite_nonnegative(state.expected_queries):
            failures.append("past_only_horizon_UNKNOWN")
        predicted_ms = None
        if not failures:
            predicted_ms = (est.maintenance_ms + state.expected_queries * est.marginal_request_ms
                            + est.off_path_resource_ms)
            feasible.append((predicted_ms, ACTIONS.index(action), action))
        rows.append({"action": action, "eligible": not failures, "reasons": failures,
                     "predicted_ms": predicted_ms, "error_risk_upper": est.error_risk_upper,
                     "maintenance_ms": est.maintenance_ms, "marginal_request_ms": est.marginal_request_ms,
                     "off_path_resource_ms": est.off_path_resource_ms,
                     "hbm_bytes": est.hbm_bytes, "dram_bytes": est.dram_bytes,
                     "nvme_bytes": est.nvme_bytes})
    choice = min(feasible)[2] if feasible else None
    return {"mode": "SHADOW_ONLY", "document_id": state.document_id,
            "revision": state.revision, "generation": state.generation,
            "expected_queries_past_only": state.expected_queries,
            "chosen_action": choice, "qualification": "QUALIFIED_ESTIMATES" if choice else "UNKNOWN_NO_SAFE_CANDIDATE",
            "candidates": rows}


# EC13 live policies.  The legacy SHADOW_ONLY contract above stays import-compatible
# for EC12 evidence, while all new decisions use the fixed four-action space below.
LIVE_ACTIONS = (
    "KEEP_ORDERED",
    "KEEP_FOLDED",
    "REBASE_LAZY",
    "FULL_CURRENT_NO_REBASE",
)
REBASE_ACTION = "REBASE_LAZY"
KEEP_ACTIONS = ("KEEP_ORDERED", "KEEP_FOLDED", "FULL_CURRENT_NO_REBASE")
RISK_METHOD = "EMPIRICAL_CALIBRATED_UCB"


@dataclass(frozen=True)
class EditMetrics:
    """Observable, pre-decision features defined by the EC13 formula contract."""

    effective_edit_ratio: float
    redundancy: float
    extra_context_ratio: float
    changed_old_tokens: int
    changed_new_tokens: int
    cumulative_changed_tokens: int
    affected_regions: int
    delete_or_negation: bool
    ambiguous_context: bool


def edit_metrics(
    *,
    base_tokens: int,
    latest_tokens: int,
    changed_old_tokens: int,
    changed_new_tokens: int,
    cumulative_changed_tokens: int,
    action_prompt_tokens: int,
    full_prompt_tokens: int,
    affected_regions: int,
    delete_or_negation: bool,
    ambiguous_context: bool,
) -> EditMetrics:
    """Compute effective change, historical redundancy and prompt overhead.

    Insertions contribute through ``changed_new_tokens`` even when the deleted
    span is empty.  These numbers are model features, never action thresholds.
    """

    integer_values = {
        "base_tokens": base_tokens,
        "latest_tokens": latest_tokens,
        "changed_old_tokens": changed_old_tokens,
        "changed_new_tokens": changed_new_tokens,
        "cumulative_changed_tokens": cumulative_changed_tokens,
        "action_prompt_tokens": action_prompt_tokens,
        "full_prompt_tokens": full_prompt_tokens,
        "affected_regions": affected_regions,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in integer_values.values()
    ):
        raise ValueError("edit metrics require nonnegative integer counts")
    if not isinstance(delete_or_negation, bool) or not isinstance(ambiguous_context, bool):
        raise TypeError("edit flags must be boolean")
    effective = changed_old_tokens + changed_new_tokens
    return EditMetrics(
        effective_edit_ratio=effective / max(1, base_tokens + latest_tokens),
        redundancy=max(0.0, 1.0 - effective / max(1, cumulative_changed_tokens)),
        extra_context_ratio=max(0, action_prompt_tokens - full_prompt_tokens)
        / max(1, full_prompt_tokens),
        changed_old_tokens=changed_old_tokens,
        changed_new_tokens=changed_new_tokens,
        cumulative_changed_tokens=cumulative_changed_tokens,
        affected_regions=affected_regions,
        delete_or_negation=delete_or_negation,
        ambiguous_context=ambiguous_context,
    )


def risk_feature_vector(metrics: EditMetrics, *, prompt_tokens: int) -> tuple[float, ...]:
    """Return the frozen low-dimensional risk feature vector from the contract."""

    if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int) or prompt_tokens < 0:
        raise ValueError("prompt_tokens must be a nonnegative integer")
    return (
        1.0,
        metrics.effective_edit_ratio,
        log(1.0 + metrics.extra_context_ratio),
        log(1.0 + metrics.affected_regions),
        metrics.redundancy,
        float(metrics.delete_or_negation),
        float(metrics.ambiguous_context),
        log(1.0 + prompt_tokens),
    )


@dataclass(frozen=True)
class CostInterval:
    point: float | None
    lower: float | None
    upper: float | None

    def valid(self) -> bool:
        return (
            _finite_nonnegative(self.point)
            and _finite_nonnegative(self.lower)
            and _finite_nonnegative(self.upper)
            and self.lower <= self.point <= self.upper
        )


@dataclass(frozen=True)
class LiveActionEstimate:
    """One action calibrated from real native/cache measurements.

    ``maintenance`` excludes Lazy first-build work.  ``first_excess`` contains
    the one cold request excess relative to ``warm_request``.  An Eager profile
    that has already put build in maintenance must set first excess to zero.
    """

    action: str
    native_valid: bool
    projection_supported: bool
    owner_fenced: bool
    context_fits: bool
    risk_upper: float | None
    risk_method: str | None
    maintenance: CostInterval
    warm_request: CostInterval
    first_excess: CostInterval
    eviction_penalty: CostInterval
    transition_peak_hbm_bytes: int | None
    transition_peak_dram_bytes: int | None
    transition_peak_nvme_bytes: int | None
    # Audit-only allocator figures.  They are not substituted for unique live
    # blocks + staging in the transition peak gate.
    hbm_reserved_bytes: int | None = None
    current_cache_legal_and_ready: bool = False
    build_already_in_maintenance: bool = False
    source: str = "UNKNOWN"


@dataclass(frozen=True)
class QARState:
    document_id: str
    document_epoch: int
    revision: int
    generation: int
    content_sha256: str
    pending_requests: int
    query_rate_per_second: float | None
    update_rate_per_second: float | None
    horizon_seconds: float = 60.0
    epsilon: float = 0.05
    hbm_budget_bytes: int = 0
    dram_budget_bytes: int = 0
    nvme_budget_bytes: int = 0


@dataclass(frozen=True)
class QRentState:
    epoch: str
    debt_ms: float = 0.0


QSTOP2_EVENTS = ("query", "edit", "eligible_compaction")


@dataclass(frozen=True)
class QStop2Node:
    """One explicit pre-decision successor state in the bounded QSTOP graph.

    The node carries estimates conditioned on its own chain/cache/maintenance
    state.  ``transitions`` names the next node for every action/event pair;
    it must be built from frozen past calibration or a currently queued,
    source-bound SST opportunity, never from the evaluated future trace.
    Components listed in ``paid_components`` must be zero in this node's
    estimate, which makes accidental maintenance/build double charging fail
    closed instead of relying on a comment in the runner.
    """

    state_id: str
    estimates: Mapping[str, LiveActionEstimate]
    pending_requests: int
    elapsed_seconds: float
    generation_delta: int
    chain_length: int
    cache_state: str
    lazy_build_pending: bool
    maintenance_source: str
    eligible_compaction: bool
    paid_components: Mapping[str, tuple[str, ...]]
    transitions: Mapping[str, Mapping[str, str]]


@dataclass(frozen=True)
class QStop2Calibration:
    """Frozen, past-only, explicit state graph for at most two events."""

    calibration_id: str
    source: str
    past_only: bool
    event_probabilities: Mapping[str, float]
    root_state_id: str
    states: Mapping[str, QStop2Node]
    terminal_horizon_seconds: float


def _validate_live_state(state: QARState) -> None:
    if (
        not state.document_id
        or state.document_epoch < 1
        or state.revision < 1
        or state.generation < 1
        or len(state.content_sha256) != 64
        or any(character not in "0123456789abcdef" for character in state.content_sha256.lower())
    ):
        raise ValueError("invalid source-bound document identity")
    if state.pending_requests not in (0, 1):
        raise ValueError("pending_requests must be 0 or 1 in the first implementation")
    for name, value in (
        ("query_rate_per_second", state.query_rate_per_second),
        ("update_rate_per_second", state.update_rate_per_second),
    ):
        if value is not None and not _finite_nonnegative(value):
            raise ValueError(f"{name} must be finite and nonnegative or UNKNOWN")
    if not _finite_nonnegative(state.horizon_seconds) or state.horizon_seconds <= 0:
        raise ValueError("horizon must be finite and positive")
    if not _finite_nonnegative(state.epsilon) or state.epsilon > 1:
        raise ValueError("epsilon must be within [0, 1]")
    for value in (state.hbm_budget_bytes, state.dram_budget_bytes, state.nvme_budget_bytes):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("tier budgets must be nonnegative integers")


def poisson_horizon(
    query_rate_per_second: float,
    update_rate_per_second: float,
    horizon_seconds: float,
    *,
    pending_requests: int,
) -> dict[str, float]:
    """Compute the frozen QAR arrival approximation without reading future events."""

    for value in (query_rate_per_second, update_rate_per_second, horizon_seconds):
        if not _finite_nonnegative(value):
            raise ValueError("arrival inputs must be finite and nonnegative")
    if horizon_seconds < 0 or pending_requests not in (0, 1):
        raise ValueError("invalid horizon or pending request count")
    lam, mu, horizon = query_rate_per_second, update_rate_per_second, horizon_seconds
    future = lam * horizon if mu == 0 else lam * (1.0 - exp(-mu * horizon)) / mu
    denominator = lam + mu
    p_query = (
        0.0
        if denominator == 0
        else lam / denominator * (1.0 - exp(-denominator * horizon))
    )
    return {
        "future_queries": future,
        "total_queries": float(pending_requests) + future,
        "future_query_probability": p_query,
        "first_probability": 1.0 if pending_requests else p_query,
    }


def _live_gate_failures(
    state: QARState, estimate: LiveActionEstimate
) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    for name in ("native_valid", "projection_supported", "owner_fenced", "context_fits"):
        if getattr(estimate, name) is not True:
            failures.append(name)
    if estimate.risk_method != RISK_METHOD or not _finite_nonnegative(estimate.risk_upper):
        failures.append("risk_UNKNOWN")
    elif estimate.risk_upper > 1:
        failures.append("risk_INVALID")
    elif estimate.risk_upper > state.epsilon:
        failures.append("risk_bound")
    for name, budget in (
        ("transition_peak_hbm_bytes", state.hbm_budget_bytes),
        ("transition_peak_dram_bytes", state.dram_budget_bytes),
        ("transition_peak_nvme_bytes", state.nvme_budget_bytes),
    ):
        value = getattr(estimate, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            failures.append(name + "_UNKNOWN")
        elif value > budget:
            failures.append(name + "_budget")
    accounting_failures: list[str] = []
    if estimate.current_cache_legal_and_ready and estimate.first_excess.point != 0:
        accounting_failures.append("hot_cache_first_excess_nonzero")
    if estimate.build_already_in_maintenance and estimate.first_excess.point != 0:
        accounting_failures.append("duplicate_build_accounting")
    for name in ("maintenance", "warm_request", "first_excess", "eviction_penalty"):
        if not getattr(estimate, name).valid():
            accounting_failures.append(name + "_UNKNOWN_OR_INVALID")
    return failures, accounting_failures


def _qar_cost(
    estimate: LiveActionEstimate, horizon: Mapping[str, float]
) -> tuple[float, float, float]:
    n_total = horizon["total_queries"]
    p_first = horizon["first_probability"]
    point = (
        estimate.maintenance.point
        + n_total * estimate.warm_request.point
        + p_first * estimate.first_excess.point
        + estimate.eviction_penalty.point
    )
    lower = (
        estimate.maintenance.lower
        + n_total * estimate.warm_request.lower
        + p_first * estimate.first_excess.lower
        + estimate.eviction_penalty.lower
    )
    upper = (
        estimate.maintenance.upper
        + n_total * estimate.warm_request.upper
        + p_first * estimate.first_excess.upper
        + estimate.eviction_penalty.upper
    )
    return point, lower, upper


def qar_decide(
    state: QARState, estimates: Mapping[str, LiveActionEstimate]
) -> dict[str, Any]:
    """Apply the fixed QAR formula and common quality/space feasibility gate."""

    _validate_live_state(state)
    if set(estimates) != set(LIVE_ACTIONS):
        raise ValueError("all and only the four EC13 live actions are required")
    rates_known = state.query_rate_per_second is not None and state.update_rate_per_second is not None
    horizon = (
        poisson_horizon(
            state.query_rate_per_second,
            state.update_rate_per_second,
            state.horizon_seconds,
            pending_requests=state.pending_requests,
        )
        if rates_known
        else None
    )
    rows: list[dict[str, Any]] = []
    gate_feasible: list[str] = []
    economic: dict[str, tuple[float, float, float]] = {}
    for action in LIVE_ACTIONS:
        estimate = estimates[action]
        if estimate.action != action:
            raise ValueError("mismatched live action estimate")
        gates, accounting = _live_gate_failures(state, estimate)
        if not gates:
            gate_feasible.append(action)
        if not gates and not accounting and horizon is not None:
            economic[action] = _qar_cost(estimate, horizon)
        rows.append(
            {
                "action": action,
                "feasible": not gates,
                "gate_rejections": gates,
                "accounting_rejections": accounting,
                "risk_upper": estimate.risk_upper,
                "risk_method": estimate.risk_method,
                "cost_point_ms": None,
                "cost_lower_ms": None,
                "cost_upper_ms": None,
                "transition_peak_hbm_bytes": estimate.transition_peak_hbm_bytes,
                "transition_peak_dram_bytes": estimate.transition_peak_dram_bytes,
                "transition_peak_nvme_bytes": estimate.transition_peak_nvme_bytes,
                "hbm_reserved_bytes_audit_only": estimate.hbm_reserved_bytes,
                "measurement_source": estimate.source,
            }
        )
    by_action = {row["action"]: row for row in rows}
    for action, values in economic.items():
        by_action[action]["cost_point_ms"] = values[0]
        by_action[action]["cost_lower_ms"] = values[1]
        by_action[action]["cost_upper_ms"] = values[2]

    feasible_rebase = REBASE_ACTION in gate_feasible
    feasible_keeps = [action for action in KEEP_ACTIONS if action in gate_feasible]
    choice: str | None = None
    trigger = "NO_QUALIFIED_ACTION"
    # The shared quality/capacity gate dominates economics.  A sole qualified
    # Rebase must not wait for a forecast or rent threshold.
    if feasible_rebase and not feasible_keeps:
        choice, trigger = REBASE_ACTION, "QUALITY_OR_CAPACITY_GATE"
    elif not gate_feasible:
        pass
    elif not economic:
        if feasible_keeps:
            choice, trigger = feasible_keeps[0], "ECONOMIC_ESTIMATE_UNKNOWN_KEEP"
    else:
        economic_keeps = [action for action in feasible_keeps if action in economic]
        best_keep = min(economic_keeps, key=lambda action: (economic[action][0], LIVE_ACTIONS.index(action))) if economic_keeps else None
        best = min(economic, key=lambda action: (economic[action][0], LIVE_ACTIONS.index(action)))
        if best == REBASE_ACTION and best_keep is not None:
            if economic[REBASE_ACTION][2] < economic[best_keep][1]:
                choice, trigger = REBASE_ACTION, "ECONOMIC_INTERVAL_DOMINANCE"
            else:
                choice, trigger = best_keep, "INTERVAL_OVERLAP_KEEP"
        else:
            choice, trigger = best, "MINIMUM_QUALIFIED_COST"
    return {
        "schema": "rockskv.ec13.qar-decision.v1",
        "mode": "QAR_LIVE_CANDIDATE",
        "source_identity": {
            "document_id": state.document_id,
            "document_epoch": state.document_epoch,
            "revision": state.revision,
            "generation": state.generation,
            "sha256": state.content_sha256,
        },
        "epsilon": state.epsilon,
        "horizon_seconds": state.horizon_seconds,
        "pending_requests": state.pending_requests,
        "arrival_forecast": horizon,
        "chosen_action": choice,
        "trigger": trigger,
        "candidates": rows,
    }


def qrent_decide(
    state: QARState,
    estimates: Mapping[str, LiveActionEstimate],
    rent: QRentState,
    *,
    cost_epoch: str,
) -> tuple[dict[str, Any], QRentState]:
    """Use accrued, already-arrived query rent without forecasting future count."""

    _validate_live_state(state)
    if set(estimates) != set(LIVE_ACTIONS):
        raise ValueError("all and only the four EC13 live actions are required")
    if not cost_epoch:
        raise ValueError("cost_epoch is required")
    if not _finite_nonnegative(rent.debt_ms):
        raise ValueError("rent debt must be finite and nonnegative")
    debt = rent.debt_ms if rent.epoch == cost_epoch else 0.0
    reset_reason = None if rent.epoch == cost_epoch else "COST_EPOCH_CHANGED"
    rows = []
    feasible: list[str] = []
    accounting_ok: list[str] = []
    for action in LIVE_ACTIONS:
        estimate = estimates[action]
        if estimate.action != action:
            raise ValueError("mismatched live action estimate")
        gates, accounting = _live_gate_failures(state, estimate)
        if not gates:
            feasible.append(action)
        if not gates and not accounting:
            accounting_ok.append(action)
        rows.append({"action": action, "feasible": not gates, "gate_rejections": gates,
                     "accounting_rejections": accounting})
    feasible_keeps = [action for action in KEEP_ACTIONS if action in accounting_ok]
    rebase = estimates[REBASE_ACTION]
    choice: str | None = None
    trigger = "NO_QUALIFIED_ACTION"
    delta = 0.0
    buy_upper: float | None = None
    if REBASE_ACTION in feasible and not [a for a in KEEP_ACTIONS if a in feasible]:
        choice, trigger = REBASE_ACTION, "QUALITY_OR_CAPACITY_GATE"
        debt = 0.0
    elif feasible_keeps and REBASE_ACTION in accounting_ok:
        best_keep = min(
            feasible_keeps,
            key=lambda action: (estimates[action].warm_request.point, LIVE_ACTIONS.index(action)),
        )
        keep = estimates[best_keep]
        delta = max(0.0, keep.warm_request.point - rebase.warm_request.point)
        delta_lower = max(0.0, keep.warm_request.lower - rebase.warm_request.upper)
        buy_upper = (
            rebase.maintenance.upper
            + rebase.first_excess.upper
            + rebase.eviction_penalty.upper
        )
        if state.pending_requests == 0:
            choice, trigger = best_keep, "NO_ARRIVED_QUERY"
        elif delta_lower <= 0:
            debt = 0.0
            reset_reason = "NONPOSITIVE_CONSERVATIVE_RENT"
            choice, trigger = best_keep, "NO_POSITIVE_RENT"
        elif debt + delta >= buy_upper:
            choice, trigger = REBASE_ACTION, "ACCRUED_RENT_REACHED_BUY_UPPER"
            debt = 0.0
        else:
            choice, trigger = best_keep, "RENT_BELOW_BUY_UPPER"
            debt += delta
    elif feasible_keeps:
        choice, trigger = feasible_keeps[0], "REBASE_COST_UNKNOWN_KEEP"
    result = {
        "schema": "rockskv.ec13.qrent-decision.v1",
        "mode": "QRENT_LIVE_CANDIDATE",
        "source_identity": {
            "document_id": state.document_id,
            "document_epoch": state.document_epoch,
            "revision": state.revision,
            "generation": state.generation,
            "sha256": state.content_sha256,
        },
        "pending_requests": state.pending_requests,
        "debt_before_ms": rent.debt_ms if rent.epoch == cost_epoch else 0.0,
        "current_predicted_rent_ms": delta,
        "buy_upper_ms": buy_upper,
        "debt_after_ms": debt,
        "debt_reset_reason": reset_reason,
        "chosen_action": choice,
        "trigger": trigger,
        "candidates": rows,
    }
    return result, QRentState(cost_epoch, debt)


def _qstop2_action_interval(
    estimate: LiveActionEstimate, *, pending_requests: int
) -> tuple[float, float, float]:
    """Count one current event without double-counting nested async spans."""

    multiplier = float(pending_requests)
    return (
        estimate.maintenance.point
        + multiplier * (estimate.warm_request.point + estimate.first_excess.point)
        + estimate.eviction_penalty.point,
        estimate.maintenance.lower
        + multiplier * (estimate.warm_request.lower + estimate.first_excess.lower)
        + estimate.eviction_penalty.lower,
        estimate.maintenance.upper
        + multiplier * (estimate.warm_request.upper + estimate.first_excess.upper)
        + estimate.eviction_penalty.upper,
    )


def qstop2_decide(
    state: QARState,
    estimates: Mapping[str, LiveActionEstimate],
    calibration: QStop2Calibration,
) -> dict[str, Any]:
    """Evaluate an explicit past-only successor graph for at most two events.

    Unlike the EC19 stationary lattice, every reachable node has its own
    chain/cache/maintenance state, estimates and remaining horizon.  Unknown
    risk/capacity/cost at any positive-probability node fails the candidate
    closed.  The evaluated future trace is never consulted.
    """

    _validate_live_state(state)
    if set(estimates) != set(LIVE_ACTIONS):
        raise ValueError("all and only the four EC13 live actions are required")
    if (
        not calibration.calibration_id
        or not calibration.source
        or calibration.source == "UNKNOWN"
        or calibration.past_only is not True
    ):
        raise ValueError("QSTOP-2 requires an identified past-only calibration")
    if (
        not _finite_nonnegative(calibration.terminal_horizon_seconds)
        or calibration.terminal_horizon_seconds <= 0
    ):
        raise ValueError("QSTOP-2 terminal horizon must be positive")
    probabilities = calibration.event_probabilities
    if set(probabilities) != set(QSTOP2_EVENTS):
        raise ValueError("QSTOP-2 requires exactly the three frozen event probabilities")
    if any(not _finite_nonnegative(probabilities[event]) for event in QSTOP2_EVENTS):
        raise ValueError("QSTOP-2 event probabilities must be finite and nonnegative")
    if abs(sum(probabilities.values()) - 1.0) > 1e-9:
        raise ValueError("QSTOP-2 event probabilities must sum to one")
    if not calibration.root_state_id or calibration.root_state_id not in calibration.states:
        raise ValueError("QSTOP-2 root state is missing")
    root = calibration.states[calibration.root_state_id]
    if dict(root.estimates) != dict(estimates):
        raise ValueError("QSTOP-2 root estimates differ from the live decision estimates")
    if root.pending_requests != state.pending_requests:
        raise ValueError("QSTOP-2 root pending request count differs from live state")

    allowed_cache_states = {"COLD", "APC_HOT", "L1_HOT", "L2_ONLY", "UNKNOWN"}

    def validate_node(node: QStop2Node) -> None:
        if node.state_id not in calibration.states or calibration.states[node.state_id] != node:
            raise ValueError("QSTOP-2 node id is not canonical in the state graph")
        if set(node.estimates) != set(LIVE_ACTIONS):
            raise ValueError("QSTOP-2 node must contain four action estimates")
        if node.pending_requests not in (0, 1):
            raise ValueError("QSTOP-2 node pending_requests must be 0 or 1")
        if not _finite_nonnegative(node.elapsed_seconds):
            raise ValueError("QSTOP-2 node elapsed time must be finite and nonnegative")
        if (
            isinstance(node.generation_delta, bool)
            or not isinstance(node.generation_delta, int)
            or node.generation_delta < 0
            or isinstance(node.chain_length, bool)
            or not isinstance(node.chain_length, int)
            or node.chain_length < 0
        ):
            raise ValueError("QSTOP-2 node generation/chain state is invalid")
        if node.cache_state not in allowed_cache_states:
            raise ValueError("QSTOP-2 node cache state is invalid")
        if not node.state_id or not node.maintenance_source:
            raise ValueError("QSTOP-2 node requires state and maintenance provenance")
        if node.cache_state == "APC_HOT" and node.lazy_build_pending:
            raise ValueError("hot APC state cannot still have a Lazy build pending")
        for action in LIVE_ACTIONS:
            estimate = node.estimates[action]
            if estimate.action != action:
                raise ValueError("mismatched QSTOP-2 transition action")
        for action, components in node.paid_components.items():
            if action not in LIVE_ACTIONS:
                raise ValueError("QSTOP-2 paid component names an unknown action")
            for component in components:
                if component not in {"maintenance", "first_excess", "eviction_penalty"}:
                    raise ValueError("QSTOP-2 paid component is unknown")
                interval = getattr(node.estimates[action], component)
                if not interval.valid() or any(
                    value != 0.0 for value in (interval.point, interval.lower, interval.upper)
                ):
                    raise ValueError(
                        "QSTOP-2 already-paid component must be zero in successor estimate"
                    )

    for node in calibration.states.values():
        validate_node(node)

    # Validate only the two-event reachable graph.  Terminal nodes may have no
    # outgoing edges; every evaluated decision node must be complete.
    frontier = [(calibration.root_state_id, 2)]
    seen: set[tuple[str, int]] = set()
    while frontier:
        node_id, depth = frontier.pop()
        if (node_id, depth) in seen:
            continue
        seen.add((node_id, depth))
        node = calibration.states[node_id]
        if depth == 0:
            continue
        if set(node.transitions) != set(LIVE_ACTIONS):
            raise ValueError("QSTOP-2 decision node must transition every action")
        for action in LIVE_ACTIONS:
            by_event = node.transitions[action]
            if set(by_event) != set(QSTOP2_EVENTS):
                raise ValueError("QSTOP-2 decision node must transition every event")
            for event in QSTOP2_EVENTS:
                target_id = by_event[event]
                if target_id not in calibration.states:
                    raise ValueError("QSTOP-2 transition targets an unknown state")
                target = calibration.states[target_id]
                if target.elapsed_seconds < node.elapsed_seconds:
                    raise ValueError("QSTOP-2 elapsed time cannot run backwards")
                expected_pending = 1 if event == "query" else 0
                if target.pending_requests != expected_pending:
                    raise ValueError("QSTOP-2 event/pending request state mismatch")
                if event == "eligible_compaction" and not target.eligible_compaction:
                    raise ValueError(
                        "QSTOP-2 compaction event must lead to a qualified real opportunity state"
                    )
                frontier.append((target_id, depth - 1))

    rates_known = (
        state.query_rate_per_second is not None
        and state.update_rate_per_second is not None
    )
    if not rates_known:
        return {
            "schema": "rockskv.ec20.qstop2-decision.v2",
            "mode": "QSTOP2_EXPLICIT_STATE_GRAPH",
            "qualification": "UNKNOWN_EVENT_HORIZON",
            "chosen_action": None,
            "future_trace_read": False,
            "calibration_id": calibration.calibration_id,
            "candidates": [],
        }

    visited: set[str] = set()

    def node_live_state(node: QStop2Node) -> QARState:
        # Future SHA/revision contents are deliberately not invented or used by
        # gates.  Predicted generation/chain/cache state is carried separately
        # in QStop2Node and exposed in the decision audit.
        return replace(state, pending_requests=node.pending_requests)

    def eligible_rows(node: QStop2Node) -> dict[str, tuple[float, float, float]]:
        values: dict[str, tuple[float, float, float]] = {}
        local_state = node_live_state(node)
        for action in LIVE_ACTIONS:
            estimate = node.estimates[action]
            gates, accounting = _live_gate_failures(local_state, estimate)
            if not gates and not accounting:
                values[action] = _qstop2_action_interval(
                    estimate, pending_requests=node.pending_requests
                )
        return values

    def terminal(node: QStop2Node) -> tuple[float, float, float] | None:
        remaining = max(
            0.0, calibration.terminal_horizon_seconds - node.elapsed_seconds
        )
        terminal_horizon = poisson_horizon(
            state.query_rate_per_second,
            state.update_rate_per_second,
            remaining,
            pending_requests=node.pending_requests,
        )
        candidates = []
        for action in eligible_rows(node):
            point, lower, upper = _qar_cost(node.estimates[action], terminal_horizon)
            candidates.append((point, lower, upper, LIVE_ACTIONS.index(action)))
        if not candidates:
            return None
        point, lower, upper, _ = min(candidates)
        return point, lower, upper

    def value(
        node_id: str, depth: int
    ) -> tuple[tuple[float, float, float] | None, dict[str, tuple[float, float, float]]]:
        node = calibration.states[node_id]
        visited.add(node_id)
        if depth == 0:
            return terminal(node), {}
        action_values: dict[str, tuple[float, float, float]] = {}
        for action, immediate in eligible_rows(node).items():
            future = [0.0, 0.0, 0.0]
            valid = True
            for event in QSTOP2_EVENTS:
                probability = probabilities[event]
                if probability == 0:
                    continue
                next_value, _ = value(node.transitions[action][event], depth - 1)
                if next_value is None:
                    valid = False
                    break
                for index in range(3):
                    future[index] += probability * next_value[index]
            if valid:
                action_values[action] = tuple(
                    immediate[index] + future[index] for index in range(3)
                )
        if not action_values:
            return None, {}
        best_action = min(
            action_values,
            key=lambda action: (action_values[action][0], LIVE_ACTIONS.index(action)),
        )
        return action_values[best_action], action_values

    _, top = value(calibration.root_state_id, 2)
    choice: str | None = None
    trigger = "NO_QUALIFIED_TWO_EVENT_ACTION"
    if top:
        best = min(top, key=lambda action: (top[action][0], LIVE_ACTIONS.index(action)))
        keeps = [action for action in KEEP_ACTIONS if action in top]
        if best == REBASE_ACTION and keeps:
            best_keep = min(
                keeps,
                key=lambda action: (top[action][0], LIVE_ACTIONS.index(action)),
            )
            if top[REBASE_ACTION][2] < top[best_keep][1]:
                choice, trigger = REBASE_ACTION, "TWO_EVENT_INTERVAL_DOMINANCE"
            else:
                choice, trigger = best_keep, "TWO_EVENT_INTERVAL_OVERLAP_KEEP"
        else:
            choice, trigger = best, "TWO_EVENT_MINIMUM_QUALIFIED_COST"
    return {
        "schema": "rockskv.ec20.qstop2-decision.v2",
        "mode": "QSTOP2_EXPLICIT_STATE_GRAPH",
        "qualification": "QUALIFIED_PAST_ONLY_STATE_GRAPH" if choice else "UNKNOWN_NO_SAFE_CANDIDATE",
        "source_identity": {
            "document_id": state.document_id,
            "document_epoch": state.document_epoch,
            "revision": state.revision,
            "generation": state.generation,
            "sha256": state.content_sha256,
        },
        "depth": 2,
        "future_trace_read": False,
        "calibration_id": calibration.calibration_id,
        "calibration_source": calibration.source,
        "event_probabilities_past_only": dict(probabilities),
        "terminal_model": "FROZEN_QAR_RESIDUAL",
        "terminal_horizon_seconds": calibration.terminal_horizon_seconds,
        "root_state_id": calibration.root_state_id,
        "visited_state_ids": sorted(visited),
        "state_audit": {
            node_id: {
                "pending_requests": calibration.states[node_id].pending_requests,
                "elapsed_seconds": calibration.states[node_id].elapsed_seconds,
                "generation_delta": calibration.states[node_id].generation_delta,
                "chain_length": calibration.states[node_id].chain_length,
                "cache_state": calibration.states[node_id].cache_state,
                "lazy_build_pending": calibration.states[node_id].lazy_build_pending,
                "maintenance_source": calibration.states[node_id].maintenance_source,
                "eligible_compaction": calibration.states[node_id].eligible_compaction,
                "paid_components": {
                    action: list(components)
                    for action, components in calibration.states[node_id].paid_components.items()
                },
            }
            for node_id in sorted(visited)
        },
        "chosen_action": choice,
        "trigger": trigger,
        "candidates": [
            {
                "action": action,
                "cost_point_ms": top[action][0],
                "cost_lower_ms": top[action][1],
                "cost_upper_ms": top[action][2],
                "successor_state_ids": dict(root.transitions[action]),
            }
            for action in LIVE_ACTIONS
            if action in top
        ],
    }
