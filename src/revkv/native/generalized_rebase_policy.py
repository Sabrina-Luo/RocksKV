"""Generalized, evidence-bounded average-cost Rebase research policy.

This module implements the V9 research contract without changing the production
QAR/QRENT/QSTOP-2 paths.  It deliberately separates three concerns:

* :func:`generalized_average_cost` enumerates every *observed* renewable-cycle
  candidate.  It makes no linearity or monotonicity assumption.
* :func:`historical_age_cost_curve` turns request records into age-stratified
  distributions, but only inside one exact model/renderer/tier/READY stratum.
* :func:`generalized_policy_decision` is a fail-closed maintenance-opportunity
  decision.  It never executes Native work and never reads future events.

The cost identity is ``J(k+1)-J(k)=(c(k)-J(k))/(k+1)`` where
``c(i)=q*L(i)+S(i)``.  ``NEVER`` is not treated as an infinite renewable
cycle.  Missing values, mixed units and unsupported future ages stay UNKNOWN;
none is silently replaced by zero.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from statistics import fmean, median
from typing import Any, Iterable, Mapping, Sequence


SCHEMA = "rockskv.industrial.workload-v9.generalized-average-cost.v1"
HISTORY_SCHEMA = "rockskv.industrial.workload-v9.age-cost-history.v1"
DECISION_SCHEMA = "rockskv.industrial.workload-v9.generalized-decision.v1"
BOUNDED_GAIN_SCHEMA = "rockskv.industrial.workload-v10.bounded-gain-decision.v2"
RENEWAL_PLAN_SCHEMA = "rockskv.industrial.workload-v11.renewal-period-plan.v1"
RENEWAL_DECISION_SCHEMA = "rockskv.industrial.workload-v11.renewal-period-decision.v1"
ONLINE_STATE_PLAN_SCHEMA = "rockskv.industrial.workload-v14.online-state-plan.v1"
ONLINE_STATE_DECISION_SCHEMA = "rockskv.industrial.workload-v14.online-state-decision.v1"
PAST_REVISIT_SCHEMA = "rockskv.industrial.workload-v16.past-revisit-admission.v1"
STABLE_PERIOD_PLAN_SCHEMA = (
    "rockskv.industrial.workload-v17.stable-period-plan.v1"
)
STABLE_PERIOD_DECISION_SCHEMA = (
    "rockskv.industrial.workload-v17.stable-period-decision.v1"
)
COST_OBJECTIVE_MODES = {
    "FOREGROUND_ONLY",
    "SERIAL_SETTLED_BUSINESS_WALL",
    "PRICED_RESOURCE_COST",
}
FIRST_QUERY_CONVENTIONS = {"FIRST_QUERY_IN_B", "FIRST_QUERY_IN_D"}
MODES = {
    "GENERALIZED_AVERAGE_COST_SHADOW",
    "GENERALIZED_AVERAGE_COST_EXECUTE_EXPERIMENTAL",
}
ESTIMATE_STATUSES = {
    "OBSERVED_DIRECT",
    "DERIVED_WITH_PROOF",
    "CALIBRATED_WITH_ERROR",
    "CONDITIONAL_CANCELLATION",
    "CONSERVATIVE_BOUND",
    "UNKNOWN",
    "NOT_APPLICABLE",
}
UNKNOWN_REASONS = {
    "UNKNOWN_B",
    "UNKNOWN_COST_CURVE",
    "UNKNOWN_QUERY_RATE",
    "UNKNOWN_TIER",
    "UNKNOWN_RESOURCE_UNIT",
    "UNKNOWN_QUALITY",
    "UNKNOWN_REGENERATION_ASSUMPTION",
    "UNKNOWN_FUTURE_AGE_SUPPORT",
    "UNKNOWN_READY",
    "UNKNOWN_OWNER_OR_NATIVE",
    "UNKNOWN_CAPACITY",
    "UNKNOWN_SELECTOR_IDENTITY",
    "UNKNOWN_SAMPLE_SUPPORT",
}


class GeneralizedPolicyError(ValueError):
    """Raised when evidence violates the V9 accounting contract."""


def _number(value: Any, field: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeneralizedPolicyError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0):
        qualifier = " finite and nonnegative" if nonnegative else " finite"
        raise GeneralizedPolicyError(f"{field} must be{qualifier}")
    return result


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise GeneralizedPolicyError(f"{field} must be a positive integer")
    return value


def _nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GeneralizedPolicyError(f"{field} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class ScalarEstimate:
    """One cost estimate with an explicit unit and evidence interval."""

    point: float | None
    lower: float | None
    upper: float | None
    unit: str
    status: str
    source: str
    sample_count: int
    unknown_reason: str | None = None

    def validate(self, field: str) -> None:
        if self.status not in ESTIMATE_STATUSES:
            raise GeneralizedPolicyError(f"{field}.status is unsupported")
        if not self.unit or not self.source:
            raise GeneralizedPolicyError(f"{field} requires unit and source")
        _nonnegative_int(self.sample_count, f"{field}.sample_count")
        if self.status in {"UNKNOWN", "NOT_APPLICABLE"}:
            if any(value is not None for value in (self.point, self.lower, self.upper)):
                raise GeneralizedPolicyError(f"{field} UNKNOWN cannot carry numbers")
            if not self.unknown_reason:
                raise GeneralizedPolicyError(f"{field} UNKNOWN requires a reason")
            return
        point = _number(self.point, f"{field}.point", nonnegative=True)
        lower = _number(self.lower, f"{field}.lower", nonnegative=True)
        upper = _number(self.upper, f"{field}.upper", nonnegative=True)
        if not lower <= point <= upper:
            raise GeneralizedPolicyError(f"{field} bounds do not contain point")
        if self.sample_count < 1:
            raise GeneralizedPolicyError(f"{field} numeric estimate needs samples")

    @property
    def known(self) -> bool:
        return self.status not in {"UNKNOWN", "NOT_APPLICABLE"}


def observed_estimate(
    value: float,
    *,
    unit: str,
    source: str,
    sample_count: int = 1,
    lower: float | None = None,
    upper: float | None = None,
    status: str = "OBSERVED_DIRECT",
) -> ScalarEstimate:
    point = _number(value, "value", nonnegative=True)
    estimate = ScalarEstimate(
        point=point,
        lower=point if lower is None else float(lower),
        upper=point if upper is None else float(upper),
        unit=unit,
        status=status,
        source=source,
        sample_count=sample_count,
    )
    estimate.validate("estimate")
    return estimate


def unknown_estimate(*, unit: str, source: str, reason: str) -> ScalarEstimate:
    if reason not in UNKNOWN_REASONS:
        raise GeneralizedPolicyError("unknown estimate requires a canonical reason")
    estimate = ScalarEstimate(
        point=None,
        lower=None,
        upper=None,
        unit=unit,
        status="UNKNOWN",
        source=source,
        sample_count=0,
        unknown_reason=reason,
    )
    estimate.validate("estimate")
    return estimate


@dataclass(frozen=True)
class AgeCostEstimate:
    """Query and non-query cost at one business-Revision age."""

    age: int
    query_cost: ScalarEstimate
    non_query_cost: ScalarEstimate
    selected_views: tuple[str, ...] = ()
    cache_tier: str = "UNKNOWN"
    ready_state: str = "UNKNOWN"

    def validate(self) -> None:
        _nonnegative_int(self.age, "age")
        self.query_cost.validate(f"age[{self.age}].query_cost")
        self.non_query_cost.validate(f"age[{self.age}].non_query_cost")
        if self.query_cost.unit != self.non_query_cost.unit:
            raise GeneralizedPolicyError("L(i) and S(i) must use the same unit")
        if not self.cache_tier or not self.ready_state:
            raise GeneralizedPolicyError("cache tier and READY state are required")


@dataclass(frozen=True)
class RegenerationChecks:
    """Past-observed assumptions needed to reuse an empirical age curve."""

    age_resets_after_rebase: bool | None
    modification_distribution_comparable: bool | None
    base_size_comparable: bool | None
    query_rate_comparable: bool | None
    cache_tier_budget_comparable: bool | None
    age_cost_repeatable: bool | None
    eager_owner_gc_comparable: bool | None

    def failures(self) -> list[str]:
        return [name for name, value in asdict(self).items() if value is not True]


def _unknown_result(
    *,
    reason: str,
    unit: str,
    first_query_accounting: str,
    q: float | None,
    support: Sequence[int],
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": "UNKNOWN",
        "unknown_reasons": [reason],
        "unit": unit,
        "queries_per_revision": q,
        "first_query_accounting": first_query_accounting,
        "observed_age_support": list(support),
        "candidates": [],
        "candidate_ranking": [],
        "best_observed_period": None,
        "never": {
            "ranked_as_renewable_cycle": False,
            "reason": "NEVER_IS_NOT_A_FINITE_RENEWABLE_CYCLE",
        },
    }


def generalized_average_cost(
    *,
    renewal_cost: ScalarEstimate,
    age_costs: Sequence[AgeCostEstimate],
    queries_per_revision: float | None,
    first_query_accounting: str,
    regeneration: RegenerationChecks | None,
    minimum_samples_per_age: int = 1,
    objective_mode: str | None = None,
) -> dict[str, Any]:
    """Enumerate all contiguous, observed ``J(k)`` candidates.

    Candidate ``k`` is eligible only when ages ``0..k-1`` are all numeric and
    use the exact same unit as ``B``.  The next-age marginal is reported only
    when age ``k`` is itself observed.  The candidate search always scans the
    full supported range, including nonmonotonic curves.
    """

    renewal_cost.validate("renewal_cost")
    if objective_mode is not None and objective_mode not in COST_OBJECTIVE_MODES:
        raise GeneralizedPolicyError("unsupported cost objective mode")
    minimum_samples = _positive_int(minimum_samples_per_age, "minimum_samples_per_age")
    if first_query_accounting not in FIRST_QUERY_CONVENTIONS:
        raise GeneralizedPolicyError("unsupported first-query accounting convention")
    if queries_per_revision is None:
        return _unknown_result(
            reason="UNKNOWN_QUERY_RATE",
            unit=renewal_cost.unit,
            first_query_accounting=first_query_accounting,
            q=None,
            support=(),
        )
    q = _number(queries_per_revision, "queries_per_revision", nonnegative=True)
    if first_query_accounting == "FIRST_QUERY_IN_B" and q < 1:
        raise GeneralizedPolicyError(
            "FIRST_QUERY_IN_B requires at least one query in the first age interval"
        )
    if not renewal_cost.known:
        return _unknown_result(
            reason=renewal_cost.unknown_reason or "UNKNOWN_B",
            unit=renewal_cost.unit,
            first_query_accounting=first_query_accounting,
            q=q,
            support=tuple(sorted(row.age for row in age_costs)),
        )
    rows: dict[int, AgeCostEstimate] = {}
    for row in age_costs:
        row.validate()
        if row.age in rows:
            raise GeneralizedPolicyError(f"duplicate age {row.age}")
        if row.query_cost.unit != renewal_cost.unit:
            return _unknown_result(
                reason="UNKNOWN_RESOURCE_UNIT",
                unit=renewal_cost.unit,
                first_query_accounting=first_query_accounting,
                q=q,
                support=tuple(sorted(item.age for item in age_costs)),
            )
        rows[row.age] = row
    support = tuple(sorted(rows))
    if not support or support[0] != 0:
        return _unknown_result(
            reason="UNKNOWN_COST_CURVE",
            unit=renewal_cost.unit,
            first_query_accounting=first_query_accounting,
            q=q,
            support=support,
        )

    unknown_reasons: set[str] = set()
    c_rows: dict[int, dict[str, Any]] = {}
    age = 0
    while age in rows:
        row = rows[age]
        if not row.query_cost.known or not row.non_query_cost.known:
            unknown_reasons.add(
                row.query_cost.unknown_reason
                or row.non_query_cost.unknown_reason
                or "UNKNOWN_COST_CURVE"
            )
            break
        if min(row.query_cost.sample_count, row.non_query_cost.sample_count) < minimum_samples:
            unknown_reasons.add("UNKNOWN_SAMPLE_SUPPORT")
            break
        query_multiplier = (
            q - 1.0
            if age == 0 and first_query_accounting == "FIRST_QUERY_IN_B"
            else q
        )
        point = query_multiplier * float(row.query_cost.point) + float(row.non_query_cost.point)
        lower = query_multiplier * float(row.query_cost.lower) + float(row.non_query_cost.lower)
        upper = query_multiplier * float(row.query_cost.upper) + float(row.non_query_cost.upper)
        c_rows[age] = {
            "age": age,
            "point": point,
            "lower": lower,
            "upper": upper,
            "query_multiplier": query_multiplier,
            "first_query_already_paid_by_B": (
                age == 0 and first_query_accounting == "FIRST_QUERY_IN_B"
            ),
            "query_cost": asdict(row.query_cost),
            "non_query_cost": asdict(row.non_query_cost),
            "selected_views": list(row.selected_views),
            "cache_tier": row.cache_tier,
            "ready_state": row.ready_state,
        }
        age += 1
    if not c_rows:
        return _unknown_result(
            reason=next(iter(unknown_reasons), "UNKNOWN_COST_CURVE"),
            unit=renewal_cost.unit,
            first_query_accounting=first_query_accounting,
            q=q,
            support=support,
        )
    if age <= max(support):
        unknown_reasons.add("UNKNOWN_FUTURE_AGE_SUPPORT")

    total_point = float(renewal_cost.point)
    total_lower = float(renewal_cost.lower)
    total_upper = float(renewal_cost.upper)
    candidates: list[dict[str, Any]] = []
    for candidate_age in range(len(c_rows)):
        cost = c_rows[candidate_age]
        total_point += cost["point"]
        total_lower += cost["lower"]
        total_upper += cost["upper"]
        k = candidate_age + 1
        j_point = total_point / k
        j_lower = total_lower / k
        j_upper = total_upper / k
        next_cost = c_rows.get(k)
        marginal = None
        if next_cost is not None:
            delta = (next_cost["point"] - j_point) / (k + 1)
            direct_next_j = (total_point + next_cost["point"]) / (k + 1)
            marginal = {
                "next_age": k,
                "c_next": next_cost["point"],
                "identity_delta": delta,
                "direct_delta": direct_next_j - j_point,
                "identity_absolute_error": abs(delta - (direct_next_j - j_point)),
                "extend_lowers_average": delta < 0,
            }
        candidates.append(
            {
                "period_revisions": k,
                "cycle_cost": total_point,
                "cycle_cost_lower": total_lower,
                "cycle_cost_upper": total_upper,
                "average_cost": j_point,
                "average_cost_lower": j_lower,
                "average_cost_upper": j_upper,
                "ages_required": list(range(k)),
                "next_age_marginal": marginal,
                "next_age_status": (
                    "OBSERVED" if marginal is not None else "UNKNOWN_FUTURE_AGE_SUPPORT"
                ),
            }
        )

    ranking = sorted(
        (
            {
                "rank": 0,
                "period_revisions": row["period_revisions"],
                "average_cost": row["average_cost"],
                "average_cost_lower": row["average_cost_lower"],
                "average_cost_upper": row["average_cost_upper"],
            }
            for row in candidates
        ),
        key=lambda row: (row["average_cost"], row["period_revisions"]),
    )
    for rank, row in enumerate(ranking, start=1):
        row["rank"] = rank
    best = ranking[0]
    best_upper = best["average_cost_upper"]
    interval_separated = all(
        best["period_revisions"] == other["period_revisions"]
        or best_upper < other["average_cost_lower"]
        for other in ranking
    )
    regen_failures = regeneration.failures() if regeneration is not None else [
        "regeneration_checks_absent"
    ]
    if regen_failures:
        unknown_reasons.add("UNKNOWN_REGENERATION_ASSUMPTION")
    best_at_support_boundary = best["period_revisions"] == len(c_rows)
    if best_at_support_boundary:
        unknown_reasons.add("UNKNOWN_FUTURE_AGE_SUPPORT")
    return {
        "schema": SCHEMA,
        "status": "QUALIFIED_OBSERVED_RANGE" if not regen_failures else "CALCULATED_REGENERATION_UNKNOWN",
        "unknown_reasons": sorted(unknown_reasons),
        "unit": renewal_cost.unit,
        "objective_mode": objective_mode or "LEGACY_UNDECLARED",
        "queries_per_revision": q,
        "first_query_accounting": first_query_accounting,
        "renewal_cost": asdict(renewal_cost),
        "observed_age_support": list(support),
        "contiguous_qualified_age_support": list(range(len(c_rows))),
        "age_interval_costs": [c_rows[index] for index in range(len(c_rows))],
        "candidates": candidates,
        "candidate_ranking": ranking,
        "best_observed_period": best["period_revisions"],
        "best_at_observed_boundary": best_at_support_boundary,
        "best_interval_separated": interval_separated,
        "regeneration_checks": None if regeneration is None else asdict(regeneration),
        "regeneration_failures": regen_failures,
        "global_enumeration": True,
        "stops_at_first_positive_marginal": False,
        "never": {
            "ranked_as_renewable_cycle": False,
            "reason": "NEVER_IS_NOT_A_FINITE_RENEWABLE_CYCLE",
            "observed_keep_horizon_average_without_B": fmean(
                c_rows[index]["point"] for index in range(len(c_rows))
            ),
            "observed_horizon_revisions": len(c_rows),
        },
    }


HISTORY_REQUIRED_FIELDS = (
    "age",
    "doc_id",
    "generation",
    "revision",
    "selected_view",
    "selector_version",
    "model_identity",
    "renderer_identity",
    "context_identity",
    "cache_tier",
    "ready_state",
    "access_pattern",
    "query_client_wall_ms",
    "engine_e2e_ms",
    "accepted_apc_tokens",
    "accepted_l1_tokens",
    "accepted_l2_tokens",
    "background_resource",
    "resource_cost",
    "resource_unit",
    "cache_state_observation",
    "cost_source",
)
STRATUM_FIELDS = (
    "model_identity",
    "renderer_identity",
    "context_identity",
    "selector_version",
    "cache_tier",
    "ready_state",
    "access_pattern",
    "resource_unit",
)


def historical_age_cost_curve(
    observations: Iterable[Mapping[str, Any]],
    *,
    exact_stratum: Mapping[str, str],
    minimum_samples_per_age: int = 1,
) -> dict[str, Any]:
    """Build a comparable ``age -> distribution`` from past request records.

    Every accepted row must match all stratum fields exactly.  Rows from a
    different model, renderer, tier, access pattern or READY state are reported
    as rejected and are never pooled into a mean.
    """

    minimum_samples = _positive_int(minimum_samples_per_age, "minimum_samples_per_age")
    if set(exact_stratum) != set(STRATUM_FIELDS):
        raise GeneralizedPolicyError("exact_stratum must identify every comparison field")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for index, raw in enumerate(observations):
        row = dict(raw)
        missing = [field for field in HISTORY_REQUIRED_FIELDS if field not in row]
        if missing:
            raise GeneralizedPolicyError(f"history row {index} missing {missing}")
        age = _nonnegative_int(row["age"], f"history[{index}].age")
        for field in ("generation", "revision", "accepted_apc_tokens", "accepted_l1_tokens", "accepted_l2_tokens"):
            _nonnegative_int(row[field], f"history[{index}].{field}")
        for field in ("query_client_wall_ms", "engine_e2e_ms"):
            _number(row[field], f"history[{index}].{field}", nonnegative=True)
        mismatches = {
            field: {"expected": exact_stratum[field], "observed": row[field]}
            for field in STRATUM_FIELDS
            if row[field] != exact_stratum[field]
        }
        if mismatches:
            rejected.append({"row_index": index, "age": age, "mismatches": mismatches})
        else:
            row["age"] = age
            accepted.append(row)
    by_age: dict[int, list[dict[str, Any]]] = {}
    for row in accepted:
        by_age.setdefault(int(row["age"]), []).append(row)
    ages = []
    for age in sorted(by_age):
        rows = by_age[age]
        client = [float(row["query_client_wall_ms"]) for row in rows]
        engine = [float(row["engine_e2e_ms"]) for row in rows]
        resource_values = [
            float(row["resource_cost"])
            for row in rows
            if isinstance(row["resource_cost"], (int, float))
            and not isinstance(row["resource_cost"], bool)
            and math.isfinite(float(row["resource_cost"]))
        ]
        ages.append(
            {
                "age": age,
                "status": "SUPPORTED" if len(rows) >= minimum_samples else "UNKNOWN_SAMPLE_SUPPORT",
                "sample_count": len(rows),
                "doc_ids": sorted({str(row["doc_id"]) for row in rows}),
                "generation_revision": sorted(
                    {(int(row["generation"]), int(row["revision"])) for row in rows}
                ),
                "selected_views": sorted({str(row["selected_view"]) for row in rows}),
                "client_wall_ms": {
                    "samples": client,
                    "mean": fmean(client),
                    "median": median(client),
                    "minimum": min(client),
                    "maximum": max(client),
                },
                "engine_e2e_ms": {
                    "samples": engine,
                    "mean": fmean(engine),
                    "median": median(engine),
                    "minimum": min(engine),
                    "maximum": max(engine),
                },
                "accepted_tokens": {
                    "apc": [int(row["accepted_apc_tokens"]) for row in rows],
                    "l1": [int(row["accepted_l1_tokens"]) for row in rows],
                    "l2": [int(row["accepted_l2_tokens"]) for row in rows],
                },
                "background_resource": [row["background_resource"] for row in rows],
                "resource_cost": {
                    "status": "OBSERVED_DIRECT" if len(resource_values) == len(rows) else "UNKNOWN",
                    "samples": resource_values,
                    "mean": fmean(resource_values) if len(resource_values) == len(rows) else None,
                    "unknown_reason": None if len(resource_values) == len(rows) else "UNKNOWN_RESOURCE_UNIT",
                },
                "cache_state_observations": [row["cache_state_observation"] for row in rows],
                "cost_sources": sorted({str(row["cost_source"]) for row in rows}),
            }
        )
    support = [row["age"] for row in ages if row["status"] == "SUPPORTED"]
    contiguous: list[int] = []
    while len(contiguous) in support:
        contiguous.append(len(contiguous))
    return {
        "schema": HISTORY_SCHEMA,
        "status": "SUPPORTED" if contiguous else "UNKNOWN_COST_CURVE",
        "exact_stratum": dict(exact_stratum),
        "minimum_samples_per_age": minimum_samples,
        "accepted_rows": len(accepted),
        "rejected_rows": len(rejected),
        "rejected": rejected,
        "observed_ages": ages,
        "contiguous_supported_ages": contiguous,
        "future_events_used": False,
    }


@dataclass(frozen=True)
class DecisionGates:
    native_owner_generation_legal: bool | None
    quality_qualified: bool | None
    resource_capacity_qualified: bool | None
    eager_ready_path_qualified: bool | None
    selector_identity_matches: bool | None
    maintenance_opportunity_eligible: bool | None
    experimental_execution_enabled: bool


@dataclass(frozen=True)
class BoundedGainConfig:
    """Frozen DEV contract for one finite, past-only action comparison."""

    objective_mode: str
    comparison_horizon_revisions: int
    minimum_conservative_gain: float
    known_history_cutoff_revision: int
    calibration_run_ids: tuple[str, ...]
    query_rate_source: str

    def validate(self) -> None:
        if self.objective_mode not in COST_OBJECTIVE_MODES:
            raise GeneralizedPolicyError("unsupported bounded-gain objective mode")
        _positive_int(
            self.comparison_horizon_revisions,
            "comparison_horizon_revisions",
        )
        _number(
            self.minimum_conservative_gain,
            "minimum_conservative_gain",
            nonnegative=True,
        )
        _nonnegative_int(
            self.known_history_cutoff_revision,
            "known_history_cutoff_revision",
        )
        if not self.calibration_run_ids or any(
            not isinstance(row, str) or not row for row in self.calibration_run_ids
        ):
            raise GeneralizedPolicyError("bounded gain requires calibration run ids")
        if self.query_rate_source not in {
            "PAST_COMPLETED_INTERVALS",
            "FROZEN_BUSINESS_CONTRACT",
        }:
            raise GeneralizedPolicyError("unsupported query-rate source")


@dataclass(frozen=True)
class RenewalPlanConfig:
    """Frozen past-only contract for one Generation's renewable-cycle plan."""

    objective_mode: str
    calibration_profile_id: str
    selector_renderer_identity: str
    history_cutoff_revision: int
    supported_periods: tuple[int, ...]
    near_optimal_relative_tolerance: float
    minimum_samples_per_age: int
    capacity_budget_bytes: int
    first_query_accounting: str
    history_cutoff_id: str | None = None

    def validate(self) -> None:
        if self.objective_mode not in COST_OBJECTIVE_MODES:
            raise GeneralizedPolicyError("unsupported renewal objective mode")
        if not self.calibration_profile_id or not self.selector_renderer_identity:
            raise GeneralizedPolicyError("renewal plan requires calibration and renderer identities")
        _nonnegative_int(self.history_cutoff_revision, "history_cutoff_revision")
        if self.history_cutoff_revision == 0 and not self.history_cutoff_id:
            raise GeneralizedPolicyError(
                "cross-document calibration requires a frozen history_cutoff_id"
            )
        if self.history_cutoff_id is not None and (
            not isinstance(self.history_cutoff_id, str)
            or not self.history_cutoff_id
        ):
            raise GeneralizedPolicyError("history_cutoff_id must be non-empty")
        if (
            not self.supported_periods
            or tuple(sorted(set(self.supported_periods))) != self.supported_periods
        ):
            raise GeneralizedPolicyError("supported periods must be sorted and unique")
        for index, period in enumerate(self.supported_periods):
            _positive_int(period, f"supported_periods[{index}]")
        tolerance = _number(
            self.near_optimal_relative_tolerance,
            "near_optimal_relative_tolerance",
            nonnegative=True,
        )
        if tolerance > 1:
            raise GeneralizedPolicyError("renewal tolerance must not exceed one")
        _positive_int(self.minimum_samples_per_age, "minimum_samples_per_age")
        _nonnegative_int(self.capacity_budget_bytes, "capacity_budget_bytes")
        if self.first_query_accounting not in FIRST_QUERY_CONVENTIONS:
            raise GeneralizedPolicyError("unsupported first-query accounting convention")


@dataclass(frozen=True)
class OnlineStateSnapshot:
    """Cheap, past-only state observed at one maintenance decision.

    This intentionally contains neither a scenario label nor future arrivals.
    Cache and LSM fields are observations, not runner hints.  An SST opportunity
    is usable only when Native binds it to the exact source identity.
    """

    revision_age: int
    logical_revision_count: int
    ordered_patch_count: int
    effective_patch_bytes: int
    historical_redundant_bytes: int
    completed_queries: int
    completed_edits: int
    query_rate_per_edit: float | None
    cache_tier: str
    cache_ready: bool | None
    lsm_opportunity_status: str
    lsm_source_revision: int | None = None
    lsm_source_generation: int | None = None
    lsm_source_sha256: str | None = None

    def validate(self) -> None:
        for field in (
            "revision_age", "logical_revision_count", "ordered_patch_count",
            "effective_patch_bytes", "historical_redundant_bytes",
            "completed_queries", "completed_edits",
        ):
            _nonnegative_int(getattr(self, field), field)
        if self.query_rate_per_edit is not None:
            _number(self.query_rate_per_edit, "query_rate_per_edit", nonnegative=True)
        if self.cache_tier not in {"APC", "L1", "L2", "PREFILL", "UNKNOWN"}:
            raise GeneralizedPolicyError("unsupported observed cache tier")
        if self.cache_ready not in {True, False, None}:
            raise GeneralizedPolicyError("cache_ready must be true, false, or unknown")
        if self.lsm_opportunity_status not in {
            "ABSENT", "UNKNOWN", "ELIGIBLE_SOURCE_BOUND", "PUBLISHED_SOURCE_BOUND",
        }:
            raise GeneralizedPolicyError("unsupported LSM opportunity status")
        source_fields = (
            self.lsm_source_revision,
            self.lsm_source_generation,
            self.lsm_source_sha256,
        )
        if self.lsm_opportunity_status in {
            "ELIGIBLE_SOURCE_BOUND", "PUBLISHED_SOURCE_BOUND",
        }:
            if (
                isinstance(source_fields[0], bool)
                or not isinstance(source_fields[0], int)
                or source_fields[0] < 0
                or isinstance(source_fields[1], bool)
                or not isinstance(source_fields[1], int)
                or source_fields[1] < 0
                or not isinstance(source_fields[2], str)
                or not source_fields[2]
            ):
                raise GeneralizedPolicyError(
                    "observed SST opportunity requires a complete source identity"
                )
        elif any(value is not None for value in source_fields):
            raise GeneralizedPolicyError(
                "absent/unknown SST opportunity cannot carry a source identity"
            )


@dataclass(frozen=True)
class OnlineStateProfile:
    """One DEV-frozen state stratum and its directly observed period costs."""

    profile_id: str
    minimum_query_rate_per_edit: float
    maximum_query_rate_per_edit: float
    minimum_redundancy_ratio: float
    maximum_redundancy_ratio: float
    cache_tiers: tuple[str, ...]
    complete_cycle_costs_by_period: Mapping[int, ScalarEstimate]
    never_cost: ScalarEstimate
    active_rebase_cost: ScalarEstimate
    integrated_rebase_incremental_cost: ScalarEstimate

    def validate(self) -> None:
        if not self.profile_id:
            raise GeneralizedPolicyError("online state profile requires an id")
        low_q = _number(
            self.minimum_query_rate_per_edit,
            "minimum_query_rate_per_edit", nonnegative=True,
        )
        high_q = _number(
            self.maximum_query_rate_per_edit,
            "maximum_query_rate_per_edit", nonnegative=True,
        )
        low_r = _number(
            self.minimum_redundancy_ratio,
            "minimum_redundancy_ratio", nonnegative=True,
        )
        high_r = _number(
            self.maximum_redundancy_ratio,
            "maximum_redundancy_ratio", nonnegative=True,
        )
        if high_q < low_q or high_r < low_r:
            raise GeneralizedPolicyError("online state profile bounds are inverted")
        if not self.cache_tiers or any(
            tier not in {"APC", "L1", "L2", "PREFILL", "UNKNOWN"}
            for tier in self.cache_tiers
        ):
            raise GeneralizedPolicyError("online state profile cache tiers are invalid")
        if not self.complete_cycle_costs_by_period:
            raise GeneralizedPolicyError("online state profile has no period costs")
        units = set()
        for period, estimate in self.complete_cycle_costs_by_period.items():
            _positive_int(period, "period")
            estimate.validate(f"complete_cycle_costs_by_period[{period}]")
            units.add(estimate.unit)
        for field in (
            "never_cost", "active_rebase_cost",
            "integrated_rebase_incremental_cost",
        ):
            estimate = getattr(self, field)
            estimate.validate(field)
            units.add(estimate.unit)
        if len(units) != 1:
            raise GeneralizedPolicyError("online state profile mixes cost units")


@dataclass(frozen=True)
class PastRevisitHistory:
    """Only events completed before the maintenance decision.

    Logical business arrivals, rather than GPU wall-clock gaps, define the
    revisit process.  Cost samples remain useful attribution, but never act as
    an episode-end oracle.
    """

    completed_queries_per_revision: tuple[int, ...]
    completed_query_client_wall_ms: tuple[float, ...]
    completed_edit_wall_ms: tuple[float, ...]
    observation_cutoff_revision: int

    def validate(self) -> None:
        _nonnegative_int(
            self.observation_cutoff_revision, "observation_cutoff_revision"
        )
        if not self.completed_queries_per_revision:
            raise GeneralizedPolicyError("past revisit history is empty")
        if len(self.completed_queries_per_revision) > self.observation_cutoff_revision + 1:
            raise GeneralizedPolicyError("past revisit history exceeds its cutoff")
        for index, value in enumerate(self.completed_queries_per_revision):
            _nonnegative_int(value, f"completed_queries_per_revision[{index}]")
        for field in (
            "completed_query_client_wall_ms", "completed_edit_wall_ms"
        ):
            values = getattr(self, field)
            if len(values) > self.observation_cutoff_revision + 1:
                raise GeneralizedPolicyError(f"{field} exceeds its cutoff")
            for index, value in enumerate(values):
                _number(value, f"{field}[{index}]", nonnegative=True)


@dataclass(frozen=True)
class PastRevisitValueProfile:
    """DEV-frozen matched KEEP/Rebase evidence for one observable stratum."""

    profile_id: str
    minimum_redundancy_ratio: float
    maximum_redundancy_ratio: float
    minimum_effective_patch_bytes: int
    maximum_effective_patch_bytes: int
    cache_tiers: tuple[str, ...]
    support_horizon_revisions: int
    minimum_history_revisions: int
    calibration_queries_per_revision: float
    renewal_incremental_cost: ScalarEstimate
    saving_per_active_revision: ScalarEstimate
    next_review_interval_revisions: int

    def validate(self) -> None:
        if not self.profile_id:
            raise GeneralizedPolicyError("past revisit profile requires an id")
        low = _number(
            self.minimum_redundancy_ratio,
            "minimum_redundancy_ratio",
            nonnegative=True,
        )
        high = _number(
            self.maximum_redundancy_ratio,
            "maximum_redundancy_ratio",
            nonnegative=True,
        )
        if high < low:
            raise GeneralizedPolicyError("past revisit redundancy bounds are inverted")
        minimum_bytes = _nonnegative_int(
            self.minimum_effective_patch_bytes,
            "minimum_effective_patch_bytes",
        )
        maximum_bytes = _nonnegative_int(
            self.maximum_effective_patch_bytes,
            "maximum_effective_patch_bytes",
        )
        if maximum_bytes < minimum_bytes:
            raise GeneralizedPolicyError("past revisit byte bounds are inverted")
        if not self.cache_tiers or any(
            tier not in {"APC", "L1", "L2", "PREFILL", "UNKNOWN"}
            for tier in self.cache_tiers
        ):
            raise GeneralizedPolicyError("past revisit cache tiers are invalid")
        _positive_int(self.support_horizon_revisions, "support_horizon_revisions")
        _positive_int(self.minimum_history_revisions, "minimum_history_revisions")
        calibration_q = _number(
            self.calibration_queries_per_revision,
            "calibration_queries_per_revision",
            nonnegative=True,
        )
        if calibration_q <= 0:
            raise GeneralizedPolicyError(
                "calibration_queries_per_revision must be positive"
            )
        _positive_int(
            self.next_review_interval_revisions,
            "next_review_interval_revisions",
        )
        self.renewal_incremental_cost.validate("renewal_incremental_cost")
        self.saving_per_active_revision.validate("saving_per_active_revision")
        if self.renewal_incremental_cost.unit != self.saving_per_active_revision.unit:
            raise GeneralizedPolicyError("past revisit profile mixes cost units")


@dataclass(frozen=True)
class StableRegimeHistory:
    """A bounded window containing only completed business observations.

    Update geometry is represented by interval overlap rather than benchmark
    field ids.  The history intentionally survives a Generation renewal: the
    chain age resets after Rebase, while the observed workload regime does
    not.  No endpoint, future arrival, question, Gold, or scenario label is a
    member of this contract.
    """

    update_kinds: tuple[str, ...]
    completed_queries_per_revision: tuple[int, ...]
    completed_stage_cost_ms: tuple[float, ...]
    observation_cutoff_revision: int
    window_revisions: int

    def validate(self) -> None:
        _nonnegative_int(
            self.observation_cutoff_revision, "observation_cutoff_revision"
        )
        _positive_int(self.window_revisions, "window_revisions")
        lengths = {
            len(self.update_kinds),
            len(self.completed_queries_per_revision),
            len(self.completed_stage_cost_ms),
        }
        if len(lengths) != 1:
            raise GeneralizedPolicyError("stable history columns differ in length")
        if len(self.update_kinds) > self.observation_cutoff_revision:
            raise GeneralizedPolicyError("stable history exceeds its cutoff")
        if len(self.update_kinds) > self.window_revisions:
            raise GeneralizedPolicyError("stable history exceeds its bounded window")
        for index, kind in enumerate(self.update_kinds):
            if kind not in {"REPLACE_OVERLAP", "REPLACE_DISJOINT"}:
                raise GeneralizedPolicyError(
                    f"update_kinds[{index}] is not a supported physical geometry"
                )
        for index, value in enumerate(self.completed_queries_per_revision):
            _nonnegative_int(value, f"completed_queries_per_revision[{index}]")
        for index, value in enumerate(self.completed_stage_cost_ms):
            _number(value, f"completed_stage_cost_ms[{index}]", nonnegative=True)


@dataclass(frozen=True)
class StableRegimeProfile:
    """DEV-frozen complete-cycle costs for one observable stable regime."""

    profile_id: str
    minimum_overlap_fraction: float
    maximum_overlap_fraction: float
    minimum_queries_per_revision: float
    maximum_queries_per_revision: float
    cache_tiers: tuple[str, ...]
    complete_cycle_costs_by_period: Mapping[int, ScalarEstimate]
    never_average_cost: ScalarEstimate

    def validate(self) -> None:
        if not self.profile_id:
            raise GeneralizedPolicyError("stable regime profile requires an id")
        low_overlap = _number(
            self.minimum_overlap_fraction,
            "minimum_overlap_fraction",
            nonnegative=True,
        )
        high_overlap = _number(
            self.maximum_overlap_fraction,
            "maximum_overlap_fraction",
            nonnegative=True,
        )
        low_q = _number(
            self.minimum_queries_per_revision,
            "minimum_queries_per_revision",
            nonnegative=True,
        )
        high_q = _number(
            self.maximum_queries_per_revision,
            "maximum_queries_per_revision",
            nonnegative=True,
        )
        if high_overlap > 1 or high_overlap < low_overlap or high_q < low_q:
            raise GeneralizedPolicyError("stable regime profile bounds are invalid")
        if not self.cache_tiers or any(
            tier not in {"APC", "L1", "L2", "PREFILL", "UNKNOWN"}
            for tier in self.cache_tiers
        ):
            raise GeneralizedPolicyError("stable regime cache tiers are invalid")
        if not self.complete_cycle_costs_by_period:
            raise GeneralizedPolicyError("stable regime has no complete-cycle costs")
        units = set()
        for period, estimate in self.complete_cycle_costs_by_period.items():
            _positive_int(period, "period")
            estimate.validate(f"complete_cycle_costs_by_period[{period}]")
            units.add(estimate.unit)
        self.never_average_cost.validate("never_average_cost")
        units.add(self.never_average_cost.unit)
        if len(units) != 1:
            raise GeneralizedPolicyError("stable regime profile mixes cost units")


def generalized_stable_period_plan(
    *,
    history: StableRegimeHistory,
    profiles: Sequence[StableRegimeProfile],
    source_identity: Mapping[str, Any],
    cache_tier: str,
    quality_qualified: bool,
    capacity_qualified: bool,
    minimum_history_revisions: int,
    near_optimal_relative_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Choose one period from empirical complete cycles and NEVER.

    The result is a low-cost plan for a stable or piecewise-stable regime.  It
    does not extrapolate a support horizon, remaining episode lifetime, burst
    duration, or future Compaction.  A period cost is ranked only when the
    complete-cycle estimate is known; UNKNOWN is never converted to zero.
    """

    history.validate()
    required_history = _positive_int(
        minimum_history_revisions, "minimum_history_revisions"
    )
    tolerance = _number(
        near_optimal_relative_tolerance,
        "near_optimal_relative_tolerance",
        nonnegative=True,
    )
    if tolerance > 1:
        raise GeneralizedPolicyError("stable period tolerance must not exceed one")
    if cache_tier not in {"APC", "L1", "L2", "PREFILL", "UNKNOWN"}:
        raise GeneralizedPolicyError("unsupported stable-plan cache tier")
    if not isinstance(quality_qualified, bool) or not isinstance(
        capacity_qualified, bool
    ):
        raise GeneralizedPolicyError("stable plan gates must be booleans")
    required_identity = {
        "document_epoch", "generation", "revision", "base_revision", "sha256"
    }
    if set(source_identity) != required_identity:
        raise GeneralizedPolicyError("stable plan source identity fields differ")
    identity = dict(source_identity)
    for field in ("document_epoch", "generation", "revision", "base_revision"):
        _nonnegative_int(identity[field], f"source_identity.{field}")
    if not isinstance(identity["sha256"], str) or not identity["sha256"]:
        raise GeneralizedPolicyError("stable plan source SHA is required")

    reasons: list[str] = []
    if not quality_qualified:
        reasons.append("UNKNOWN_QUALITY")
    if not capacity_qualified:
        reasons.append("UNKNOWN_CAPACITY")
    if len(history.update_kinds) < required_history:
        reasons.append("UNKNOWN_SAMPLE_SUPPORT")
    overlap_fraction = (
        None
        if not history.update_kinds
        else sum(kind == "REPLACE_OVERLAP" for kind in history.update_kinds)
        / len(history.update_kinds)
    )
    query_rate = (
        None
        if not history.completed_queries_per_revision
        else sum(history.completed_queries_per_revision)
        / len(history.completed_queries_per_revision)
    )
    matches: list[StableRegimeProfile] = []
    if overlap_fraction is not None and query_rate is not None:
        for profile in profiles:
            profile.validate()
            if (
                profile.minimum_overlap_fraction <= overlap_fraction
                <= profile.maximum_overlap_fraction
                and profile.minimum_queries_per_revision <= query_rate
                <= profile.maximum_queries_per_revision
                and cache_tier in profile.cache_tiers
            ):
                matches.append(profile)
    if not matches and overlap_fraction is not None and query_rate is not None:
        reasons.append("UNKNOWN_STATE_PROFILE")
    if len(matches) > 1:
        reasons.append("AMBIGUOUS_STATE_PROFILE")

    profile = matches[0] if len(matches) == 1 else None
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    if profile is not None:
        for period, estimate in sorted(profile.complete_cycle_costs_by_period.items()):
            if not estimate.known:
                rejected.append({
                    "kind": "PERIOD",
                    "period_revisions": int(period),
                    "reason": estimate.unknown_reason or "UNKNOWN_COST_CURVE",
                })
                continue
            candidates.append({
                "kind": "PERIOD",
                "period_revisions": int(period),
                "average_cost": float(estimate.point) / int(period),
                "average_cost_lower": float(estimate.lower) / int(period),
                "average_cost_upper": float(estimate.upper) / int(period),
                "complete_cycle_cost": asdict(estimate),
            })
        never = profile.never_average_cost
        if never.known:
            candidates.append({
                "kind": "NEVER",
                "period_revisions": None,
                "average_cost": float(never.point),
                "average_cost_lower": float(never.lower),
                "average_cost_upper": float(never.upper),
                "complete_cycle_cost": asdict(never),
            })
        else:
            rejected.append({
                "kind": "NEVER",
                "period_revisions": None,
                "reason": never.unknown_reason or "UNKNOWN_COST_CURVE",
            })
    if not candidates and not reasons:
        reasons.append("UNKNOWN_COST_CURVE")

    selected_kind = "KEEP_UNKNOWN"
    selected_period: int | None = None
    ranking: list[dict[str, Any]] = []
    if not reasons:
        ranking = sorted(
            candidates,
            key=lambda row: (
                float(row["average_cost"]),
                -(row["period_revisions"] or 10**12),
            ),
        )
        best = ranking[0]
        threshold = float(best["average_cost"]) * (1.0 + tolerance)
        near = [row for row in ranking if float(row["average_cost"]) <= threshold]
        selected = max(
            near,
            key=lambda row: row["period_revisions"] or 10**12,
        )
        selected_kind = str(selected["kind"])
        selected_period = (
            None
            if selected_kind == "NEVER"
            else int(selected["period_revisions"])
        )

    payload = {
        "schema": STABLE_PERIOD_PLAN_SCHEMA,
        "status": "QUALIFIED" if not reasons else "KEEP_UNKNOWN",
        "source_identity": identity,
        "history_window": asdict(history),
        "observed_overlap_fraction": overlap_fraction,
        "observed_queries_per_revision": query_rate,
        "observed_cache_tier": cache_tier,
        "profile_id": None if profile is None else profile.profile_id,
        "candidates": candidates,
        "rejected_candidates": rejected,
        "candidate_ranking": [
            {**row, "rank": rank}
            for rank, row in enumerate(ranking, start=1)
        ],
        "selected_kind": selected_kind,
        "selected_period": selected_period,
        "reasons": sorted(set(reasons)),
        "uses_future_events": False,
        "uses_episode_endpoint": False,
        "uses_gold": False,
        "uses_scenario_label": False,
        "predicts_compaction_time": False,
        "tokenizes_candidates": False,
        "remote_rpc_required": False,
        "history_survives_rebase": True,
        "chain_state_resets_after_rebase": True,
    }
    payload["plan_id"] = _plan_id(payload).replace("renewal-", "stable-", 1)
    return payload


def generalized_stable_period_decision(
    *,
    plan: Mapping[str, Any],
    current_revision_age: int,
    runtime_identity: Mapping[str, Any],
    lsm_opportunity: Mapping[str, Any] | None,
    execution_enabled: bool,
) -> dict[str, Any]:
    """Execute KEEP/active Rebase or consume an observed source-bound job."""

    if plan.get("schema") != STABLE_PERIOD_PLAN_SCHEMA:
        raise GeneralizedPolicyError("unsupported stable period plan schema")
    age = _nonnegative_int(current_revision_age, "current_revision_age")
    if not isinstance(execution_enabled, bool):
        raise GeneralizedPolicyError("execution_enabled must be boolean")
    source = plan.get("source_identity")
    reasons = list(plan.get("reasons", []))
    if not isinstance(source, Mapping) or any(
        runtime_identity.get(field) != source.get(field)
        for field in ("document_epoch", "generation", "revision", "base_revision", "sha256")
    ):
        reasons.append("PLAN_SOURCE_IDENTITY_STALE")
    period = plan.get("selected_period")
    due = isinstance(period, int) and not isinstance(period, bool) and age >= period
    source_bound = False
    opportunity_status = "ABSENT"
    if lsm_opportunity is not None:
        opportunity_status = str(lsm_opportunity.get("status", "UNKNOWN"))
        source_bound = (
            opportunity_status == "ELIGIBLE_SOURCE_BOUND"
            and all(
                lsm_opportunity.get(field) == runtime_identity.get(field)
                for field in ("generation", "revision", "sha256")
            )
        )
    if reasons or plan.get("status") != "QUALIFIED":
        action = "KEEP_UNKNOWN"
    elif plan.get("selected_kind") == "NEVER" or not due:
        action = "KEEP"
    elif source_bound:
        action = "ARM_WAIT_SST"
    else:
        action = "ACTIVE_REBASE"
    if not execution_enabled and action in {"ACTIVE_REBASE", "ARM_WAIT_SST"}:
        action = "KEEP_EXECUTION_DISABLED"
        reasons.append("EXPERIMENTAL_EXECUTION_SWITCH_DISABLED")
    return {
        "schema": STABLE_PERIOD_DECISION_SCHEMA,
        "action": action,
        "plan_id": plan.get("plan_id"),
        "profile_id": plan.get("profile_id"),
        "selected_period": period,
        "current_revision_age": age,
        "period_due": due,
        "observed_compaction_status": opportunity_status,
        "source_bound_compaction_opportunity": source_bound,
        "reasons": sorted(set(reasons)),
        "uses_future_events": False,
        "uses_episode_endpoint": False,
        "uses_gold": False,
        "predicts_compaction_time": False,
    }


def past_revisit_admission(
    *,
    state: OnlineStateSnapshot,
    history: PastRevisitHistory,
    profiles: Sequence[PastRevisitValueProfile],
    planned_period_revisions: int,
    quality_qualified: bool,
    capacity_qualified: bool,
    owner_generation_qualified: bool,
    eager_ready_qualified: bool,
    selector_identity_qualified: bool,
    execution_enabled: bool,
    minimum_conservative_gain: float = 0.0,
) -> dict[str, Any]:
    """Gate a due generalized period with past-only repayable value.

    ``saving_per_active_revision`` is a matched, complete business-stage
    difference.  It already includes query/prepare/edit effects for that
    stratum; it is therefore multiplied once and is never added to child spans
    again.  ``renewal_incremental_cost`` includes the first Eager build, Store,
    Owner settlement and other matched lifecycle work exactly once.
    """

    state.validate()
    history.validate()
    period = _positive_int(planned_period_revisions, "planned_period_revisions")
    required_gain = _number(
        minimum_conservative_gain,
        "minimum_conservative_gain",
        nonnegative=True,
    )
    for field, value in (
        ("quality_qualified", quality_qualified),
        ("capacity_qualified", capacity_qualified),
        ("owner_generation_qualified", owner_generation_qualified),
        ("eager_ready_qualified", eager_ready_qualified),
        ("selector_identity_qualified", selector_identity_qualified),
        ("execution_enabled", execution_enabled),
    ):
        if not isinstance(value, bool):
            raise GeneralizedPolicyError(f"{field} must be boolean")

    redundancy_ratio = state.historical_redundant_bytes / max(
        1, state.effective_patch_bytes
    )
    matches: list[PastRevisitValueProfile] = []
    for profile in profiles:
        profile.validate()
        if (
            profile.minimum_redundancy_ratio <= redundancy_ratio
            <= profile.maximum_redundancy_ratio
            and profile.minimum_effective_patch_bytes
            <= state.effective_patch_bytes
            <= profile.maximum_effective_patch_bytes
            and state.cache_tier in profile.cache_tiers
        ):
            matches.append(profile)

    reasons: list[str] = []
    gate_reasons = (
        (quality_qualified, "UNKNOWN_QUALITY"),
        (capacity_qualified, "UNKNOWN_CAPACITY"),
        (owner_generation_qualified, "UNKNOWN_OWNER_OR_NATIVE"),
        (eager_ready_qualified, "UNKNOWN_READY"),
        (selector_identity_qualified, "UNKNOWN_SELECTOR_IDENTITY"),
    )
    reasons.extend(reason for passed, reason in gate_reasons if not passed)
    if len(matches) != 1:
        reasons.append(
            "UNKNOWN_REVISIT_VALUE_PROFILE"
            if not matches
            else "AMBIGUOUS_REVISIT_VALUE_PROFILE"
        )
    profile = matches[0] if len(matches) == 1 else None
    due = state.revision_age >= period
    economics: dict[str, Any] | None = None
    action = "KEEP_BELOW_PERIOD"
    if due:
        action = "DEFER_REVISIT_UNCERTAIN"
    if profile is not None:
        recent = history.completed_queries_per_revision[
            -profile.minimum_history_revisions:
        ]
        if len(recent) < profile.minimum_history_revisions:
            reasons.append("UNKNOWN_REVISIT_HISTORY_SUPPORT")
        elif not profile.renewal_incremental_cost.known or not profile.saving_per_active_revision.known:
            reasons.append("UNKNOWN_COST_CURVE")
        else:
            active_fraction = sum(value > 0 for value in recent) / len(recent)
            recent_queries_per_revision = sum(recent) / len(recent)
            # One supported interval represents its actually observed query
            # bundle.  Scale only for a different past query count; do not
            # multiply the same q twice.
            query_scale = max(
                0.0,
                recent_queries_per_revision
                / profile.calibration_queries_per_revision,
            )
            active_value_lower = (
                profile.support_horizon_revisions
                * active_fraction
                * query_scale
                * float(profile.saving_per_active_revision.lower)
            )
            active_value_point = (
                profile.support_horizon_revisions
                * active_fraction
                * query_scale
                * float(profile.saving_per_active_revision.point)
            )
            renewal_upper = float(profile.renewal_incremental_cost.upper)
            renewal_point = float(profile.renewal_incremental_cost.point)
            economics = {
                "unit": profile.renewal_incremental_cost.unit,
                "support_horizon_revisions": profile.support_horizon_revisions,
                "recent_window_revisions": len(recent),
                "recent_queries_per_revision": recent_queries_per_revision,
                "calibration_queries_per_revision": (
                    profile.calibration_queries_per_revision
                ),
                "query_scale": query_scale,
                "active_revision_fraction": active_fraction,
                "predicted_repayable_value": {
                    "point": active_value_point,
                    "conservative_lower": active_value_lower,
                },
                "renewal_incremental_cost": asdict(
                    profile.renewal_incremental_cost
                ),
                "saving_per_active_revision": asdict(
                    profile.saving_per_active_revision
                ),
                "conservative_margin": active_value_lower - renewal_upper,
                "point_margin": active_value_point - renewal_point,
                "minimum_required_margin": required_gain,
                "renewal_and_saving_are_disjoint": True,
                "eviction_cost_accounting": (
                    "INCLUDED_IN_MATCHED_RENEWAL_AND_STAGE_ENVELOPES"
                ),
            }
            if due and not reasons and economics["conservative_margin"] > required_gain:
                action = "REBASE_ACTIVE" if execution_enabled else "KEEP_BLOCKED"
                if not execution_enabled:
                    reasons.append("EXPERIMENTAL_EXECUTION_SWITCH_DISABLED")
            elif due and not reasons:
                reasons.append("REVISIT_VALUE_BELOW_RENEWAL_DEBT")

    next_review_age = (
        None
        if profile is None or not due or action == "REBASE_ACTIVE"
        else state.revision_age + profile.next_review_interval_revisions
    )
    payload = {
        "schema": PAST_REVISIT_SCHEMA,
        "action": action,
        "planned_period_revisions": period,
        "current_revision_age": state.revision_age,
        "period_due": due,
        "profile_id": None if profile is None else profile.profile_id,
        "observed_state": asdict(state),
        "derived_redundancy_ratio": redundancy_ratio,
        "history": {
            "completed_queries_per_revision": list(
                history.completed_queries_per_revision
            ),
            "completed_query_client_wall_ms": list(
                history.completed_query_client_wall_ms
            ),
            "completed_edit_wall_ms": list(history.completed_edit_wall_ms),
            "observation_cutoff_revision": history.observation_cutoff_revision,
        },
        "economics": economics,
        "next_review_age": next_review_age,
        "reasons": sorted(set(reasons)),
        "execution_enabled": execution_enabled,
        "uses_future_events": False,
        "uses_gold": False,
        "uses_episode_endpoint": False,
        "uses_scenario_label": False,
        "tokenizes_candidates": False,
        "remote_rpc_required": False,
    }
    payload["decision_id"] = _plan_id(payload).replace("renewal-", "revisit-", 1)
    return payload


def generalized_online_state_plan(
    *,
    state: OnlineStateSnapshot,
    profiles: Sequence[OnlineStateProfile],
    source_identity: Mapping[str, Any],
    quality_qualified: bool,
    capacity_qualified: bool,
    minimum_conservative_gain: float = 0.0,
) -> dict[str, Any]:
    """Choose a DEV-calibrated period from current, observable state only.

    Selection is deliberately fail-closed.  It uses the conservative upper
    bound of each complete-cycle average and includes NEVER in the same
    ranking.  A later decision may exploit an SST opportunity, but this
    planner never fabricates one from a Patch or an L0 threshold.
    """

    state.validate()
    gain = _number(
        minimum_conservative_gain, "minimum_conservative_gain", nonnegative=True
    )
    required_identity = {
        "document_epoch", "generation", "revision", "base_revision", "sha256"
    }
    if set(source_identity) != required_identity:
        raise GeneralizedPolicyError("online plan source identity fields differ")
    identity = dict(source_identity)
    for field in ("document_epoch", "generation", "revision", "base_revision"):
        _nonnegative_int(identity[field], f"source_identity.{field}")
    if not isinstance(identity["sha256"], str) or not identity["sha256"]:
        raise GeneralizedPolicyError("online plan source SHA is required")
    if not isinstance(quality_qualified, bool) or not isinstance(capacity_qualified, bool):
        raise GeneralizedPolicyError("online plan gates must be booleans")

    denominator = max(1, state.effective_patch_bytes)
    redundancy_ratio = state.historical_redundant_bytes / denominator
    matches: list[OnlineStateProfile] = []
    if state.query_rate_per_edit is not None:
        for profile in profiles:
            profile.validate()
            if (
                profile.minimum_query_rate_per_edit <= state.query_rate_per_edit
                <= profile.maximum_query_rate_per_edit
                and profile.minimum_redundancy_ratio <= redundancy_ratio
                <= profile.maximum_redundancy_ratio
                and state.cache_tier in profile.cache_tiers
            ):
                matches.append(profile)
    reasons: list[str] = []
    if not quality_qualified:
        reasons.append("UNKNOWN_QUALITY")
    if not capacity_qualified:
        reasons.append("UNKNOWN_CAPACITY")
    if state.query_rate_per_edit is None:
        reasons.append("UNKNOWN_QUERY_RATE")
    if not matches and state.query_rate_per_edit is not None:
        reasons.append("UNKNOWN_STATE_PROFILE")
    if len(matches) > 1:
        reasons.append("AMBIGUOUS_STATE_PROFILE")

    selected_profile = matches[0] if len(matches) == 1 else None
    candidates: list[dict[str, Any]] = []
    selected_period: int | None = None
    selected_kind = "KEEP_UNKNOWN"
    if not reasons and selected_profile is not None:
        for period, estimate in sorted(
            selected_profile.complete_cycle_costs_by_period.items()
        ):
            if not estimate.known:
                continue
            candidates.append({
                "kind": "PERIOD",
                "period_revisions": int(period),
                "conservative_average_cost": float(estimate.upper) / period,
                "estimate": asdict(estimate),
            })
        never = selected_profile.never_cost
        if never.known:
            candidates.append({
                "kind": "NEVER",
                "period_revisions": None,
                "conservative_average_cost": float(never.upper),
                "estimate": asdict(never),
            })
        if not candidates:
            reasons.append("UNKNOWN_COST_CURVE")
        else:
            ranked = sorted(
                candidates,
                key=lambda row: (
                    float(row["conservative_average_cost"]),
                    -(row["period_revisions"] or 10**12),
                ),
            )
            winner = ranked[0]
            never_rows = [row for row in ranked if row["kind"] == "NEVER"]
            never_cost = (
                float(never_rows[0]["conservative_average_cost"])
                if never_rows else None
            )
            if winner["kind"] == "NEVER" or (
                never_cost is not None
                and never_cost - float(winner["conservative_average_cost"]) < gain
            ):
                selected_kind = "KEEP_NEVER"
            else:
                selected_kind = "PERIOD"
                selected_period = int(winner["period_revisions"])

    payload = {
        "schema": ONLINE_STATE_PLAN_SCHEMA,
        "status": "QUALIFIED" if not reasons else "KEEP_UNKNOWN",
        "source_identity": identity,
        "observed_state": asdict(state),
        "derived_redundancy_ratio": redundancy_ratio,
        "profile_id": None if selected_profile is None else selected_profile.profile_id,
        "selected_kind": selected_kind,
        "selected_period": selected_period,
        "candidates": candidates,
        "reasons": sorted(set(reasons)),
        "uses_future_events": False,
        "uses_gold": False,
        "uses_scenario_label": False,
        "tokenizes_candidates": False,
        "remote_rpc_required": False,
    }
    payload["plan_id"] = _plan_id(payload)
    return payload


def generalized_online_state_decision(
    *,
    plan: Mapping[str, Any],
    state: OnlineStateSnapshot,
    runtime_identity: Mapping[str, Any],
    execution_enabled: bool,
) -> dict[str, Any]:
    """Map a frozen state plan to KEEP, active Rebase, or a real SST arm."""

    if plan.get("schema") != ONLINE_STATE_PLAN_SCHEMA:
        raise GeneralizedPolicyError("unsupported online state plan schema")
    if not isinstance(execution_enabled, bool):
        raise GeneralizedPolicyError("execution_enabled must be boolean")
    state.validate()
    source = plan.get("source_identity")
    reasons = list(plan.get("reasons", []))
    if not isinstance(source, Mapping) or any(
        runtime_identity.get(field) != source.get(field)
        for field in ("document_epoch", "generation", "base_revision")
    ):
        reasons.append("PLAN_GENERATION_IDENTITY_STALE")
    selected_period = plan.get("selected_period")
    due = (
        isinstance(selected_period, int)
        and not isinstance(selected_period, bool)
        and state.revision_age >= selected_period
    )
    source_bound_opportunity = (
        state.lsm_opportunity_status == "ELIGIBLE_SOURCE_BOUND"
        and state.lsm_source_revision == runtime_identity.get("revision")
        and state.lsm_source_generation == runtime_identity.get("generation")
        and state.lsm_source_sha256 == runtime_identity.get("sha256")
    )
    profile_id = plan.get("profile_id")
    if reasons or plan.get("status") != "QUALIFIED":
        action = "KEEP_UNKNOWN"
    elif plan.get("selected_kind") == "KEEP_NEVER" or not due:
        action = "OPPORTUNITY_KEEP" if source_bound_opportunity else "KEEP"
    elif source_bound_opportunity:
        action = "ARM_WAIT_SST"
    else:
        action = "ACTIVE_REBASE"
    return {
        "schema": ONLINE_STATE_DECISION_SCHEMA,
        "action": action,
        "plan_id": plan.get("plan_id"),
        "profile_id": profile_id,
        "selected_period": selected_period,
        "current_revision_age": state.revision_age,
        "source_bound_compaction_opportunity": source_bound_opportunity,
        "observed_lsm_opportunity_status": state.lsm_opportunity_status,
        "reasons": sorted(set(reasons)),
        "execution_enabled": execution_enabled,
        "uses_future_events": False,
        "uses_gold": False,
    }


def _plan_id(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return "renewal-" + hashlib.sha256(encoded).hexdigest()


def generalized_renewal_period_plan(
    *,
    renewal_costs_by_period: Mapping[int, ScalarEstimate],
    age_costs: Sequence[AgeCostEstimate],
    queries_per_revision: float | None,
    regeneration: RegenerationChecks | None,
    config: RenewalPlanConfig,
    source_identity: Mapping[str, Any],
    complete_cycle_costs_by_period: Mapping[int, ScalarEstimate] | None = None,
) -> dict[str, Any]:
    """Choose and lock one empirically supported full renewable period.

    This is the V11 long-run planner, not the V10 four-Revision action window.
    Each candidate is the complete ``J_z(k)=[B_z(k)+sum c_z(i)]/k`` from the
    frozen past-only calibration.  A candidate without every age or its own
    ``B(k)`` is ineligible.  Near-tied candidates use the predeclared tolerance
    and choose the longer period, reducing maintenance without claiming a
    global optimum.  A decreasing curve whose best point is the evidence
    boundary remains provisional KEEP.
    """

    config.validate()
    required_identity = {
        "document_epoch", "generation", "revision", "base_revision", "sha256"
    }
    if set(source_identity) != required_identity:
        raise GeneralizedPolicyError("renewal source identity fields differ")
    identity = dict(source_identity)
    for field in ("document_epoch", "generation", "revision", "base_revision"):
        _nonnegative_int(identity[field], f"source_identity.{field}")
    if not isinstance(identity["sha256"], str) or not identity["sha256"]:
        raise GeneralizedPolicyError("source identity sha256 is required")
    if identity["revision"] < identity["base_revision"] or (
        config.history_cutoff_revision > 0
        and identity["revision"] < config.history_cutoff_revision
    ):
        raise GeneralizedPolicyError("renewal source precedes Base or calibration cutoff")

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    direct_cycle_costs = complete_cycle_costs_by_period or {}
    for period in config.supported_periods:
        direct_cycle = direct_cycle_costs.get(period)
        if direct_cycle is not None:
            direct_cycle.validate(f"complete_cycle_costs_by_period[{period}]")
            regeneration_failures = (
                ["UNKNOWN_REGENERATION_ASSUMPTION"]
                if regeneration is None else regeneration.failures()
            )
            if not direct_cycle.known:
                rejected.append({
                    "period_revisions": period,
                    "reason": direct_cycle.unknown_reason or "UNKNOWN_COST_CURVE",
                    "cost_scope": "DIRECT_COMPLETE_PERIOD",
                })
                continue
            if direct_cycle.sample_count < config.minimum_samples_per_age:
                rejected.append({
                    "period_revisions": period,
                    "reason": "INSUFFICIENT_COMPLETE_CYCLE_SAMPLES",
                    "sample_count": direct_cycle.sample_count,
                    "required_samples": config.minimum_samples_per_age,
                })
                continue
            if regeneration_failures:
                rejected.append({
                    "period_revisions": period,
                    "reason": "UNKNOWN_REGENERATION_ASSUMPTION",
                    "regeneration_failures": regeneration_failures,
                    "cost_scope": "DIRECT_COMPLETE_PERIOD",
                })
                continue
            candidates.append({
                "period_revisions": period,
                "B_scope": "DIAGNOSTIC_ONLY_NOT_USED_FOR_DIRECT_CYCLE_RANKING",
                "renewal_cost": (
                    None
                    if renewal_costs_by_period.get(period) is None
                    else asdict(renewal_costs_by_period[period])
                ),
                "cycle_cost": float(direct_cycle.point),
                "cycle_cost_lower": float(direct_cycle.lower),
                "cycle_cost_upper": float(direct_cycle.upper),
                "average_cost": float(direct_cycle.point) / period,
                "average_cost_lower": float(direct_cycle.lower) / period,
                "average_cost_upper": float(direct_cycle.upper) / period,
                "ages_required": [],
                "next_age_interval_cost": None,
                "calibration_uses_future_events": False,
                "cost_scope": "DIRECT_COMPLETE_PERIOD",
                "evidence_level": "EMPIRICAL_FINITE_TRACE",
                "complete_cycle_cost": asdict(direct_cycle),
            })
            continue
        renewal = renewal_costs_by_period.get(period)
        if renewal is None:
            rejected.append({"period_revisions": period, "reason": "UNKNOWN_B"})
            continue
        renewal.validate(f"renewal_costs_by_period[{period}]")
        if not renewal.known:
            rejected.append({
                "period_revisions": period,
                "reason": renewal.unknown_reason or "UNKNOWN_B",
            })
            continue
        calculation = generalized_average_cost(
            renewal_cost=renewal,
            age_costs=age_costs,
            queries_per_revision=queries_per_revision,
            first_query_accounting=config.first_query_accounting,
            regeneration=regeneration,
            minimum_samples_per_age=config.minimum_samples_per_age,
            objective_mode=config.objective_mode,
        )
        row = next(
            (
                item
                for item in calculation.get("candidates", [])
                if item.get("period_revisions") == period
            ),
            None,
        )
        if row is None:
            rejected.append({
                "period_revisions": period,
                "reason": "UNKNOWN_FUTURE_AGE_SUPPORT",
                "calculation_status": calculation.get("status"),
                "unknown_reasons": calculation.get("unknown_reasons", []),
            })
            continue
        if calculation.get("regeneration_failures"):
            rejected.append({
                "period_revisions": period,
                "reason": "UNKNOWN_REGENERATION_ASSUMPTION",
                "regeneration_failures": calculation["regeneration_failures"],
            })
            continue
        candidates.append({
            "period_revisions": period,
            "B_scope": "PER_PERIOD_B_K",
            "renewal_cost": asdict(renewal),
            "cycle_cost": row["cycle_cost"],
            "cycle_cost_lower": row["cycle_cost_lower"],
            "cycle_cost_upper": row["cycle_cost_upper"],
            "average_cost": row["average_cost"],
            "average_cost_lower": row["average_cost_lower"],
            "average_cost_upper": row["average_cost_upper"],
            "ages_required": row["ages_required"],
            "next_age_interval_cost": next(
                (
                    interval
                    for interval in calculation.get("age_interval_costs", [])
                    if interval.get("age") == period
                ),
                None,
            ),
            "calibration_uses_future_events": False,
        })

    by_period_identity = {
        int(row["period_revisions"]): row for row in candidates
    }
    adjacent_diagnostics: list[dict[str, Any]] = []
    for period in sorted(by_period_identity):
        current = by_period_identity[period]
        following = by_period_identity.get(period + 1)
        c_next = current.get("next_age_interval_cost")
        if following is None or not isinstance(c_next, Mapping):
            continue
        b_current = float(current["renewal_cost"]["point"])
        b_following = float(following["renewal_cost"]["point"])
        j_current = float(current["average_cost"])
        identity_delta = (
            float(c_next["point"])
            + b_following
            - b_current
            - j_current
        ) / (period + 1)
        direct_delta = float(following["average_cost"]) - j_current
        adjacent_diagnostics.append({
            "from_period": period,
            "to_period": period + 1,
            "c_at_new_age": float(c_next["point"]),
            "B_current": b_current,
            "B_next": b_following,
            "B_delta": b_following - b_current,
            "identity_delta": identity_delta,
            "direct_delta": direct_delta,
            "identity_absolute_error": abs(identity_delta - direct_delta),
            "formula": "[c(k)+B(k+1)-B(k)-J(k)]/(k+1)",
        })

    base_payload = {
        "schema": RENEWAL_PLAN_SCHEMA,
        "calibration_profile_id": config.calibration_profile_id,
        "selector_renderer_identity": config.selector_renderer_identity,
        "history_cutoff_revision": config.history_cutoff_revision,
        "history_cutoff_id": config.history_cutoff_id,
        "source_identity": identity,
        "supported_periods": list(config.supported_periods),
        "objective": config.objective_mode,
        "first_query_accounting": config.first_query_accounting,
        "queries_per_revision": queries_per_revision,
        "near_optimal_relative_tolerance": config.near_optimal_relative_tolerance,
        "capacity_budget_bytes": config.capacity_budget_bytes,
        "complete_cycle_costs_supplied": sorted(direct_cycle_costs),
        "candidates": candidates,
        "rejected_candidates": rejected,
        "adjacent_period_diagnostics": adjacent_diagnostics,
        "uses_future_events": False,
        "claims_global_optimum": False,
    }
    if not candidates:
        result = {
            **base_payload,
            "status": "KEEP_UNKNOWN",
            "selected_period": None,
            "planned_renewal_age": None,
            "selection_reason": "NO_COMPLETE_QUALIFIED_PERIOD",
        }
        result["plan_id"] = _plan_id(result)
        return result

    ranked = sorted(candidates, key=lambda row: (row["average_cost"], row["period_revisions"]))
    best = ranked[0]
    best_cost = float(best["average_cost"])
    threshold = best_cost * (1.0 + config.near_optimal_relative_tolerance)
    near = [row for row in ranked if float(row["average_cost"]) <= threshold]
    selected = max(near, key=lambda row: row["period_revisions"])
    maximum_supported = max(row["period_revisions"] for row in candidates)
    boundary = int(selected["period_revisions"]) == maximum_supported
    by_period = sorted(candidates, key=lambda row: row["period_revisions"])
    observed_strictly_decreasing = len(by_period) >= 2 and all(
        float(right["average_cost"]) < float(left["average_cost"])
        for left, right in zip(by_period, by_period[1:])
    )
    if boundary and observed_strictly_decreasing:
        status = "KEEP_PROVISIONAL"
        selected_period = planned = None
        reason = "BEST_AT_DECREASING_SUPPORT_BOUNDARY"
    else:
        status = "CALIBRATED_PERIOD_NOT_GLOBAL_OPTIMUM"
        selected_period = int(selected["period_revisions"])
        planned = selected_period
        reason = (
            "LONGEST_PREDECLARED_NEAR_OPTIMAL_PERIOD"
            if selected_period != int(best["period_revisions"])
            else "LOWEST_OBSERVED_COMPLETE_CYCLE_COST"
        )
    result = {
        **base_payload,
        "status": status,
        "candidate_ranking": [
            {**row, "rank": rank}
            for rank, row in enumerate(ranked, start=1)
        ],
        "best_observed_period": int(best["period_revisions"]),
        "selected_period": selected_period,
        "planned_renewal_age": planned,
        "selection_reason": reason,
        "best_at_observed_boundary": boundary,
        "observed_cost_strictly_decreasing": observed_strictly_decreasing,
        "period_locked_for_generation": selected_period is not None,
        "uncertainty": {
            "selected_average_cost_lower": selected["average_cost_lower"],
            "selected_average_cost_upper": selected["average_cost_upper"],
            "sample_gate_per_age": config.minimum_samples_per_age,
        },
    }
    result["plan_id"] = _plan_id(result)
    return result


def generalized_renewal_plan_decision(
    *,
    plan: Mapping[str, Any],
    runtime_identity: Mapping[str, Any],
    current_revision_age: int,
    gates: DecisionGates,
) -> dict[str, Any]:
    """Evaluate a locked plan without recomputing prompts or moving its age."""

    if plan.get("schema") != RENEWAL_PLAN_SCHEMA:
        raise GeneralizedPolicyError("unsupported renewal plan schema")
    age = _nonnegative_int(current_revision_age, "current_revision_age")
    if not isinstance(gates, DecisionGates):
        raise GeneralizedPolicyError("renewal decision requires DecisionGates")
    source = plan.get("source_identity")
    if not isinstance(source, Mapping):
        raise GeneralizedPolicyError("renewal plan source identity missing")
    reasons: list[str] = []
    if (
        runtime_identity.get("document_epoch") != source.get("document_epoch")
        or runtime_identity.get("generation") != source.get("generation")
        or runtime_identity.get("base_revision") != source.get("base_revision")
    ):
        reasons.append("PLAN_GENERATION_IDENTITY_STALE")
    gate_reason = {
        "native_owner_generation_legal": "UNKNOWN_OWNER_OR_NATIVE",
        "quality_qualified": "UNKNOWN_QUALITY",
        "resource_capacity_qualified": "UNKNOWN_CAPACITY",
        "eager_ready_path_qualified": "UNKNOWN_READY",
        "selector_identity_matches": "UNKNOWN_SELECTOR_IDENTITY",
        "maintenance_opportunity_eligible": "UNKNOWN_READY",
    }
    for field, reason in gate_reason.items():
        if getattr(gates, field) is not True:
            reasons.append(reason)
    planned = plan.get("planned_renewal_age")
    if plan.get("status") == "KEEP_PROVISIONAL":
        action = "KEEP_PROVISIONAL"
    elif not isinstance(planned, int) or isinstance(planned, bool) or planned < 1:
        action = "KEEP_UNKNOWN"
        reasons.append("UNKNOWN_FUTURE_AGE_SUPPORT")
    elif reasons:
        action = "KEEP_UNKNOWN"
    elif age >= planned:
        action = "REBASE_CANDIDATE"
    else:
        action = "KEEP"
    return {
        "schema": RENEWAL_DECISION_SCHEMA,
        "action": action,
        "reasons": sorted(set(reasons)),
        "plan_id": plan.get("plan_id"),
        "current_revision_age": age,
        "planned_renewal_age": planned,
        "period_locked_for_generation": plan.get("period_locked_for_generation") is True,
        "uses_future_events": False,
        "recomputes_candidate_prompts": False,
        "moves_planned_age": False,
        "execution_enabled": gates.experimental_execution_enabled is True,
    }


_RUNTIME_STATE_FIELDS = {
    "revision",
    "generation",
    "current_revision_age",
    "ordered_patch_count",
    "folded_effective_span_count",
    "selected_view",
    "cache_tier",
    "ready_state",
}


def generalized_bounded_gain_decision(
    *,
    calculation: Mapping[str, Any],
    config: BoundedGainConfig,
    gates: DecisionGates,
    runtime_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare KEEP and Rebase over one empirically supported finite window.

    This is an action qualification, not an estimator of a globally optimal
    period.  KEEP uses the observed costs at the current runtime age; Rebase
    pays the matched renewal cost and then uses ages starting at zero.  The
    conservative gain is ``KEEP.lower - REBASE.upper``.  Missing age support,
    units, or regeneration evidence remains UNKNOWN.
    """

    config.validate()
    missing_state = sorted(_RUNTIME_STATE_FIELDS - set(runtime_state))
    if missing_state:
        raise GeneralizedPolicyError(
            f"runtime state missing fields: {missing_state}"
        )
    age = _nonnegative_int(
        runtime_state["current_revision_age"], "runtime.current_revision_age"
    )
    revision = _nonnegative_int(runtime_state["revision"], "runtime.revision")
    generation = _nonnegative_int(runtime_state["generation"], "runtime.generation")
    patch_count = _nonnegative_int(
        runtime_state["ordered_patch_count"], "runtime.ordered_patch_count"
    )
    effective_spans = _nonnegative_int(
        runtime_state["folded_effective_span_count"],
        "runtime.folded_effective_span_count",
    )
    if revision < config.known_history_cutoff_revision:
        raise GeneralizedPolicyError("runtime revision precedes calibration cutoff")
    for field in ("selected_view", "cache_tier", "ready_state"):
        if not isinstance(runtime_state[field], str) or not runtime_state[field]:
            raise GeneralizedPolicyError(f"runtime.{field} must be non-empty text")

    reasons: list[str] = []
    gate_reason = {
        "native_owner_generation_legal": "UNKNOWN_OWNER_OR_NATIVE",
        "quality_qualified": "UNKNOWN_QUALITY",
        "resource_capacity_qualified": "UNKNOWN_CAPACITY",
        "eager_ready_path_qualified": "UNKNOWN_READY",
        "selector_identity_matches": "UNKNOWN_SELECTOR_IDENTITY",
        "maintenance_opportunity_eligible": "UNKNOWN_READY",
    }
    for field, reason in gate_reason.items():
        if getattr(gates, field) is not True:
            reasons.append(reason)
    if calculation.get("objective_mode") != config.objective_mode:
        reasons.append("UNKNOWN_RESOURCE_UNIT")
    if calculation.get("regeneration_failures"):
        reasons.append("UNKNOWN_REGENERATION_ASSUMPTION")
    renewal = calculation.get("renewal_cost")
    raw_ages = calculation.get("age_interval_costs")
    if not isinstance(renewal, Mapping) or not isinstance(raw_ages, list):
        reasons.append("UNKNOWN_COST_CURVE")
        renewal = {}
        raw_ages = []
    age_rows = {
        int(row["age"]): row
        for row in raw_ages
        if isinstance(row, Mapping)
        and isinstance(row.get("age"), int)
        and not isinstance(row.get("age"), bool)
    }
    horizon = config.comparison_horizon_revisions
    keep_ages = list(range(age, age + horizon))
    rebase_ages = list(range(horizon))
    if any(index not in age_rows for index in keep_ages + rebase_ages):
        reasons.append("UNKNOWN_FUTURE_AGE_SUPPORT")

    cost: dict[str, Any] | None = None
    if not reasons:
        try:
            b_point = _number(renewal.get("point"), "renewal.point", nonnegative=True)
            b_lower = _number(renewal.get("lower"), "renewal.lower", nonnegative=True)
            b_upper = _number(renewal.get("upper"), "renewal.upper", nonnegative=True)
            keep_point = sum(
                _number(age_rows[index]["point"], "keep.point", nonnegative=True)
                for index in keep_ages
            )
            keep_lower = sum(
                _number(age_rows[index]["lower"], "keep.lower", nonnegative=True)
                for index in keep_ages
            )
            keep_upper = sum(
                _number(age_rows[index]["upper"], "keep.upper", nonnegative=True)
                for index in keep_ages
            )
            rebase_point = b_point + sum(
                _number(age_rows[index]["point"], "rebase.point", nonnegative=True)
                for index in rebase_ages
            )
            rebase_lower = b_lower + sum(
                _number(age_rows[index]["lower"], "rebase.lower", nonnegative=True)
                for index in rebase_ages
            )
            rebase_upper = b_upper + sum(
                _number(age_rows[index]["upper"], "rebase.upper", nonnegative=True)
                for index in rebase_ages
            )
        except GeneralizedPolicyError:
            reasons.append("UNKNOWN_COST_CURVE")
        else:
            cost = {
                "unit": calculation.get("unit"),
                "keep": {
                    "ages": keep_ages,
                    "point": keep_point,
                    "lower": keep_lower,
                    "upper": keep_upper,
                },
                "rebase": {
                    "ages": rebase_ages,
                    "renewal_cost_included_once": True,
                    "point": rebase_point,
                    "lower": rebase_lower,
                    "upper": rebase_upper,
                },
                "gain_keep_minus_rebase": {
                    "point": keep_point - rebase_point,
                    "conservative_lower": keep_lower - rebase_upper,
                    "upper": keep_upper - rebase_lower,
                    "required_lower_bound": config.minimum_conservative_gain,
                },
            }

    if reasons:
        action = "KEEP_UNKNOWN"
    else:
        assert cost is not None
        gain = cost["gain_keep_minus_rebase"]["conservative_lower"]
        action = (
            "REBASE_CANDIDATE"
            if gain > config.minimum_conservative_gain
            else "KEEP"
        )
        if action == "REBASE_CANDIDATE" and not gates.experimental_execution_enabled:
            action = "KEEP_BLOCKED"
            reasons.append("EXPERIMENTAL_EXECUTION_SWITCH_DISABLED")

    return {
        "schema": BOUNDED_GAIN_SCHEMA,
        "qualification": "EXPERIMENTAL_BOUNDED_GAIN_NOT_OPTIMAL_PERIOD",
        "action": action,
        "reasons": sorted(set(reasons)),
        "objective_mode": config.objective_mode,
        "comparison_horizon_revisions": horizon,
        "known_history_cutoff_revision": config.known_history_cutoff_revision,
        "calibration_run_ids": list(config.calibration_run_ids),
        "query_rate_source": config.query_rate_source,
        "runtime_state": {
            **dict(runtime_state),
            "selector_compresses_history_observed": effective_spans < patch_count,
            "runtime_state_not_frozen_answer": True,
        },
        "cost_comparison": cost,
        "gates": asdict(gates),
        "uses_future_events": False,
        "claims_optimal_period": False,
        "native_execution_required_by_caller": action == "REBASE_CANDIDATE",
        "mutates_generation": False,
        "runtime_identity": {"revision": revision, "generation": generation},
    }


def generalized_policy_decision(
    *,
    calculation: Mapping[str, Any],
    current_revision_age: int,
    mode: str,
    gates: DecisionGates,
    selector_compresses_history: bool,
    recent_marginal_growth_observed: bool | None,
) -> dict[str, Any]:
    """Make an explainable, past-only decision at a maintenance opportunity."""

    age = _nonnegative_int(current_revision_age, "current_revision_age")
    if mode not in MODES:
        raise GeneralizedPolicyError("unsupported policy mode")
    reasons: list[str] = []
    gate_reason = {
        "native_owner_generation_legal": "UNKNOWN_OWNER_OR_NATIVE",
        "quality_qualified": "UNKNOWN_QUALITY",
        "resource_capacity_qualified": "UNKNOWN_CAPACITY",
        "eager_ready_path_qualified": "UNKNOWN_READY",
        "selector_identity_matches": "UNKNOWN_SELECTOR_IDENTITY",
        "maintenance_opportunity_eligible": "UNKNOWN_READY",
    }
    for name, reason in gate_reason.items():
        if getattr(gates, name) is not True:
            reasons.append(reason)

    best = calculation.get("best_observed_period")
    if calculation.get("status") == "UNKNOWN" or best is None:
        reasons.extend(str(reason) for reason in calculation.get("unknown_reasons", ()))
        action = "KEEP_UNKNOWN"
    elif calculation.get("regeneration_failures"):
        reasons.append("UNKNOWN_REGENERATION_ASSUMPTION")
        action = "KEEP_UNKNOWN"
    elif calculation.get("best_at_observed_boundary"):
        reasons.append("UNKNOWN_FUTURE_AGE_SUPPORT")
        action = "KEEP"
    elif age < int(best):
        action = "KEEP"
        reasons.append("CURRENT_AGE_BELOW_BEST_OBSERVED_PERIOD")
    elif selector_compresses_history and recent_marginal_growth_observed is False:
        action = "KEEP"
        reasons.append("SELECTOR_COMPRESSED_NO_OBSERVED_MARGINAL_GROWTH")
    elif reasons:
        action = "KEEP_BLOCKED"
    else:
        action = "REBASE_CANDIDATE"

    if mode == "GENERALIZED_AVERAGE_COST_EXECUTE_EXPERIMENTAL":
        if not gates.experimental_execution_enabled:
            reasons.append("EXPERIMENTAL_EXECUTION_SWITCH_DISABLED")
            if action == "REBASE_CANDIDATE":
                action = "KEEP_BLOCKED"
        elif action == "REBASE_CANDIDATE" and not calculation.get("best_interval_separated"):
            reasons.append("BEST_INTERVAL_NOT_SEPARATED")
            action = "KEEP_BLOCKED"
        elif action == "REBASE_CANDIDATE":
            action = "REBASE_EXECUTE_EXPERIMENTAL"

    return {
        "schema": DECISION_SCHEMA,
        "mode": mode,
        "current_revision_age": age,
        "recommended_period_revisions": best,
        "action": action,
        "reasons": sorted(set(reasons)),
        "calculation_status": calculation.get("status"),
        "observed_age_support": calculation.get("observed_age_support", []),
        "candidate_ranking": calculation.get("candidate_ranking", []),
        "renewal_cost": calculation.get("renewal_cost"),
        "queries_per_revision": calculation.get("queries_per_revision"),
        "gates": asdict(gates),
        "uses_future_events": False,
        "mutates_generation": False,
        "native_execution_required_by_caller": action == "REBASE_EXECUTE_EXPERIMENTAL",
    }
