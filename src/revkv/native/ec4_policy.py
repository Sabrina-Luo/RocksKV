"""Explainable EC4 request-view and maintenance decisions.

The two decisions in this module are intentionally independent:

* a request chooses one of ``ORDERED``, ``LATEST_BLOCKS``,
  ``FOLDED_UPDATES_V2`` or ``FULL_LATEST``;
* document maintenance chooses ``KEEP`` or ``REBASE``.

Only evidence for the *current* request is accepted.  There is no future-access
forecast input.  Missing measurements remain ``UNKNOWN`` and therefore cannot
win a numerical cost comparison by behaving like zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence


class PolicyContractError(ValueError):
    """An EC4 policy input is malformed or unsafe to interpret."""


class Representation(str, Enum):
    ORDERED = "ORDERED"
    LATEST_BLOCKS = "LATEST_BLOCKS"
    FOLDED_UPDATES_V2 = "FOLDED_UPDATES_V2"
    FULL_LATEST = "FULL_LATEST"


class MaintenanceAction(str, Enum):
    KEEP = "KEEP"
    REBASE = "REBASE"


class MaintenanceMode(str, Enum):
    NONE = "NONE"
    ACTIVE_CPU = "ACTIVE_CPU"
    NATURAL_SST_OPPORTUNITY = "NATURAL_SST_OPPORTUNITY"


class GateStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class ObservationStatus(str, Enum):
    OBSERVED = "OBSERVED"
    CONFIGURED = "CONFIGURED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNKNOWN = "UNKNOWN"


class SemanticRisk(str, Enum):
    LOW = "LOW"
    HIGH = "HIGH"
    UNKNOWN = "UNKNOWN"


class Accounting(str, Enum):
    ADDEND = "ADDEND"
    CONTEXT_ONLY = "CONTEXT_ONLY"


def _nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PolicyContractError(f"{name} must be a non-negative integer")
    return value


def _positive_int(value: object, name: str) -> int:
    parsed = _nonnegative_int(value, name)
    if parsed == 0:
        raise PolicyContractError(f"{name} must be positive")
    return parsed


def _enum(value: object, kind: type[Enum], name: str) -> Enum:
    try:
        return kind(value)  # type: ignore[call-arg]
    except (TypeError, ValueError) as exc:
        raise PolicyContractError(f"{name} is invalid") from exc


@dataclass(frozen=True)
class Gate:
    """One independently auditable qualification gate."""

    status: GateStatus | str
    reason: str
    source: str

    def validate(self, name: str) -> "Gate":
        _enum(self.status, GateStatus, f"{name}.status")
        if not isinstance(self.reason, str) or not self.reason:
            raise PolicyContractError(f"{name}.reason must be non-empty text")
        if not isinstance(self.source, str) or not self.source:
            raise PolicyContractError(f"{name}.source must be non-empty text")
        return self

    def to_dict(self) -> dict[str, str]:
        return {
            "status": GateStatus(self.status).value,
            "reason": self.reason,
            "source": self.source,
        }


@dataclass(frozen=True)
class CostObservation:
    """A current-request cost observation.

    ``UNKNOWN`` never carries a value.  ``NOT_APPLICABLE`` is the only way to
    express an explicit zero, preventing an unavailable metric from silently
    becoming a free operation.  ``CONTEXT_ONLY`` observations are reported but
    not summed, which avoids adding nested spans to their enclosing span.
    """

    name: str
    status: ObservationStatus | str
    value_ns: int | None
    source: str
    boundary: str
    accounting: Accounting | str = Accounting.ADDEND
    reason: str | None = None

    def validate(self) -> "CostObservation":
        if not isinstance(self.name, str) or not self.name:
            raise PolicyContractError("cost name must be non-empty text")
        status = _enum(self.status, ObservationStatus, f"{self.name}.status")
        _enum(self.accounting, Accounting, f"{self.name}.accounting")
        if not isinstance(self.source, str) or not self.source:
            raise PolicyContractError(f"{self.name}.source must be non-empty text")
        if not isinstance(self.boundary, str) or not self.boundary:
            raise PolicyContractError(f"{self.name}.boundary must be non-empty text")
        if status is ObservationStatus.UNKNOWN:
            if self.value_ns is not None:
                raise PolicyContractError(
                    f"{self.name} UNKNOWN must not carry a numeric value"
                )
            if not isinstance(self.reason, str) or not self.reason:
                raise PolicyContractError(
                    f"{self.name} UNKNOWN requires a non-empty reason"
                )
        else:
            if self.value_ns is None:
                raise PolicyContractError(
                    f"{self.name} {status.value} requires value_ns"
                )
            _nonnegative_int(self.value_ns, f"{self.name}.value_ns")
            if status is ObservationStatus.NOT_APPLICABLE and self.value_ns != 0:
                raise PolicyContractError(
                    f"{self.name} NOT_APPLICABLE must be an explicit zero"
                )
        return self

    @property
    def known(self) -> bool:
        return ObservationStatus(self.status) is not ObservationStatus.UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": ObservationStatus(self.status).value,
            "value_ns": self.value_ns,
            "unit": "ns",
            "source": self.source,
            "boundary": self.boundary,
            "accounting": Accounting(self.accounting).value,
            "reason": self.reason,
        }


def observed_cost(
    name: str,
    value_ns: int,
    *,
    source: str,
    boundary: str,
    accounting: Accounting = Accounting.ADDEND,
) -> CostObservation:
    return CostObservation(
        name=name,
        status=ObservationStatus.OBSERVED,
        value_ns=value_ns,
        source=source,
        boundary=boundary,
        accounting=accounting,
    ).validate()


def unknown_cost(
    name: str,
    *,
    source: str,
    boundary: str,
    reason: str,
    accounting: Accounting = Accounting.ADDEND,
) -> CostObservation:
    return CostObservation(
        name=name,
        status=ObservationStatus.UNKNOWN,
        value_ns=None,
        source=source,
        boundary=boundary,
        accounting=accounting,
        reason=reason,
    ).validate()


@dataclass(frozen=True)
class RepresentationCandidate:
    representation: Representation | str
    support: Gate
    quality: Gate
    context: Gate
    costs: tuple[CostObservation, ...]
    cache_tier: str = "UNKNOWN"

    def validate(self) -> "RepresentationCandidate":
        _enum(self.representation, Representation, "representation")
        self.support.validate("support")
        self.quality.validate("quality")
        self.context.validate("context")
        if not isinstance(self.costs, tuple):
            raise PolicyContractError("candidate costs must be a tuple")
        seen: set[str] = set()
        for cost in self.costs:
            if not isinstance(cost, CostObservation):
                raise PolicyContractError("candidate costs must be CostObservation")
            cost.validate()
            if cost.name in seen:
                raise PolicyContractError(f"duplicate cost component {cost.name}")
            seen.add(cost.name)
        if not isinstance(self.cache_tier, str) or not self.cache_tier:
            raise PolicyContractError("cache_tier must be non-empty text")
        return self


@dataclass(frozen=True)
class ViewPolicyConfig:
    """Configured tie/fallback order; not a learned future-use model."""

    safe_priority: tuple[Representation, ...] = (
        Representation.ORDERED,
        Representation.FOLDED_UPDATES_V2,
        Representation.FULL_LATEST,
        Representation.LATEST_BLOCKS,
    )

    def __post_init__(self) -> None:
        if set(self.safe_priority) != set(Representation):
            raise PolicyContractError(
                "safe_priority must contain every representation exactly once"
            )


def _candidate_trace(candidate: RepresentationCandidate) -> dict[str, Any]:
    candidate.validate()
    gates = {
        "support": candidate.support.to_dict(),
        "quality": candidate.quality.to_dict(),
        "context": candidate.context.to_dict(),
    }
    filters: list[str] = []
    for name, gate in gates.items():
        if gate["status"] == GateStatus.FAIL.value:
            filters.append(f"{name.upper()}_FAIL")
        elif gate["status"] == GateStatus.UNKNOWN.value:
            filters.append(f"{name.upper()}_NOT_PROVEN")

    addends = [
        cost for cost in candidate.costs if Accounting(cost.accounting) is Accounting.ADDEND
    ]
    missing = [cost.name for cost in addends if not cost.known]
    # An empty set of addends is not a measured zero-cost request.
    if not addends:
        missing = ["CURRENT_REQUEST_TOTAL_NOT_SUPPLIED"]
    total = None if missing else sum(int(cost.value_ns or 0) for cost in addends)
    return {
        "representation": Representation(candidate.representation).value,
        "eligible": not filters,
        "filter_reasons": filters,
        "gates": gates,
        "cache_tier": candidate.cache_tier,
        "costs": [cost.to_dict() for cost in candidate.costs],
        "current_request_total": {
            "status": "UNKNOWN" if missing else "OBSERVED_OR_CONFIGURED",
            "value_ns": total,
            "unit": "ns",
            "missing_addends": missing,
            "nested_spans_excluded": True,
        },
    }


def choose_representation(
    candidates: Sequence[RepresentationCandidate],
    *,
    requested: Representation | str | None = None,
    config: ViewPolicyConfig | None = None,
) -> dict[str, Any]:
    """Choose a qualified view using only costs for the current request."""

    policy = config or ViewPolicyConfig()
    traces = [_candidate_trace(candidate) for candidate in candidates]
    names = [row["representation"] for row in traces]
    if len(names) != len(set(names)):
        raise PolicyContractError("representation candidates must be unique")
    if set(names) != {item.value for item in Representation}:
        raise PolicyContractError("all representation candidates are required")
    addend_contracts = {
        tuple(
            sorted(
                (cost.name, cost.boundary, Accounting(cost.accounting).value)
                for cost in candidate.costs
                if Accounting(cost.accounting) is Accounting.ADDEND
            )
        )
        for candidate in candidates
    }
    if len(addend_contracts) != 1 or not next(iter(addend_contracts), ()):
        raise PolicyContractError(
            "all candidates must declare the same non-empty ADDEND names, "
            "boundaries, and accounting; use UNKNOWN or NOT_APPLICABLE instead "
            "of omitting a component"
        )

    explicit = None
    if requested is not None:
        explicit = _enum(requested, Representation, "requested").value
        row = next(item for item in traces if item["representation"] == explicit)
        if row["eligible"]:
            chosen = explicit
            selection = "EXPLICIT_QUALIFIED_REQUEST"
        else:
            chosen = None
            selection = "EXPLICIT_REQUEST_FILTERED"
    else:
        chosen = None
        selection = "AUTO"

    eligible = [row for row in traces if row["eligible"]]
    if chosen is None:
        comparable = [
            row
            for row in eligible
            if row["current_request_total"]["status"]
            == "OBSERVED_OR_CONFIGURED"
        ]
        priority = {value.value: index for index, value in enumerate(policy.safe_priority)}
        if comparable:
            selected = min(
                comparable,
                key=lambda row: (
                    row["current_request_total"]["value_ns"],
                    priority[row["representation"]],
                ),
            )
            chosen = selected["representation"]
            selection = (
                "CURRENT_REQUEST_MIN_COST"
                if requested is None
                else "SAFE_FALLBACK_CURRENT_REQUEST_MIN_COST"
            )
        elif eligible:
            chosen = min(eligible, key=lambda row: priority[row["representation"]])[
                "representation"
            ]
            selection = (
                "CONFIGURED_SAFE_PRIORITY_COST_INCOMPARABLE"
                if requested is None
                else "SAFE_FALLBACK_COST_INCOMPARABLE"
            )
        else:
            selection = "NO_QUALIFIED_REPRESENTATION"

    return {
        "schema": "rockskv.ec4.view-decision.v1",
        "decision_axis": "REQUEST_REPRESENTATION",
        "selected_representation": chosen,
        "requested_representation": explicit,
        "selection_reason": selection,
        "candidates": traces,
        "uses_future_access_prediction": False,
        "future_access_inputs": [],
        "mutates_generation": False,
        "maintenance_action": None,
    }


@dataclass(frozen=True)
class MaintenanceHistory:
    """Caller-persisted debounce/cooldown state for one document generation."""

    source_generation: int
    soft_signal_streak: int = 0
    last_rebase_revision: int | None = None
    last_rebase_time_ns: int | None = None

    def validate(self) -> "MaintenanceHistory":
        _positive_int(self.source_generation, "history.source_generation")
        _nonnegative_int(self.soft_signal_streak, "history.soft_signal_streak")
        for name in ("last_rebase_revision", "last_rebase_time_ns"):
            value = getattr(self, name)
            if value is not None:
                _nonnegative_int(value, f"history.{name}")
        return self


@dataclass(frozen=True)
class MaintenanceInputs:
    revision: int
    generation: int
    patch_count: int
    patch_bytes: int
    read_projection_cost_ns: CostObservation
    semantic_risk: SemanticRisk | str
    source_reconstruction: Gate
    publication_safety: Gate
    natural_sst_opportunity: Gate
    hot_cache_protection: Gate
    now_ns: int

    def validate(self) -> "MaintenanceInputs":
        _positive_int(self.revision, "revision")
        _positive_int(self.generation, "generation")
        _nonnegative_int(self.patch_count, "patch_count")
        _nonnegative_int(self.patch_bytes, "patch_bytes")
        self.read_projection_cost_ns.validate()
        _enum(self.semantic_risk, SemanticRisk, "semantic_risk")
        self.source_reconstruction.validate("source_reconstruction")
        self.publication_safety.validate("publication_safety")
        self.natural_sst_opportunity.validate("natural_sst_opportunity")
        self.hot_cache_protection.validate("hot_cache_protection")
        _nonnegative_int(self.now_ns, "now_ns")
        return self


@dataclass(frozen=True)
class MaintenancePolicyConfig:
    soft_patch_count: int = 4
    hard_patch_count: int = 12
    hard_patch_bytes: int = 64 * 1024
    hard_projection_cost_ns: int = 5_000_000
    debounce_observations: int = 2
    cooldown_revisions: int = 2
    cooldown_ns: int = 1_000_000_000

    def __post_init__(self) -> None:
        _positive_int(self.soft_patch_count, "soft_patch_count")
        _positive_int(self.hard_patch_count, "hard_patch_count")
        if self.hard_patch_count < self.soft_patch_count:
            raise PolicyContractError("hard_patch_count must be >= soft_patch_count")
        _positive_int(self.hard_patch_bytes, "hard_patch_bytes")
        _positive_int(self.hard_projection_cost_ns, "hard_projection_cost_ns")
        _positive_int(self.debounce_observations, "debounce_observations")
        _nonnegative_int(self.cooldown_revisions, "cooldown_revisions")
        _nonnegative_int(self.cooldown_ns, "cooldown_ns")


def _gate_pass(gate: Gate) -> bool:
    return GateStatus(gate.status) is GateStatus.PASS


def decide_maintenance(
    inputs: MaintenanceInputs,
    history: MaintenanceHistory,
    *,
    config: MaintenancePolicyConfig | None = None,
) -> dict[str, Any]:
    """Choose KEEP/REBASE without consulting the request-view decision."""

    inputs.validate()
    history.validate()
    policy = config or MaintenancePolicyConfig()
    if history.source_generation != inputs.generation:
        raise PolicyContractError("history generation does not match source generation")
    if (
        history.last_rebase_revision is not None
        and history.last_rebase_revision > inputs.revision
    ):
        raise PolicyContractError("last_rebase_revision is newer than the input")
    if (
        history.last_rebase_time_ns is not None
        and history.last_rebase_time_ns > inputs.now_ns
    ):
        raise PolicyContractError("last_rebase_time_ns is newer than now_ns")

    hard_reasons: list[str] = []
    if inputs.patch_count >= policy.hard_patch_count:
        hard_reasons.append("PATCH_COUNT_HARD_LIMIT")
    if inputs.patch_bytes >= policy.hard_patch_bytes:
        hard_reasons.append("PATCH_BYTES_HARD_LIMIT")
    if (
        ObservationStatus(inputs.read_projection_cost_ns.status)
        is ObservationStatus.OBSERVED
        and inputs.read_projection_cost_ns.known
        and inputs.read_projection_cost_ns.value_ns is not None
        and inputs.read_projection_cost_ns.value_ns >= policy.hard_projection_cost_ns
    ):
        hard_reasons.append("OBSERVED_PROJECTION_COST_HARD_LIMIT")
    if SemanticRisk(inputs.semantic_risk) is SemanticRisk.HIGH:
        hard_reasons.append("SEMANTIC_RISK_HIGH")

    soft_signal = inputs.patch_count >= policy.soft_patch_count
    streak = history.soft_signal_streak + 1 if soft_signal else 0
    safety_gates = {
        "source_reconstruction": inputs.source_reconstruction.to_dict(),
        "publication_safety": inputs.publication_safety.to_dict(),
    }
    unsafe = [name for name, gate in safety_gates.items() if gate["status"] != "PASS"]

    revision_cooldown = (
        history.last_rebase_revision is not None
        and inputs.revision - history.last_rebase_revision < policy.cooldown_revisions
    )
    time_cooldown = (
        history.last_rebase_time_ns is not None
        and inputs.now_ns - history.last_rebase_time_ns < policy.cooldown_ns
    )
    cooldown = revision_cooldown or time_cooldown
    opportunity = GateStatus(inputs.natural_sst_opportunity.status)
    cache = GateStatus(inputs.hot_cache_protection.status)

    action = MaintenanceAction.KEEP
    mode = MaintenanceMode.NONE
    reasons: list[str] = []
    if unsafe:
        reasons.extend(f"{name.upper()}_NOT_PROVEN" for name in unsafe)
    elif hard_reasons:
        # Hard safety/quality bounds are allowed to override policy cooldown.
        action = MaintenanceAction.REBASE
        mode = MaintenanceMode.ACTIVE_CPU
        reasons.extend(hard_reasons)
        if cooldown:
            reasons.append("HARD_LIMIT_OVERRIDES_COOLDOWN")
    elif not soft_signal:
        reasons.append("BELOW_SOFT_MAINTENANCE_THRESHOLD")
    elif cache is GateStatus.PASS:
        reasons.append("HOT_CACHE_PROTECTED")
    elif cache is GateStatus.UNKNOWN:
        reasons.append("CACHE_PROTECTION_UNKNOWN")
    elif opportunity is GateStatus.UNKNOWN:
        reasons.append("NATURAL_SST_OPPORTUNITY_UNKNOWN")
    elif opportunity is GateStatus.FAIL:
        reasons.append("NO_NATURAL_SST_OPPORTUNITY")
    elif cooldown:
        reasons.append("REBASE_COOLDOWN_ACTIVE")
    elif streak < policy.debounce_observations:
        reasons.append("SOFT_SIGNAL_DEBOUNCE")
    else:
        action = MaintenanceAction.REBASE
        mode = MaintenanceMode.NATURAL_SST_OPPORTUNITY
        reasons.append("SOFT_LIMIT_AT_OBSERVED_NATURAL_SST_OPPORTUNITY")

    next_history = MaintenanceHistory(
        source_generation=(
            inputs.generation + 1
            if action is MaintenanceAction.REBASE
            else inputs.generation
        ),
        soft_signal_streak=0 if action is MaintenanceAction.REBASE else streak,
        last_rebase_revision=(
            inputs.revision
            if action is MaintenanceAction.REBASE
            else history.last_rebase_revision
        ),
        last_rebase_time_ns=(
            inputs.now_ns
            if action is MaintenanceAction.REBASE
            else history.last_rebase_time_ns
        ),
    )
    return {
        "schema": "rockskv.ec4.maintenance-decision.v1",
        "decision_axis": "DOCUMENT_MAINTENANCE",
        "action": action.value,
        "mode": mode.value,
        "reasons": reasons,
        "hard_reasons": hard_reasons,
        "inputs": {
            "revision": inputs.revision,
            "generation": inputs.generation,
            "patch_count": inputs.patch_count,
            "patch_bytes": inputs.patch_bytes,
            "read_projection_cost": inputs.read_projection_cost_ns.to_dict(),
            "semantic_risk": SemanticRisk(inputs.semantic_risk).value,
            "natural_sst_opportunity": inputs.natural_sst_opportunity.to_dict(),
            "hot_cache_protection": inputs.hot_cache_protection.to_dict(),
        },
        "safety_gates": safety_gates,
        "policy_state": {
            "soft_signal": soft_signal,
            "soft_signal_streak": streak,
            "debounce_observations": policy.debounce_observations,
            "cooldown_active": cooldown,
            "revision_cooldown_active": revision_cooldown,
            "time_cooldown_active": time_cooldown,
        },
        "next_history": {
            "source_generation": next_history.source_generation,
            "soft_signal_streak": next_history.soft_signal_streak,
            "last_rebase_revision": next_history.last_rebase_revision,
            "last_rebase_time_ns": next_history.last_rebase_time_ns,
        },
        "apply_rebase_history_only_after_successful_publication": True,
        "uses_future_access_prediction": False,
        "future_access_inputs": [],
        "request_representation": None,
    }


def decide_joint(
    candidates: Sequence[RepresentationCandidate],
    maintenance_inputs: MaintenanceInputs,
    maintenance_history: MaintenanceHistory,
    *,
    requested: Representation | str | None = None,
    view_config: ViewPolicyConfig | None = None,
    maintenance_config: MaintenancePolicyConfig | None = None,
) -> dict[str, Any]:
    """Return the two independent decisions in one audit envelope."""

    view = choose_representation(candidates, requested=requested, config=view_config)
    maintenance = decide_maintenance(
        maintenance_inputs,
        maintenance_history,
        config=maintenance_config,
    )
    return {
        "schema": "rockskv.ec4.joint-policy-trace.v1",
        "view": view,
        "maintenance": maintenance,
        "axes_independent": True,
        "view_choice_triggers_rebase": False,
        "uses_future_access_prediction": False,
        "future_access_inputs": [],
    }


__all__ = [
    "Accounting",
    "CostObservation",
    "Gate",
    "GateStatus",
    "MaintenanceAction",
    "MaintenanceHistory",
    "MaintenanceInputs",
    "MaintenanceMode",
    "MaintenancePolicyConfig",
    "ObservationStatus",
    "PolicyContractError",
    "Representation",
    "RepresentationCandidate",
    "SemanticRisk",
    "ViewPolicyConfig",
    "choose_representation",
    "decide_joint",
    "decide_maintenance",
    "observed_cost",
    "unknown_cost",
]
