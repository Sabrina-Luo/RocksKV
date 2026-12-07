"""Research-only V27 periodic cost and source-bound access controller."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from statistics import median
from typing import Any, Mapping, Sequence


def _number(x, *, signed=False):
    if type(x) not in (float, int) or not math.isfinite(x) or (x < 0 and not signed):
        raise ValueError("invalid or missing observed cost")
    return float(x)


@dataclass(frozen=True)
class Source:
    epoch: int
    generation: int
    revision: int
    base: int
    sha256: str

    def __post_init__(self):
        if (any(type(x) is not int or x < 1 for x in
                (self.epoch, self.generation, self.revision, self.base))
                or self.base > self.revision or not isinstance(self.sha256, str)
                or len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256)):
            raise ValueError("invalid committed source")

    @property
    def age(self):
        return self.revision - self.base

    @classmethod
    def read(cls, value, base=None):
        return cls(value["document_epoch"], value["generation"], value["revision"],
                   value["base_revision"] if base is None else base, value["sha256"])


@dataclass(frozen=True)
class Curve:
    knots: tuple[tuple[int, float], ...]
    signed: bool = False

    def __post_init__(self):
        if (not self.knots or any(type(i) is not int or i < 0 for i, _ in self.knots)
                or any(a[0] >= b[0] for a, b in zip(self.knots, self.knots[1:]))):
            raise ValueError("invalid age knots")
        for _, value in self.knots:
            _number(value, signed=self.signed)

    def at(self, age):
        if not self.knots[0][0] <= age <= self.knots[-1][0]:
            raise ValueError("age outside observed support")
        for (a, x), (b, y) in zip(self.knots, self.knots[1:]):
            if age <= b:
                return x + (y - x) * (age - a) / (b - a)
        return self.knots[-1][1]


@dataclass(frozen=True)
class Prices:
    edit: Curve
    first: Curve
    warm: Curve
    boundary: Curve
    premium: Curve

    def rate(self, k, *, q, p, motif=()):
        """Cold is a single boundary premium, never a spline through age zero.

        E(i) is the update advancing i→i+1. For a completed periodic motif,
        evaluate all starting phases and only charge first/warm when a query
        actually occurs. D is charged only for a cycle with a first use.
        """
        if type(k) is not int or not 1 <= k <= 128 or not 0 <= p <= min(1, q):
            raise ValueError("unsupported period or access intensity")
        if motif and (len(motif) > 32 or any(type(v) is not int or v < 0 for v in motif)):
            raise ValueError("invalid completed count motif")
        total = sum(self.edit.at(i) for i in range(k)) + self.boundary.at(k)
        if not q and not any(motif):
            return total / k
        if motif:
            weighted = 0.
            for phase in range(len(motif)):
                counts = [motif[(phase + i) % len(motif)] for i in range(k)]
                weighted += sum(
                    self.first.at(i) + (count - 1) * self.warm.at(i)
                    for i, count in enumerate(counts) if count
                )
                weighted += self.premium.at(k) if any(counts) else 0.
            total += weighted / len(motif)
        else:
            total += sum(p * self.first.at(i) + (q-p) * self.warm.at(i) for i in range(k))
            # Stable dense states have p=1. Reject the ambiguous sparse case:
            # an average rate cannot tell us which generations ever got used.
            if p != 1:
                raise ValueError("sparse pricing requires a completed count motif")
            total += self.premium.at(k)
        return total / k


@dataclass(frozen=True)
class EarlyPrices:
    rent_ms: float
    blocker_ms: float
    buy_ms: float
    min_queries: int = 4

    def __post_init__(self):
        for x in (self.rent_ms, self.blocker_ms, self.buy_ms):
            _number(x)
        if self.buy_ms <= 0 or type(self.min_queries) is not int or self.min_queries < 2:
            raise ValueError("nonpositive or unsupported buy threshold")


class AccessController:
    WINDOW = 16
    INTERVALS = 16
    H = "DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"

    def __init__(self, source, rates, *, fixed, safe, adaptive, early=None):
        if type(safe) is not int or not 1 <= safe <= 128 or (
            fixed is not None and (type(fixed) is not int or not 1 <= fixed <= safe)
        ):
            raise ValueError("invalid common safe period")
        self.source = source
        self._prices = dict(rates)
        self.fixed, self.safe, self.adaptive, self.early = fixed, safe, adaptive, early
        self.period = fixed
        self.profile = None
        self._pending_label = None
        self._events = self._queries = self._stage_queries = self._reads = 0
        self._has_edit = False
        self._intervals = deque()
        self._sum_q = self._sum_p = 0
        self._hunks = deque(maxlen=4)
        self._geometry = deque(maxlen=4)
        self._rent = self._blocker = 0.
        self._h_current = False
        self._rent_current = False
        self._h_evidence = deque(maxlen=4)
        self._view = self._prompt = self._coverage = self._pressure = None
        self._last_query_id = -1
        self._active = False
        self._decision_seq = 0
        for label, record in self._prices.items():
            if type(record["k"]) is not int or not 1 <= record["k"] <= safe:
                raise ValueError(f"invalid calibrated period: {label}")

    def _label(self):
        if not self._hunks or len(self._intervals) < 4:
            return None
        q = self._sum_q / len(self._intervals)
        h = sum(self._hunks) / len(self._hunks)
        patch_bytes = (sum(self._geometry) / len(self._geometry)) if self._geometry else None
        if q <= .125 and len(self._intervals) == self.INTERVALS:
            return "sparse" if self._sum_p else "write_only"
        if 2.5 <= q <= 5.5 and h >= 2 and (patch_bytes is None or patch_bytes >= 128):
            return "growing"
        if 6 <= q <= 10 and (h <= 2 if patch_bytes is None else patch_bytes <= 32):
            return "plateau"
        return None

    def _advance(self):
        self._events += 1
        if self._events % self.WINDOW:
            return
        label = self._label()
        if label == self._pending_label:
            self.profile = label
            if self.adaptive:
                self.period = self._prices.get(label, {}).get("k", self.fixed)
        self._pending_label = label

    def patched(self, nxt, *, hunks, equal_length, effective_bytes=None, changed_bytes=None):
        old = self.source
        if (nxt.epoch, nxt.generation, nxt.revision, nxt.base) != (
            old.epoch, old.generation, old.revision + 1, old.base
        ):
            raise ValueError("Patch must be a single newly committed business revision")
        if type(hunks) is not int or hunks <= 0 or type(equal_length) is not bool:
            raise ValueError("invalid committed hunk geometry")
        if changed_bytes is not None and (type(changed_bytes) is not int or changed_bytes <= 0):
            raise ValueError("invalid committed changed-byte proxy")
        if self._has_edit:
            if len(self._intervals) == self.INTERVALS:
                first = self._intervals.popleft()
                self._sum_q -= first
                self._sum_p -= bool(first)
            self._intervals.append(self._stage_queries)
            self._sum_q += self._stage_queries
            self._sum_p += bool(self._stage_queries)
        self._has_edit = True
        self._stage_queries = self._reads = 0
        self._rent = 0.
        self._h_current = False
        self._rent_current = False
        self._coverage = effective_bytes if equal_length else None
        self._hunks.append(hunks)
        if changed_bytes is None:
            self._geometry.clear()
        else:
            self._geometry.append(changed_bytes)
        self.source = nxt
        self._advance()

    def before(self, source, *, arrived_query, publication_allowed):
        if source != self.source or self._active:
            raise ValueError("decision does not bind the current settled source")
        if type(publication_allowed) is not bool or type(arrived_query) is not bool:
            raise ValueError("actual admission and arrival required")
        self._decision_seq += 1
        why = "KEEP"
        price = self.early.get(self.profile) if self.early else None
        if source.age:
            if source.age >= self.safe:
                why = "COMMON_SAFE_CAP"
            elif self.period is not None and source.age >= self.period:
                why = "NORMAL_PERIOD"
            elif (price and self._h_current and self._blocker >= price.buy_ms):
                why = "H_OBSERVED_DEBT"
            elif (price and arrived_query and self._rent_current and self._reads >= price.min_queries
                  and self._rent >= price.buy_ms):
                why = "READ_RENT"
        if why != "KEEP" and not publication_allowed:
            why = f"DEFERRED_{why}"
        action = why not in {"KEEP", "DEFERRED_COMMON_SAFE_CAP", "DEFERRED_NORMAL_PERIOD",
                             "DEFERRED_H_OBSERVED_DEBT", "DEFERRED_READ_RENT"}
        self._active = action
        return dict(
            id=self._decision_seq, action=action, reason=why, age=source.age, k=self.period,
            profile=self.profile, q=self._sum_q / len(self._intervals) if self._intervals else None,
            p=self._sum_p / len(self._intervals) if self._intervals else None,
            effective_bytes=self._coverage, pressure=self._pressure, last_view=self._view,
            changed_bytes_proxy=sum(self._geometry) / len(self._geometry) if self._geometry else None,
            last_prompt_tokens=self._prompt, precompiled=self._prices.get(self.profile),
            rent_ms=self._rent, blocker_ms=self._blocker, completed_same_source_reads=self._reads,
        )

    def published(self, nxt=None):
        if not self._active:
            raise ValueError("no requested publication")
        self._active = False
        if nxt is None:  # CAS/installation lost: no debt/age reset
            return
        old = self.source
        if (nxt.epoch, nxt.generation, nxt.revision, nxt.base, nxt.sha256) != (
            old.epoch, old.generation + 1, old.revision, old.revision, old.sha256,
        ):
            raise ValueError("publication must preserve current bytes and increment Generation")
        self.source = nxt
        self._reads = 0
        self._rent = self._blocker = 0.
        self._h_current = self._rent_current = False
        self._h_evidence.clear()
        self._coverage = 0

    def queried(self, source, *, event_id, selected_view, prompt_tokens,
                reasons=(), patch_bound=False, pressure=None, qualified_read=False):
        if (source != self.source or self._active or type(event_id) is not int
                or event_id <= self._last_query_id):
            raise ValueError("query is not new and bound to the current source")
        self._last_query_id = event_id
        self._stage_queries += 1
        self._reads += 1
        self._view, self._prompt, self._pressure = selected_view, prompt_tokens, pressure
        price = self.early.get(self.profile) if self.early else None
        safe_h = frozenset(reasons) == {self.H} and patch_bound
        eligible_interval = self._reads == 1
        if eligible_interval:
            self._h_evidence.append(safe_h)
        # Do not stack a dense blocker's costs into a purported isolated H.
        self._h_current = bool(price and price.blocker_ms > 0 and safe_h and source.age
                               and not (len(self._h_evidence) == 4 and all(self._h_evidence)))
        self._rent_current = bool(price and qualified_read and source.age and price.rent_ms > 0)
        self._rent = self._rent + price.rent_ms if self._rent_current else 0.
        if self._h_current:
            self._blocker += price.blocker_ms
        elif reasons or eligible_interval:
            self._blocker = 0.
        self._advance()


@dataclass(frozen=True)
class ObservedRenewalProfile:
    """Frozen measured costs for one online-observable access state.

    ``selected_period=None`` is an explicit KEEP decision.  It is not encoded
    as the largest finite period because a bounded validation trace must not
    leak its endpoint into the online action.
    """

    label: str
    selected_period: int | None
    costs_ms_per_revision: Mapping[str, float]
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.label or not self.evidence:
            raise ValueError("observed renewal profile requires identity and evidence")
        if self.selected_period is not None and (
            type(self.selected_period) is not int or not 1 <= self.selected_period <= 128
        ):
            raise ValueError("invalid selected renewal period")
        if not self.costs_ms_per_revision:
            raise ValueError("observed renewal profile requires measured candidates")
        for candidate, value in self.costs_ms_per_revision.items():
            if candidate != "NEVER":
                try:
                    period = int(candidate)
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid measured period identity") from exc
                if str(period) != str(candidate) or not 1 <= period <= 128:
                    raise ValueError("invalid measured period identity")
            _number(value)


@dataclass(frozen=True)
class CompletedAccessStage:
    """Past-only request evidence recorded after one business Revision.

    The state contains no question text, Gold, family/scenario label, future
    event, or endpoint.  ``other_documents_between`` is derived from requests
    which have already completed in the shared service.
    """

    revision: int
    selected_views: tuple[str, ...]
    prompt_tokens: tuple[int, ...]
    other_documents_between: tuple[int, ...]
    pair_footprint_tokens: tuple[int, ...]

    def __post_init__(self) -> None:
        count = len(self.selected_views)
        if (
            type(self.revision) is not int
            or self.revision < 1
            or count < 1
            or len(self.prompt_tokens) != count
            or len(self.other_documents_between) != count
            or len(self.pair_footprint_tokens) != count
        ):
            raise ValueError("invalid completed access stage")
        if any(not isinstance(value, str) or not value for value in self.selected_views):
            raise ValueError("selected view identity is required")
        if any(type(value) is not int or value <= 0 for value in self.prompt_tokens):
            raise ValueError("positive observed prompt sizes are required")
        if any(type(value) is not int or value < 0 for value in self.other_documents_between):
            raise ValueError("invalid observed revisit distance")
        if any(type(value) is not int or value <= 0 for value in self.pair_footprint_tokens):
            raise ValueError("positive observed pair footprint is required")


class StateAwareRenewalController:
    """Low-overhead V30 controller over completed access/cache evidence.

    The controller deliberately keeps representation selection separate from
    Base maintenance.  It observes the representation that actually served
    completed requests, their prompt footprint, and the number of distinct
    documents served between revisits.  A frozen measured profile then chooses
    a period or KEEP.  It never receives the runner's document/scenario name,
    question, Gold, remaining trace, or next event.
    """

    _ORDERED = frozenset({"ORDERED", "ORDERED_AFTER_ONLY", "DELTA"})
    _FOLDED = frozenset({"FOLDED", "FOLDED_UPDATES_V2"})

    def __init__(
        self,
        source: Source,
        profiles: Mapping[str, ObservedRenewalProfile],
        *,
        fallback_period: int | None,
        safe_period: int,
        apc_capacity_tokens: int,
        minimum_completed_intervals: int = 4,
        window: int = 4,
    ) -> None:
        if fallback_period is not None and (
            type(fallback_period) is not int or not 1 <= fallback_period <= safe_period
        ):
            raise ValueError("invalid fallback period")
        if (
            type(safe_period) is not int
            or not 1 <= safe_period <= 128
            or type(apc_capacity_tokens) is not int
            or apc_capacity_tokens <= 0
            or type(minimum_completed_intervals) is not int
            or minimum_completed_intervals < 1
            or type(window) is not int
            or not minimum_completed_intervals <= window <= 32
        ):
            raise ValueError("invalid state-aware controller limits")
        self.source = source
        self.profiles = dict(profiles)
        self.fallback_period = fallback_period
        self.safe_period = safe_period
        self.apc_capacity_tokens = apc_capacity_tokens
        self.minimum_completed_intervals = minimum_completed_intervals
        self._stages: deque[CompletedAccessStage] = deque(maxlen=window)
        self._active = False
        self._decision_seq = 0
        self._pressure_observed = False

    @staticmethod
    def parse_profiles(value: Mapping[str, Any]) -> dict[str, ObservedRenewalProfile]:
        if not isinstance(value, Mapping):
            raise ValueError("measured state profiles must be a mapping")
        profiles: dict[str, ObservedRenewalProfile] = {}
        for label, row in value.items():
            if not isinstance(row, Mapping):
                raise ValueError("measured state profile must be a mapping")
            selected = row.get("selected_period")
            if selected == "NEVER":
                selected = None
            evidence = row.get("evidence")
            profiles[str(label)] = ObservedRenewalProfile(
                label=str(label),
                selected_period=selected,
                costs_ms_per_revision=dict(row.get("costs_ms_per_revision") or {}),
                evidence=tuple(evidence or ()),
            )
        return profiles

    def patched(self, nxt: Source) -> None:
        old = self.source
        if (nxt.epoch, nxt.generation, nxt.revision, nxt.base) != (
            old.epoch,
            old.generation,
            old.revision + 1,
            old.base,
        ):
            raise ValueError("Patch must advance exactly one committed Revision")
        self.source = nxt

    def observe_stage(self, source: Source, stage: CompletedAccessStage) -> None:
        if source != self.source or stage.revision != source.revision or self._active:
            raise ValueError("completed access stage is not bound to settled source")
        self._stages.append(stage)
        if any(
            distance > 0 and footprint > self.apc_capacity_tokens
            for distance, footprint in zip(
                stage.other_documents_between,
                stage.pair_footprint_tokens,
                strict=True,
            )
        ):
            self._pressure_observed = True

    def observed_state(self) -> dict[str, Any]:
        if len(self._stages) < self.minimum_completed_intervals:
            return {
                "label": None,
                "reason": "INSUFFICIENT_COMPLETED_INTERVALS",
                "completed_intervals": len(self._stages),
                "minimum_completed_intervals": self.minimum_completed_intervals,
            }
        recent: Sequence[CompletedAccessStage] = tuple(self._stages)
        views = [view for stage in recent for view in stage.selected_views]
        prompts = [value for stage in recent for value in stage.prompt_tokens]
        distances = [value for stage in recent for value in stage.other_documents_between]
        footprints = [value for stage in recent for value in stage.pair_footprint_tokens]
        ordered_fraction = sum(view in self._ORDERED for view in views) / len(views)
        folded_fraction = sum(view in self._FOLDED for view in views) / len(views)
        revisit_median = float(median(distances))
        footprint_max = max(footprints)
        if folded_fraction >= 0.5:
            label = "FOLDED_CURRENT_EFFECTIVE"
            reason = "CURRENT_EFFECTIVE_VIEW_ALREADY_REMOVES_HISTORY"
        elif ordered_fraction >= 0.5 and revisit_median >= 1 and self._pressure_observed:
            label = "INTERLEAVED_PRESSURE"
            reason = "ORDERED_REVISITS_CROSS_OBSERVED_APC_CAPACITY"
        elif ordered_fraction >= 0.5:
            label = "BATCHED_PREFIX"
            reason = "ORDERED_REVISITS_ARE_BATCHED_OR_WITHIN_CAPACITY"
        else:
            label = "FULL_OR_UNKNOWN"
            reason = "NO_QUALIFIED_STABLE_BASE_STATE"
        return {
            "label": label,
            "reason": reason,
            "completed_intervals": len(recent),
            "ordered_fraction": ordered_fraction,
            "folded_fraction": folded_fraction,
            "revisit_other_documents_median": revisit_median,
            "prompt_tokens_median": float(median(prompts)),
            "pair_footprint_tokens_max": footprint_max,
            "apc_capacity_tokens": self.apc_capacity_tokens,
            "pressure_observed": self._pressure_observed,
        }

    def before(self, source: Source, *, publication_allowed: bool) -> dict[str, Any]:
        if source != self.source or self._active or type(publication_allowed) is not bool:
            raise ValueError("decision does not bind the current settled source")
        self._decision_seq += 1
        state = self.observed_state()
        profile = self.profiles.get(state.get("label"))
        period = profile.selected_period if profile is not None else self.fallback_period
        reason = "KEEP"
        if source.age >= self.safe_period:
            reason = "COMMON_SAFE_CAP"
        elif period is not None and source.age >= period:
            reason = "STATE_PERIOD" if profile is not None else "FALLBACK_PERIOD"
        if reason != "KEEP" and not publication_allowed:
            reason = "DEFERRED_" + reason
        action = reason in {"COMMON_SAFE_CAP", "STATE_PERIOD", "FALLBACK_PERIOD"}
        self._active = action
        return {
            "id": self._decision_seq,
            "action": action,
            "reason": reason,
            "age": source.age,
            "selected_period": period,
            "observed_state": state,
            "profile": None
            if profile is None
            else {
                "label": profile.label,
                "selected_period": profile.selected_period,
                "costs_ms_per_revision": dict(profile.costs_ms_per_revision),
                "evidence": list(profile.evidence),
            },
            "uses_future_events": False,
            "uses_gold": False,
            "uses_document_or_scenario_name": False,
            "uses_model_output": False,
        }

    def published(self, nxt: Source | None = None) -> None:
        if not self._active:
            raise ValueError("no requested publication")
        if nxt is None:
            self._active = False
            return
        old = self.source
        if (nxt.epoch, nxt.generation, nxt.revision, nxt.base, nxt.sha256) != (
            old.epoch,
            old.generation + 1,
            old.revision,
            old.revision,
            old.sha256,
        ):
            raise ValueError("publication must preserve latest bytes and advance Generation")
        self._active = False
        self.source = nxt


@dataclass(frozen=True)
class CompletedCostStage:
    """One completed request stage used by V31's past-only cost controller.

    All fields are produced after requests finish.  The object deliberately
    excludes document/family labels, question text, Gold and future arrivals.
    Client wall is an observed envelope; it is never added to Engine time.
    """

    revision: int
    selected_views: tuple[str, ...]
    prompt_tokens: tuple[int, ...]
    query_wall_ms: tuple[float, ...]
    other_documents_between: tuple[int, ...]
    pair_footprint_tokens: tuple[int, ...]

    def __post_init__(self) -> None:
        count = len(self.selected_views)
        if (
            type(self.revision) is not int
            or self.revision < 1
            or count < 1
            or any(
                len(values) != count
                for values in (
                    self.prompt_tokens,
                    self.query_wall_ms,
                    self.other_documents_between,
                    self.pair_footprint_tokens,
                )
            )
        ):
            raise ValueError("invalid completed cost stage")
        if any(not isinstance(value, str) or not value for value in self.selected_views):
            raise ValueError("selected view identity is required")
        if any(type(value) is not int or value <= 0 for value in self.prompt_tokens):
            raise ValueError("positive observed prompt sizes are required")
        if any(
            type(value) not in (float, int) or not math.isfinite(value) or value < 0
            for value in self.query_wall_ms
        ):
            raise ValueError("finite observed query envelopes are required")
        if any(type(value) is not int or value < 0 for value in self.other_documents_between):
            raise ValueError("invalid observed revisit distance")
        if any(type(value) is not int or value <= 0 for value in self.pair_footprint_tokens):
            raise ValueError("positive observed pair footprint is required")


@dataclass(frozen=True)
class AdvantageRenewalProfile:
    """Frozen measured V31 profile with an explicit noise guard."""

    label: str
    selected_period: int | None
    costs_ms_per_revision: Mapping[str, float]
    noise_guard_ms_per_revision: float
    conditions: Mapping[str, float | bool]
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.label or not self.evidence:
            raise ValueError("advantage profile requires identity and evidence")
        if self.selected_period is not None and (
            type(self.selected_period) is not int or not 1 <= self.selected_period <= 128
        ):
            raise ValueError("invalid selected period")
        _number(self.noise_guard_ms_per_revision)
        if not self.costs_ms_per_revision:
            raise ValueError("advantage profile requires measured costs")
        for candidate, value in self.costs_ms_per_revision.items():
            if candidate != "NEVER":
                try:
                    period = int(candidate)
                except (TypeError, ValueError) as exc:
                    raise ValueError("invalid measured period") from exc
                if str(period) != str(candidate) or not 1 <= period <= 128:
                    raise ValueError("invalid measured period")
            _number(value)
        allowed = {
            "min_prompt_growth_tokens_per_revision",
            "max_prompt_growth_tokens_per_revision",
            "min_query_wall_growth_ms_per_revision",
            "max_query_wall_growth_ms_per_revision",
            "min_ordered_fraction",
            "max_ordered_fraction",
            "min_folded_fraction",
            "max_folded_fraction",
            "min_prompt_tokens_median",
            "max_prompt_tokens_median",
            "requires_pressure",
        }
        if not self.conditions or set(self.conditions) - allowed:
            raise ValueError("unsupported or empty advantage profile conditions")
        for key, value in self.conditions.items():
            if key == "requires_pressure":
                if type(value) is not bool:
                    raise ValueError("requires_pressure must be boolean")
            else:
                _number(value, signed="growth" in key)


class AdvantageFirstRenewalController:
    """V31 measured-cost controller over completed request observations.

    A profile may change the global period only when its measured improvement
    exceeds a pre-frozen noise guard.  Unknown/unsupported observations fall
    back to the same global period used by the fixed baseline.  Publication
    still happens through the caller's source-bound Native CAS.
    """

    _ORDERED = StateAwareRenewalController._ORDERED
    _FOLDED = StateAwareRenewalController._FOLDED

    def __init__(
        self,
        source: Source,
        profiles: Sequence[AdvantageRenewalProfile],
        *,
        global_period: int | None,
        safe_period: int,
        apc_capacity_tokens: int,
        minimum_completed_intervals: int = 4,
        window: int = 8,
    ) -> None:
        if global_period is not None and (
            type(global_period) is not int or not 1 <= global_period <= safe_period
        ):
            raise ValueError("invalid global period")
        if (
            type(safe_period) is not int
            or not 1 <= safe_period <= 128
            or type(apc_capacity_tokens) is not int
            or apc_capacity_tokens <= 0
            or type(minimum_completed_intervals) is not int
            or minimum_completed_intervals < 2
            or type(window) is not int
            or not minimum_completed_intervals <= window <= 32
        ):
            raise ValueError("invalid advantage controller limits")
        if len({profile.label for profile in profiles}) != len(profiles):
            raise ValueError("duplicate advantage profile label")
        self.source = source
        self.profiles = tuple(profiles)
        self.global_period = global_period
        self.safe_period = safe_period
        self.apc_capacity_tokens = apc_capacity_tokens
        self.minimum_completed_intervals = minimum_completed_intervals
        self._stages: deque[CompletedCostStage] = deque(maxlen=window)
        self._active = False
        self._decision_seq = 0
        self._pressure_observed = False

    @staticmethod
    def parse_profiles(value: Sequence[Mapping[str, Any]]) -> tuple[AdvantageRenewalProfile, ...]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
            raise ValueError("advantage profiles must be a nonempty sequence")
        profiles = []
        for row in value:
            if not isinstance(row, Mapping):
                raise ValueError("advantage profile must be a mapping")
            selected = row.get("selected_period")
            if selected == "NEVER":
                selected = None
            profiles.append(AdvantageRenewalProfile(
                label=str(row.get("label") or ""),
                selected_period=selected,
                costs_ms_per_revision=dict(row.get("costs_ms_per_revision") or {}),
                noise_guard_ms_per_revision=float(row.get("noise_guard_ms_per_revision")),
                conditions=dict(row.get("conditions") or {}),
                evidence=tuple(row.get("evidence") or ()),
            ))
        return tuple(profiles)

    def patched(self, nxt: Source) -> None:
        old = self.source
        if (nxt.epoch, nxt.generation, nxt.revision, nxt.base) != (
            old.epoch, old.generation, old.revision + 1, old.base
        ):
            raise ValueError("Patch must advance exactly one committed Revision")
        self.source = nxt

    def observe_stage(self, source: Source, stage: CompletedCostStage) -> None:
        if source != self.source or stage.revision != source.revision or self._active:
            raise ValueError("completed cost stage is not bound to settled source")
        self._stages.append(stage)
        if any(
            distance > 0 and footprint > self.apc_capacity_tokens
            for distance, footprint in zip(
                stage.other_documents_between, stage.pair_footprint_tokens, strict=True
            )
        ):
            self._pressure_observed = True

    @staticmethod
    def _slope(stages: Sequence[CompletedCostStage], field: str) -> float:
        points = []
        for stage in stages:
            values = getattr(stage, field)
            points.append((stage.revision, float(median(values))))
        x_mean = sum(point[0] for point in points) / len(points)
        y_mean = sum(point[1] for point in points) / len(points)
        denominator = sum((point[0] - x_mean) ** 2 for point in points)
        if denominator == 0:
            raise ValueError("completed stages require distinct Revisions")
        return sum(
            (x - x_mean) * (y - y_mean) for x, y in points
        ) / denominator

    def observed_state(self) -> dict[str, Any]:
        if len(self._stages) < self.minimum_completed_intervals:
            return {
                "label": None,
                "reason": "INSUFFICIENT_COMPLETED_INTERVALS",
                "completed_intervals": len(self._stages),
                "minimum_completed_intervals": self.minimum_completed_intervals,
            }
        stages = tuple(self._stages)
        views = [view for stage in stages for view in stage.selected_views]
        prompts = [value for stage in stages for value in stage.prompt_tokens]
        features = {
            "prompt_growth_tokens_per_revision": self._slope(stages, "prompt_tokens"),
            "query_wall_growth_ms_per_revision": self._slope(stages, "query_wall_ms"),
            "ordered_fraction": sum(view in self._ORDERED for view in views) / len(views),
            "folded_fraction": sum(view in self._FOLDED for view in views) / len(views),
            "prompt_tokens_median": float(median(prompts)),
            "pressure": self._pressure_observed,
        }
        matched = [profile for profile in self.profiles if self._matches(profile, features)]
        if len(matched) > 1:
            raise ValueError("ambiguous measured advantage profiles")
        return {
            "label": matched[0].label if matched else None,
            "reason": "MEASURED_PROFILE_MATCH" if matched else "NO_SUPPORTED_PROFILE",
            "completed_intervals": len(stages),
            **features,
        }

    @staticmethod
    def _matches(profile: AdvantageRenewalProfile, features: Mapping[str, Any]) -> bool:
        names = {
            "prompt_growth_tokens_per_revision": "prompt_growth_tokens_per_revision",
            "query_wall_growth_ms_per_revision": "query_wall_growth_ms_per_revision",
            "ordered_fraction": "ordered_fraction",
            "folded_fraction": "folded_fraction",
            "prompt_tokens_median": "prompt_tokens_median",
        }
        for condition, boundary in profile.conditions.items():
            if condition == "requires_pressure":
                if features["pressure"] is not boundary:
                    return False
                continue
            direction, name = condition.split("_", 1)
            feature = features[names[name]]
            if direction == "min" and feature < boundary:
                return False
            if direction == "max" and feature > boundary:
                return False
        return True

    @staticmethod
    def _candidate(period: int | None) -> str:
        return "NEVER" if period is None else str(period)

    def before(self, source: Source, *, publication_allowed: bool) -> dict[str, Any]:
        if source != self.source or self._active or type(publication_allowed) is not bool:
            raise ValueError("decision does not bind the current settled source")
        self._decision_seq += 1
        state = self.observed_state()
        profile = next(
            (item for item in self.profiles if item.label == state.get("label")), None
        )
        selected = self.global_period
        guard = {
            "status": "NO_SUPPORTED_PROFILE",
            "global_period": self.global_period,
            "profile_period": None,
            "predicted_improvement_ms_per_revision": None,
            "noise_guard_ms_per_revision": None,
        }
        if profile is not None:
            global_key = self._candidate(self.global_period)
            selected_key = self._candidate(profile.selected_period)
            global_cost = profile.costs_ms_per_revision.get(global_key)
            selected_cost = profile.costs_ms_per_revision.get(selected_key)
            if global_cost is None or selected_cost is None:
                guard["status"] = "UNKNOWN_COST_FALLBACK_GLOBAL"
            else:
                improvement = float(global_cost) - float(selected_cost)
                guard.update(
                    profile_period=profile.selected_period,
                    predicted_improvement_ms_per_revision=improvement,
                    noise_guard_ms_per_revision=profile.noise_guard_ms_per_revision,
                )
                if profile.selected_period == self.global_period:
                    guard["status"] = "PROFILE_EQUALS_GLOBAL"
                elif improvement > profile.noise_guard_ms_per_revision:
                    selected = profile.selected_period
                    guard["status"] = "SWITCH_ABOVE_NOISE_GUARD"
                else:
                    guard["status"] = "KEEP_GLOBAL_WITHIN_NOISE_GUARD"
        reason = "KEEP"
        if source.age >= self.safe_period:
            reason = "COMMON_SAFE_CAP"
        elif selected is not None and source.age >= selected:
            reason = "PROFILE_PERIOD" if profile is not None else "GLOBAL_PERIOD"
        if reason != "KEEP" and not publication_allowed:
            reason = "DEFERRED_" + reason
        action = reason in {"COMMON_SAFE_CAP", "PROFILE_PERIOD", "GLOBAL_PERIOD"}
        self._active = action
        return {
            "id": self._decision_seq,
            "action": action,
            "reason": reason,
            "age": source.age,
            "selected_period": selected,
            "observed_state": state,
            "noise_guard": guard,
            "profile": None if profile is None else profile.label,
            "uses_future_events": False,
            "uses_gold": False,
            "uses_document_or_scenario_name": False,
            "uses_model_output": False,
        }

    def published(self, nxt: Source | None = None) -> None:
        if not self._active:
            raise ValueError("no requested publication")
        self._active = False
        if nxt is None:
            return
        old = self.source
        if (nxt.epoch, nxt.generation, nxt.revision, nxt.base, nxt.sha256) != (
            old.epoch, old.generation + 1, old.revision, old.revision, old.sha256
        ):
            raise ValueError("publication must preserve current bytes and advance Generation")
        self.source = nxt
