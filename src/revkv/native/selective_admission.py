"""Past-only selective external-cache admission extracted from the V46.5 path.

The policies deliberately separate external Load from Store.  A document's
first request remains APC-only.  V1 installs one document seed; V2 installs a
source seed only on an interdocument return after a material APC deficit, and
loads that source only after another interdocument gap.  Both use completed
request evidence only.  No document name, answer, Gold value or future event
is visible to this controller.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

POLICY_UNCONDITIONAL = "unconditional"
POLICY_SELECTIVE_STABLE_V1 = "selective-stable-v1"
POLICY_SELECTIVE_REUSE_V2 = "selective-reuse-v2"
POLICY_SELECTIVE_PREFIX_V3 = "selective-prefix-v3"
POLICY_SELECTIVE_PREFIX_GATED_V4 = "selective-prefix-gated-v4"
POLICY_REUSE_QUALIFIED_V5 = "reuse-qualified-v5"
POLICIES = (
    POLICY_UNCONDITIONAL,
    POLICY_SELECTIVE_STABLE_V1,
    POLICY_SELECTIVE_REUSE_V2,
    POLICY_SELECTIVE_PREFIX_V3,
    POLICY_SELECTIVE_PREFIX_GATED_V4,
    POLICY_REUSE_QUALIFIED_V5,
)


@dataclass(frozen=True)
class AdmissionDecision:
    """One request's frozen external-cache controls and public rationale."""

    use_kv_cache: bool
    external_load: bool
    external_store: bool
    reason: str
    document_requests_completed: int
    document_seeded: bool
    source_seeded: bool
    prior_source_apc_deficit_tokens: int | None
    prior_document_apc_deficit_tokens: int | None
    min_load_candidate_tokens: int | None
    generation_prefix_seeded: bool = False
    prior_selected_view: str | None = None
    exact_source_observations: int = 0
    stable_prefix_observations: int = 0
    stable_prefix_candidate_tokens: int | None = None
    store_view_guard: str | None = None

    def service_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "use_kv_cache": self.use_kv_cache,
            "external_load": self.external_load,
            "external_store": self.external_store,
            "external_wait_for_store": self.external_store,
        }
        if self.store_view_guard is not None:
            options["external_store_view_guard"] = self.store_view_guard
        return options

    def ordinary_options(self) -> dict[str, bool]:
        return {
            "use_kv_cache": self.external_load,
            "store_prefix": self.external_store,
            "wait_for_store": self.external_store,
        }

    def evidence(self) -> dict[str, Any]:
        return {
            "schema": "rockskv.v42_2.external-admission-decision.v1",
            **asdict(self),
            "uses_future_events": False,
            "uses_gold": False,
            "uses_document_or_scenario_name": False,
            "uses_model_output": False,
        }


@dataclass
class _CompletedSourceObservation:
    prompt_tokens: int
    apc_accepted_tokens: int
    external_accepted_tokens: int

    @property
    def apc_deficit_tokens(self) -> int:
        # External acceptance is intentionally not subtracted.  The decision
        # asks whether APC alone failed to cover a material prefix on the last
        # completed request for this exact source.
        return max(0, self.prompt_tokens - self.apc_accepted_tokens)


@dataclass
class _DocumentState:
    requests_completed: int = 0
    seeded: bool = False
    last_observation: _CompletedSourceObservation | None = None


@dataclass
class _GenerationEvidence:
    stable_prefix_observations: int = 0
    stable_prefix_candidate_tokens: int | None = None
    prior_selected_view: str | None = None


class SelectiveExternalAdmission:
    """Stateful, online-only V42.1 Load/Store admission controller."""

    def __init__(self, policy: str, *, min_load_candidate_tokens: int | None):
        if policy not in POLICIES:
            raise ValueError(f"unsupported V42.1 admission policy: {policy!r}")
        if policy in {
            POLICY_SELECTIVE_STABLE_V1,
            POLICY_SELECTIVE_REUSE_V2,
            POLICY_SELECTIVE_PREFIX_V3,
            POLICY_SELECTIVE_PREFIX_GATED_V4,
            POLICY_REUSE_QUALIFIED_V5,
        }:
            if (
                isinstance(min_load_candidate_tokens, bool)
                or not isinstance(min_load_candidate_tokens, int)
                or min_load_candidate_tokens <= 0
            ):
                raise ValueError(
                    "selective admission requires a positive frozen Load threshold"
                )
        elif min_load_candidate_tokens is not None:
            raise ValueError("unconditional admission must not declare a Load threshold")
        self.policy = policy
        self.min_load_candidate_tokens = min_load_candidate_tokens
        self._documents: dict[str, _DocumentState] = {}
        self._sources: dict[str, _CompletedSourceObservation] = {}
        self._source_observation_counts: dict[str, int] = {}
        self._seeded_sources: set[str] = set()
        self._seeded_generation_prefixes: set[tuple[str, str]] = set()
        self._last_selected_views: dict[tuple[str, str], str] = {}
        self._generation_evidence: dict[
            tuple[str, str], _GenerationEvidence
        ] = {}

    def decide(
        self,
        *,
        document_identity: str,
        source_identity: str,
        other_documents_between: bool,
        generation_identity: str | None = None,
    ) -> AdmissionDecision:
        if not document_identity or not source_identity:
            raise ValueError("admission identities must be non-empty")
        if type(other_documents_between) is not bool:
            raise TypeError("other_documents_between must be boolean")
        if self.policy in {
            POLICY_SELECTIVE_PREFIX_V3,
            POLICY_SELECTIVE_PREFIX_GATED_V4,
            POLICY_REUSE_QUALIFIED_V5,
        } and not generation_identity:
            raise ValueError("prefix-aware admission requires generation_identity")
        state = self._documents.setdefault(document_identity, _DocumentState())
        prior = self._sources.get(source_identity)
        deficit = None if prior is None else prior.apc_deficit_tokens
        document_deficit = (
            None
            if state.last_observation is None
            else state.last_observation.apc_deficit_tokens
        )
        source_seeded = source_identity in self._seeded_sources
        generation_key = (document_identity, generation_identity or "")
        generation_prefix_seeded = (
            generation_key in self._seeded_generation_prefixes
        )
        prior_selected_view = self._last_selected_views.get(generation_key)
        source_observations = self._source_observation_counts.get(
            source_identity, 0
        )
        generation_evidence = self._generation_evidence.get(
            generation_key, _GenerationEvidence()
        )
        store_view_guard = None

        if self.policy == POLICY_UNCONDITIONAL:
            controls = (True, True, True, "UNCONDITIONAL_CONTROL")
        elif state.requests_completed == 0:
            controls = (False, False, False, "FIRST_DOCUMENT_OBSERVATION")
        elif (
            self.policy == POLICY_SELECTIVE_PREFIX_GATED_V4
            and generation_prefix_seeded
            and prior_selected_view == "FOLDED_UPDATES_V2"
            and other_documents_between
        ):
            controls = (
                True,
                True,
                False,
                "VERIFIED_GENERATION_PREFIX_INTERDOCUMENT_LOAD",
            )
        elif (
            self.policy == POLICY_REUSE_QUALIFIED_V5
            and generation_prefix_seeded
            and prior_selected_view == "FOLDED_UPDATES_V2"
            and other_documents_between
        ):
            controls = (
                True,
                True,
                False,
                "REUSE_QUALIFIED_STABLE_PREFIX_LOAD",
            )
        elif (
            self.policy == POLICY_REUSE_QUALIFIED_V5
            and not generation_prefix_seeded
            and prior_selected_view == "FOLDED_UPDATES_V2"
            and generation_evidence.stable_prefix_observations > 0
            and isinstance(
                generation_evidence.stable_prefix_candidate_tokens, int
            )
            and generation_evidence.stable_prefix_candidate_tokens
            >= int(self.min_load_candidate_tokens or 0)
        ):
            # The request still passes through the ordinary quality selector.
            # The service executes this Store only if the final representation
            # remains Folded and exposes the verified stable-Base owner.
            controls = (
                True,
                False,
                True,
                "PAST_OBSERVED_STABLE_PREFIX_SEED",
            )
            store_view_guard = "FOLDED_STABLE_PREFIX"
        elif (
            self.policy == POLICY_REUSE_QUALIFIED_V5
            and source_seeded
            and other_documents_between
        ):
            controls = (
                True,
                True,
                False,
                "REUSE_QUALIFIED_EXACT_SOURCE_LOAD",
            )
        elif (
            self.policy == POLICY_REUSE_QUALIFIED_V5
            and not source_seeded
            and source_observations > 0
            and other_documents_between
            and deficit is not None
            and deficit >= int(self.min_load_candidate_tokens or 0)
        ):
            controls = (
                True,
                False,
                True,
                "PAST_EXACT_SOURCE_REVISIT_SEED",
            )
        elif (
            self.policy == POLICY_SELECTIVE_PREFIX_V3
            and generation_prefix_seeded
            and prior_selected_view == "FOLDED_UPDATES_V2"
            and not source_seeded
            and other_documents_between
            and deficit is not None
            and deficit >= int(self.min_load_candidate_tokens or 0)
        ):
            controls = (
                True,
                True,
                True,
                "VERIFIED_PREFIX_LOAD_AND_SOURCE_TAIL_SEED",
            )
        elif (
            self.policy == POLICY_SELECTIVE_PREFIX_V3
            and generation_prefix_seeded
            and prior_selected_view == "FOLDED_UPDATES_V2"
        ):
            controls = (True, True, False, "VERIFIED_GENERATION_PREFIX_LOAD")
        elif self.policy == POLICY_SELECTIVE_STABLE_V1 and not state.seeded:
            controls = (True, False, True, "DOCUMENT_REVISIT_SEED")
        elif (
            self.policy == POLICY_SELECTIVE_STABLE_V1
            and other_documents_between
        ):
            controls = (True, True, False, "SEEDED_INTERDOCUMENT_RETURN")
        elif (
            self.policy == POLICY_SELECTIVE_STABLE_V1
            and deficit is not None
            and deficit >= int(self.min_load_candidate_tokens or 0)
        ):
            controls = (True, True, False, "PRIOR_SOURCE_APC_DEFICIT")
        elif (
            self.policy == POLICY_SELECTIVE_REUSE_V2
            or self.policy
            in {POLICY_SELECTIVE_PREFIX_V3, POLICY_SELECTIVE_PREFIX_GATED_V4}
        ) and (
            source_seeded
            and other_documents_between
        ):
            controls = (True, True, False, "SEEDED_SOURCE_INTERDOCUMENT_RETURN")
        elif (
            self.policy
            in {
                POLICY_SELECTIVE_REUSE_V2,
                POLICY_SELECTIVE_PREFIX_V3,
                POLICY_SELECTIVE_PREFIX_GATED_V4,
            }
            and not source_seeded
            and other_documents_between
            and document_deficit is not None
            and document_deficit >= int(self.min_load_candidate_tokens or 0)
        ):
            controls = (
                True,
                False,
                True,
                "INTERDOCUMENT_SOURCE_SEED_FROM_PRIOR_DOCUMENT_DEFICIT",
            )
        else:
            reason = (
                "NO_PAST_STORE_OR_LOAD_EVIDENCE"
                if self.policy
                in {
                    POLICY_SELECTIVE_REUSE_V2,
                    POLICY_SELECTIVE_PREFIX_V3,
                    POLICY_SELECTIVE_PREFIX_GATED_V4,
                    POLICY_REUSE_QUALIFIED_V5,
                }
                else "NO_PAST_LOAD_EVIDENCE"
            )
            controls = (False, False, False, reason)
        return AdmissionDecision(
            use_kv_cache=controls[0],
            external_load=controls[1],
            external_store=controls[2],
            reason=controls[3],
            document_requests_completed=state.requests_completed,
            document_seeded=state.seeded,
            source_seeded=source_seeded,
            prior_source_apc_deficit_tokens=deficit,
            prior_document_apc_deficit_tokens=document_deficit,
            min_load_candidate_tokens=self.min_load_candidate_tokens,
            generation_prefix_seeded=generation_prefix_seeded,
            prior_selected_view=prior_selected_view,
            exact_source_observations=source_observations,
            stable_prefix_observations=(
                generation_evidence.stable_prefix_observations
            ),
            stable_prefix_candidate_tokens=(
                generation_evidence.stable_prefix_candidate_tokens
            ),
            store_view_guard=store_view_guard,
        )

    def observe(
        self,
        *,
        document_identity: str,
        source_identity: str,
        decision: AdmissionDecision,
        prompt_tokens: int,
        apc_accepted_tokens: int,
        external_accepted_tokens: int,
        direct_settled_window: bool,
        store_offered_chunks: int | None,
        store_transfer_bytes: int | None,
        generation_identity: str | None = None,
        selected_view: str | None = None,
        shared_base_aligned_tokens: int | None = None,
        shared_prefix_covered_tokens: int | None = None,
        shared_prefix_missing_chunks: int | None = None,
        store_executed: bool | None = None,
    ) -> dict[str, Any]:
        for name, value in (
            ("prompt_tokens", prompt_tokens),
            ("apc_accepted_tokens", apc_accepted_tokens),
            ("external_accepted_tokens", external_accepted_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise TypeError(f"{name} must be a non-negative integer")
        if apc_accepted_tokens + external_accepted_tokens > prompt_tokens:
            raise ValueError("accepted cache tokens exceed prompt tokens")
        if type(direct_settled_window) is not bool:
            raise TypeError("direct_settled_window must be boolean")
        for name, value in (
            ("store_offered_chunks", store_offered_chunks),
            ("store_transfer_bytes", store_transfer_bytes),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise TypeError(f"{name} must be a non-negative integer or None")
        if self.policy in {
            POLICY_SELECTIVE_PREFIX_V3,
            POLICY_SELECTIVE_PREFIX_GATED_V4,
            POLICY_REUSE_QUALIFIED_V5,
        } and not generation_identity:
            raise ValueError("prefix-aware observation requires generation_identity")
        for name, value in (
            ("shared_base_aligned_tokens", shared_base_aligned_tokens),
            ("shared_prefix_covered_tokens", shared_prefix_covered_tokens),
            ("shared_prefix_missing_chunks", shared_prefix_missing_chunks),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise TypeError(f"{name} must be a non-negative integer or None")

        state = self._documents.setdefault(document_identity, _DocumentState())
        if store_executed is None:
            store_executed = decision.external_store
        if type(store_executed) is not bool:
            raise TypeError("store_executed must be boolean or None")
        seeded_before = state.seeded
        source_seeded_before = source_identity in self._seeded_sources
        seed_qualified = (
            store_executed
            and direct_settled_window
            and (
                (store_offered_chunks is not None and store_offered_chunks > 0)
                or (store_transfer_bytes is not None and store_transfer_bytes > 0)
            )
        )
        if seed_qualified:
            state.seeded = True
            self._seeded_sources.add(source_identity)
        generation_key = (document_identity, generation_identity or "")
        generation_evidence = self._generation_evidence.setdefault(
            generation_key, _GenerationEvidence()
        )
        prefix_seeded_before = generation_key in self._seeded_generation_prefixes
        shared_prefix_complete = bool(
            decision.use_kv_cache
            and selected_view == "FOLDED_UPDATES_V2"
            and isinstance(shared_base_aligned_tokens, int)
            and shared_base_aligned_tokens > 0
            and isinstance(shared_prefix_covered_tokens, int)
            and shared_prefix_covered_tokens >= shared_base_aligned_tokens
            and shared_prefix_missing_chunks == 0
        )
        if direct_settled_window and shared_prefix_complete:
            self._seeded_generation_prefixes.add(generation_key)
        elif (
            direct_settled_window
            and decision.external_load
            and selected_view == "FOLDED_UPDATES_V2"
            and shared_prefix_missing_chunks is not None
            and shared_prefix_missing_chunks > 0
        ):
            self._seeded_generation_prefixes.discard(generation_key)
        if direct_settled_window and selected_view is not None:
            self._last_selected_views[generation_key] = selected_view
            generation_evidence.prior_selected_view = selected_view
        if (
            direct_settled_window
            and selected_view == "FOLDED_UPDATES_V2"
            and isinstance(shared_base_aligned_tokens, int)
            and shared_base_aligned_tokens
            >= int(self.min_load_candidate_tokens or 0)
        ):
            generation_evidence.stable_prefix_observations += 1
            generation_evidence.stable_prefix_candidate_tokens = (
                shared_base_aligned_tokens
            )
        state.requests_completed += 1
        if direct_settled_window:
            observation = _CompletedSourceObservation(
                prompt_tokens=prompt_tokens,
                apc_accepted_tokens=apc_accepted_tokens,
                external_accepted_tokens=external_accepted_tokens,
            )
            self._sources[source_identity] = observation
            self._source_observation_counts[source_identity] = (
                self._source_observation_counts.get(source_identity, 0) + 1
            )
            state.last_observation = observation
        return {
            "schema": "rockskv.v42_2.external-admission-observation.v1",
            "document_requests_completed": state.requests_completed,
            "document_seeded_before": seeded_before,
            "document_seeded_after": state.seeded,
            "source_seeded_before": source_seeded_before,
            "source_seeded_after": source_identity in self._seeded_sources,
            "seed_qualified": seed_qualified,
            "direct_settled_window": direct_settled_window,
            "source_observation_updated": direct_settled_window,
            "store_offered_chunks": store_offered_chunks,
            "store_transfer_bytes": store_transfer_bytes,
            "prompt_tokens": prompt_tokens,
            "apc_accepted_tokens": apc_accepted_tokens,
            "external_accepted_tokens": external_accepted_tokens,
            "generation_identity": generation_identity,
            "selected_view": selected_view,
            "generation_prefix_seeded_before": prefix_seeded_before,
            "generation_prefix_seeded_after": (
                generation_key in self._seeded_generation_prefixes
            ),
            "shared_base_aligned_tokens": shared_base_aligned_tokens,
            "shared_prefix_covered_tokens": shared_prefix_covered_tokens,
            "shared_prefix_missing_chunks": shared_prefix_missing_chunks,
            "shared_prefix_complete": shared_prefix_complete,
            "store_requested": decision.external_store,
            "store_executed": store_executed,
            "source_observation_count": self._source_observation_counts.get(
                source_identity, 0
            ),
            "stable_prefix_observation_count": (
                generation_evidence.stable_prefix_observations
            ),
            "stable_prefix_candidate_tokens": (
                generation_evidence.stable_prefix_candidate_tokens
            ),
        }


__all__ = [
    "POLICIES",
    "POLICY_SELECTIVE_REUSE_V2",
    "POLICY_SELECTIVE_PREFIX_GATED_V4",
    "POLICY_REUSE_QUALIFIED_V5",
    "POLICY_SELECTIVE_PREFIX_V3",
    "POLICY_SELECTIVE_STABLE_V1",
    "POLICY_UNCONDITIONAL",
    "AdmissionDecision",
    "SelectiveExternalAdmission",
]
