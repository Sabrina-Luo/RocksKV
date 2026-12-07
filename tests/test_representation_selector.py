from __future__ import annotations

from revkv.native.representation_selector import (
    PreviewCandidate,
    RequestView,
    SelectorContractError,
    analyze_question_source_locator,
    analyze_query_binding,
    plan_preview_candidates,
    qualify_unrelated_delete_history,
    qualify_unchanged_base_binding,
    resolve_question_contract,
    select_request_view,
    select_request_view_cache_aware,
    select_request_view_cheap,
)
from revkv.native.quality_protocol import EC20_QA_PROTOCOL_V2


def candidate(
    view: RequestView,
    tokens: int,
    *,
    max_model_len: int = 32736,
    supported: bool = True,
    cache_state: str = "OBSERVED_ACTIVE_NO_PRIOR_HIT",
) -> PreviewCandidate:
    return PreviewCandidate(
        view=view,
        supported=supported,
        support_reason="unit-test" if supported else "UNSUPPORTED",
        prompt_tokens=tokens if supported else None,
        required_tokens=tokens + 32 if supported else None,
        max_model_len=max_model_len if supported else None,
        stable_prefix_tokens=tokens - 128 if supported else None,
        aligned_prefix_tokens=tokens - 144 if supported else None,
        prompt_token_ids_sha256="a" * 64 if supported else None,
        renderer_version="renderer-v1" if supported else None,
        cache_state=cache_state,
        preparation_ms=1.5 if supported else None,
    )


def candidates(
    *,
    ordered: int = 20_000,
    folded: int = 18_000,
    full: int = 19_000,
    max_model_len: int = 32736,
    ordered_cache: str = "OBSERVED_ACTIVE_NO_PRIOR_HIT",
) -> tuple[PreviewCandidate, ...]:
    return (
        candidate(
            RequestView.ORDERED_AFTER_ONLY,
            ordered,
            max_model_len=max_model_len,
            cache_state=ordered_cache,
        ),
        candidate(
            RequestView.FOLDED_UPDATES_V2,
            folded,
            max_model_len=max_model_len,
        ),
        candidate(
            RequestView.FULL_LATEST,
            full,
            max_model_len=max_model_len,
        ),
    )


def safe_binding() -> dict[str, object]:
    return {
        "risk_reasons": [],
        "repeated_field_conflict": False,
        "uses_gold": False,
    }


def test_exact_source_locator_distinguishes_patch_bound_and_base_only_fact() -> None:
    base = (
        "# Operations\n\n"
        "Controlled region 11. The inspection interval is 30 minutes.\n\n"
        "Controlled region 12. The inspection interval is 45 minutes.\n"
    )
    old = "30 minutes"
    start = len(base[: base.index(old)].encode("utf-8"))
    patches = (
        {
            "expected_revision": 1,
            "start_byte": start,
            "end_byte": start + len(old),
            "removed_utf8": old,
            "replacement_utf8": "35 minutes",
        },
    )
    bound = analyze_question_source_locator(
        question="What is the inspection interval for controlled region 11?",
        base_text=base,
        ordered_patches=patches,
    )
    assert bound["status"] == "PATCH_BOUND_VERIFIED"
    assert bound["selected"]["phrase"] == "controlled region 11"
    unmodified = analyze_question_source_locator(
        question="What is the inspection interval for controlled region 12?",
        base_text=base,
        ordered_patches=patches,
    )
    assert unmodified["status"] == "UNIQUE_BASE_ONLY_VERIFIED"
    assert unmodified["uses_tokenizer"] is False
    assert unmodified["uses_cache_rpc"] is False


def test_stable_entity_with_newer_competing_address_fails_closed_to_full() -> None:
    base = (
        "# Privacy Manager\n3150 S. Delaware St.\n"
        "# Data Protection Officer\nOld DPO address"
    )
    removed = "Old DPO address"
    start = len(base[: base.index(removed)].encode())
    binding = analyze_query_binding(
        question="What street address is listed for the Privacy Manager?",
        base_text=base,
        ordered_patches=(
            {
                "revision": 3,
                "kind": "replace",
                "start_byte": start,
                "end_byte": start + len(removed.encode()),
                "removed_utf8": removed,
                "replacement_utf8": "EU Data Protection Officer, Grüffkamp 10",
            },
        ),
    )
    assert binding["repeated_field_conflict"] is True
    decision = select_request_view(
        candidates(),
        binding=binding,
        patch_count=1,
        folded_effective_update_count=1,
    )
    assert decision["selected_view"] == "FULL_LATEST"
    assert decision["selection_reason"] == "FULL_FALLBACK_FOR_VERIFIED_AMBIGUITY"
    assert decision["uses_gold"] is False
    assert decision["mutates_generation"] is False


def test_question_contract_splits_known_protocol_and_rejects_spoof() -> None:
    business = "What is the current API version?"
    model_question = EC20_QA_PROTOCOL_V2 + business
    implicit = resolve_question_contract(model_question)
    assert implicit["business_question"] == business
    assert implicit["source"] == "KNOWN_VERSIONED_PREFIX_SPLIT"
    explicit = resolve_question_contract(
        model_question,
        business_question=business,
        answer_protocol=EC20_QA_PROTOCOL_V2,
    )
    assert explicit["model_question_verified"] is True
    legacy = resolve_question_contract(business)
    assert legacy["protocol_known"] is False
    assert legacy["source"] == "LEGACY_COMBINED_BOUNDARY_UNKNOWN"
    try:
        resolve_question_contract(
            model_question,
            business_question="What is a different field?",
            answer_protocol=EC20_QA_PROTOCOL_V2,
        )
    except SelectorContractError:
        pass
    else:
        raise AssertionError("spoofed business question must fail closed")


def test_stage_one_screening_avoids_uncompetitive_folded_preview() -> None:
    plan = plan_preview_candidates(
        binding=safe_binding(),
        patch_count=3,
        folded_supported=True,
        folded_effective_update_count=3,
    )
    assert plan["included"] == ["ORDERED_AFTER_ONLY"]
    assert plan["folded_overflow_probe_deferred"] is True
    assert plan["full_fallback_probe_deferred"] is True


def test_stage_one_keeps_full_immediate_for_risk_or_empty_history() -> None:
    risk = safe_binding()
    risk["risk_reasons"] = ["SOURCE_BOUND_PATCH_IDENTITY_UNKNOWN"]
    risky = plan_preview_candidates(
        binding=risk,
        patch_count=1,
        folded_supported=True,
        folded_effective_update_count=1,
    )
    assert risky["included"] == ["FULL_LATEST"]
    assert risky["full_fallback_probe_deferred"] is False
    empty = plan_preview_candidates(
        binding=safe_binding(),
        patch_count=0,
        folded_supported=True,
        folded_effective_update_count=0,
    )
    assert empty["included"] == ["FULL_LATEST"]
    assert empty["full_fallback_probe_deferred"] is False


def test_source_binding_replays_utf8_multihunk_and_ignores_spoofed_heading() -> None:
    base = "# 账户\n地址: 旧址\n周期: 7 days\n"
    raw = base.encode()
    old_address = "旧址".encode()
    old_days = b"7"
    address_start = raw.index(old_address)
    days_start = raw.index(old_days)
    binding = analyze_query_binding(
        question="账户地址是什么?",
        base_text=base,
        ordered_patches=(
            {
                "expected_revision": 1,
                "start_byte": address_start,
                "end_byte": address_start + len(old_address),
                "removed_utf8": "旧址",
                "replacement_utf8": "新址",
                "kind": "replace",
                "source_heading": "SPOOFED",
            },
            {
                "expected_revision": 1,
                "start_byte": days_start,
                "end_byte": days_start + 1,
                "removed_utf8": "7",
                "replacement_utf8": "14",
                "kind": "replace",
                "source_heading": "SPOOFED",
            },
        ),
    )
    assert binding["source_binding_status"] == "VERIFIED"
    assert all(row["source_heading"] == "账户" for row in binding["patch_evidence"])
    assert all(row["source_position_verified"] for row in binding["patch_evidence"])


def test_missing_native_patch_position_is_structure_unknown() -> None:
    binding = analyze_query_binding(
        question="What address is current?",
        base_text="# Account\nAddress: old\n",
        ordered_patches=(
            {
                "kind": "replace",
                "removed_utf8": "old",
                "replacement_utf8": "new",
                "source_heading": "Account",
            },
        ),
    )
    assert binding["source_binding_status"] == "UNKNOWN"
    assert "SOURCE_BOUND_PATCH_IDENTITY_UNKNOWN" in binding["risk_reasons"]


def test_context_overflow_prefers_supported_folded_before_full() -> None:
    decision = select_request_view(
        candidates(ordered=34_000, folded=18_000, full=19_000),
        binding=safe_binding(),
        patch_count=3,
        folded_effective_update_count=3,
    )
    assert decision["selected_view"] == "FOLDED_UPDATES_V2"
    assert decision["selection_reason"] == "FOLDED_RECOVERS_ORDERED_CONTEXT_OVERFLOW"


def test_verified_history_redundancy_selects_shorter_folded() -> None:
    decision = select_request_view(
        candidates(ordered=22_000, folded=15_000, full=19_000),
        binding=safe_binding(),
        patch_count=6,
        folded_effective_update_count=2,
    )
    assert decision["selected_view"] == "FOLDED_UPDATES_V2"
    assert decision["selection_reason"] == "FOLDED_REMOVES_VERIFIED_HISTORY_REDUNDANCY"


def test_full_token_count_alone_does_not_override_legal_ordered_prefix() -> None:
    decision = select_request_view(
        candidates(ordered=20_000, folded=21_000, full=19_000),
        binding=safe_binding(),
        patch_count=1,
        folded_effective_update_count=1,
    )
    assert decision["selected_view"] == "ORDERED_AFTER_ONLY"


def test_observed_legal_ordered_hit_preserves_stable_base_path() -> None:
    decision = select_request_view(
        candidates(
            ordered=20_000,
            folded=21_000,
            full=19_000,
            ordered_cache="OBSERVED_PRIOR_HIT:GPU_APC",
        ),
        binding=safe_binding(),
        patch_count=1,
        folded_effective_update_count=1,
    )
    assert decision["selected_view"] == "ORDERED_AFTER_ONLY"
    assert decision["selection_reason"] == "ORDERED_STABLE_BASE_QUALIFIED"


def test_selector_records_tokenization_and_candidate_rejects() -> None:
    rows = list(candidates())
    rows[1] = candidate(
        RequestView.FOLDED_UPDATES_V2,
        1,
        supported=False,
    )
    decision = select_request_view(
        rows,
        binding=safe_binding(),
        patch_count=0,
        folded_effective_update_count=None,
    )
    assert decision["candidate_tokenization_ms"] == 3.0
    assert "FOLDED_UPDATES_V2" in decision["rejected_candidates"]
    assert decision["uses_post_request_accepted_tokens"] is False


def _folded_summary(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "anchor_bytes": 80,
        "effective_change_bytes": 20,
        "effective_current_bytes": 10,
        "effective_update_count": 1,
        "historical_mutation_bytes": 120,
        "history_replacement_bytes": 60,
        "location_context_expansion_count": 0,
        "max_overwrite_depth": 3,
        "paragraph_expansion_count": 0,
        "unresolved_anchor_count": 0,
        "whole_base_range": False,
    }
    value.update(overrides)
    return value


def test_cheap_geometry_selects_early_ordered_late_full_and_repeat_folded() -> None:
    early = select_request_view_cheap(
        binding=safe_binding(),
        base_bytes=10_000,
        latest_bytes=10_010,
        patch_count=1,
        ordered_model_visible_bytes=400,
        folded_supported=True,
        folded_summary=_folded_summary(max_overwrite_depth=1),
        effective_spans=({"base_start_byte": 100},),
    )
    assert early["selected_view"] == "ORDERED_AFTER_ONLY"
    late = select_request_view_cheap(
        binding=safe_binding(),
        base_bytes=10_000,
        latest_bytes=10_010,
        patch_count=1,
        ordered_model_visible_bytes=400,
        folded_supported=True,
        folded_summary=_folded_summary(max_overwrite_depth=1),
        effective_spans=({"base_start_byte": 9_000},),
    )
    assert late["selected_view"] == "FULL_LATEST"
    patch_bound = safe_binding()
    patch_bound["source_locator"] = {"status": "PATCH_BOUND_VERIFIED"}
    late_bound = select_request_view_cheap(
        binding=patch_bound,
        base_bytes=10_000,
        latest_bytes=10_010,
        patch_count=25,
        ordered_model_visible_bytes=7_000,
        folded_supported=True,
        folded_summary=_folded_summary(
            max_overwrite_depth=1,
            effective_update_count=25,
            historical_mutation_bytes=6_000,
            effective_change_bytes=4_000,
            history_replacement_bytes=5_000,
        ),
        effective_spans=({"base_start_byte": 9_000},),
    )
    assert late_bound["selected_view"] == "ORDERED_AFTER_ONLY"
    assert late_bound["selection_reason"] == "VERIFIED_PATCH_BOUND_AFTER_ONLY"
    repeated = select_request_view_cheap(
        binding=safe_binding(),
        base_bytes=10_000,
        latest_bytes=10_000,
        patch_count=6,
        ordered_model_visible_bytes=1_500,
        folded_supported=True,
        folded_summary=_folded_summary(),
        effective_spans=({"base_start_byte": 5_000},),
    )
    assert repeated["selected_view"] == "FOLDED_UPDATES_V2"
    assert repeated["features"]["overlap_ratio"] > 0.25
    assert repeated["features"]["effective_change_ratio"] == 0.002
    assert repeated["candidate_tokenization_calls"] == 0
    assert repeated["candidate_prompt_preview_calls"] == 0
    assert repeated["extra_cache_status_rpc_calls"] == 0
    assert repeated["uses_live_cache_residency"] is False


def test_cheap_geometry_fails_closed_without_question_boundary_evidence() -> None:
    binding = safe_binding()
    binding["risk_reasons"] = ["BUSINESS_QUESTION_BOUNDARY_UNKNOWN"]
    result = select_request_view_cheap(
        binding=binding,
        base_bytes=10_000,
        latest_bytes=10_010,
        patch_count=4,
        ordered_model_visible_bytes=2_000,
        folded_supported=True,
        folded_summary=_folded_summary(),
        effective_spans=({"base_start_byte": 10},),
    )
    assert result["selected_view"] == "FULL_LATEST"
    assert result["selection_reason"] == "QUALITY_RISK_FAIL_CLOSED"


def test_folded_delete_recovery_is_explicit_and_native_oracle_qualified() -> None:
    binding = safe_binding()
    binding.update(
        {
            "risk_reasons": ["DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"],
            "has_delete": True,
            "source_locator": {"status": "PATCH_BOUND_VERIFIED"},
        }
    )
    inputs = {
        "binding": binding,
        "base_bytes": 10_000,
        "latest_bytes": 10_010,
        "patch_count": 6,
        "ordered_model_visible_bytes": 1_500,
        "folded_supported": True,
        "folded_summary": _folded_summary(),
        "effective_spans": ({"base_start_byte": 5_000},),
    }
    production = select_request_view_cheap(**inputs)
    assert production["selected_view"] == "FULL_LATEST"
    assert production["selection_reason"] == "QUALITY_RISK_FAIL_CLOSED"
    assert production["research_opt_in"]["production_default_unchanged"] is True

    research = select_request_view_cheap(
        **inputs, allow_folded_delete_recovery=True
    )
    assert research["selected_view"] == "FOLDED_UPDATES_V2"
    assert (
        research["selection_reason"]
        == "QUALIFIED_CURRENT_EFFECTIVE_DELETE_RECOVERY"
    )
    assert research["research_opt_in"]["folded_delete_recovery_eligible"] is True

    unsafe = dict(inputs)
    unsafe["folded_summary"] = _folded_summary(unresolved_anchor_count=1)
    rejected = select_request_view_cheap(
        **unsafe, allow_folded_delete_recovery=True
    )
    assert rejected["selected_view"] == "FULL_LATEST"
    assert rejected["research_opt_in"]["folded_delete_recovery_eligible"] is False


def test_cheap_geometry_does_not_call_disjoint_history_overlap() -> None:
    result = select_request_view_cheap(
        binding=safe_binding(),
        base_bytes=10_000,
        latest_bytes=10_020,
        patch_count=3,
        ordered_model_visible_bytes=1_000,
        folded_supported=True,
        folded_summary=_folded_summary(
            effective_update_count=3,
            max_overwrite_depth=1,
            historical_mutation_bytes=300,
            effective_change_bytes=50,
        ),
        effective_spans=(
            {"base_start_byte": 10},
            {"base_start_byte": 5_000},
            {"base_start_byte": 9_000},
        ),
    )
    assert result["features"]["overlap_ratio"] == 0.0
    assert result["selected_view"] != "FOLDED_UPDATES_V2"


def _cache_calibration(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "calibration_id": "unit-v1",
        "tokens_per_byte": 0.25,
        "prompt_token_intercept": 100.0,
        "prefill_ms_per_token": 0.1,
        "prepare_ms_by_view": {
            "ORDERED_AFTER_ONLY": 1.0,
            "FOLDED_UPDATES_V2": 1.0,
            "FULL_LATEST": 1.0,
        },
        "decode_ms": 2.0,
        "other_ms": 1.0,
        "switch_penalty_ms": 0.5,
        "hysteresis_abs_ms": 2.0,
        "hysteresis_relative": 0.05,
        "apc_capacity_tokens": 20_496,
        "short_window_requests": 4,
        "stable_view_common_prefix_verified": True,
    }
    value.update(overrides)
    return value


def test_cache_aware_quality_gate_admits_safe_base_only_binding() -> None:
    binding = safe_binding()
    binding.update(
        source_locator={"status": "UNIQUE_BASE_ONLY_VERIFIED"},
        has_delete=False,
    )
    result = select_request_view_cache_aware(
        binding=binding,
        base_bytes=10_000,
        latest_bytes=10_010,
        patch_count=2,
        ordered_model_visible_bytes=400,
        folded_supported=True,
        folded_summary=_folded_summary(max_overwrite_depth=1),
        effective_spans=({"base_start_byte": 100},),
        source_revision=3,
        source_generation=1,
        cost_calibration=_cache_calibration(),
    )
    assert "ORDERED_AFTER_ONLY" in result["quality_gate"]["legal_candidates"]
    assert result["selected_view"] != "FULL_LATEST"
    assert result["candidate_tokenization_calls"] == 0


def test_interval_oracle_clears_only_disjoint_base_line_conflict() -> None:
    binding = {
        "risk_reasons": [
            "STABLE_BASE_BINDING_WITH_NEWER_COMPETING_FIELD_CLASS"
        ],
        "repeated_field_conflict": True,
        "source_locator": {
            "status": "UNIQUE_BASE_ONLY_VERIFIED",
            "selected": {
                "base_line_start_byte": 100,
                "base_line_end_byte": 140,
            },
        },
    }
    clean = qualify_unchanged_base_binding(
        binding,
        effective_spans=({"base_start_byte": 10, "base_end_byte": 20},),
        folded_summary={
            "whole_base_range": False,
            "unresolved_anchor_count": 0,
        },
    )
    assert clean["risk_reasons"] == []
    assert clean["unchanged_base_locator_verified"] is True

    overlap = qualify_unchanged_base_binding(
        binding,
        effective_spans=(
            {"base_start_byte": 120, "base_end_byte": 130},
        ),
        folded_summary={
            "whole_base_range": False,
            "unresolved_anchor_count": 0,
        },
    )
    assert overlap["risk_reasons"] == binding["risk_reasons"]
    assert overlap["unchanged_base_locator_verified"] is False


def test_delete_veto_is_request_local_for_verified_non_delete_patch() -> None:
    binding = {
        "risk_reasons": ["DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"],
        "has_delete": True,
        "source_locator": {
            "status": "PATCH_BOUND_VERIFIED",
            "selected": {"patch_indexes": [3]},
        },
        "patch_evidence": [
            {
                "index": 2,
                "kind": "delete",
                "source_position_verified": True,
            },
            {
                "index": 3,
                "kind": "replace",
                "source_position_verified": True,
            },
        ],
    }
    qualified = qualify_unrelated_delete_history(binding)
    assert qualified["risk_reasons"] == []
    assert qualified["unrelated_delete_history_verified"] is True
    assert qualified["question_bound_patch_indexes"] == [3]

    deleted = dict(binding)
    deleted["source_locator"] = {
        "status": "PATCH_BOUND_VERIFIED",
        "selected": {"patch_indexes": [2]},
    }
    retained = qualify_unrelated_delete_history(deleted)
    assert retained["risk_reasons"] == [
        "DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"
    ]
    assert retained["unrelated_delete_history_verified"] is False


def test_cache_aware_retains_quality_risk_full_and_qualified_delete_folded() -> None:
    ambiguous = safe_binding()
    ambiguous.update(
        risk_reasons=["STABLE_BASE_BINDING_WITH_NEWER_COMPETING_FIELD_CLASS"],
        repeated_field_conflict=True,
        source_locator={"status": "UNIQUE_BASE_ONLY_VERIFIED"},
        has_delete=False,
    )
    common = {
        "base_bytes": 10_000,
        "latest_bytes": 10_010,
        "patch_count": 6,
        "ordered_model_visible_bytes": 1_500,
        "folded_supported": True,
        "folded_summary": _folded_summary(),
        "effective_spans": ({"base_start_byte": 5_000},),
        "source_revision": 7,
        "source_generation": 1,
        "cost_calibration": _cache_calibration(),
    }
    full = select_request_view_cache_aware(binding=ambiguous, **common)
    assert full["quality_gate"]["legal_candidates"] == ["FULL_LATEST"]
    assert full["selected_view"] == "FULL_LATEST"

    deletion = safe_binding()
    deletion.update(
        risk_reasons=["DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"],
        source_locator={"status": "PATCH_BOUND_VERIFIED"},
        has_delete=True,
    )
    folded = select_request_view_cache_aware(binding=deletion, **common)
    assert folded["quality_gate"]["legal_candidates"] == [
        "FOLDED_UPDATES_V2",
        "FULL_LATEST",
    ]
    assert folded["selected_view"] == "FOLDED_UPDATES_V2"


def test_cache_aware_uses_past_hot_prefix_and_hysteresis() -> None:
    binding = safe_binding()
    binding.update(
        source_locator={"status": "PATCH_BOUND_VERIFIED"},
        has_delete=False,
    )
    result = select_request_view_cache_aware(
        binding=binding,
        base_bytes=10_000,
        latest_bytes=10_010,
        patch_count=3,
        ordered_model_visible_bytes=1_000,
        folded_supported=True,
        folded_summary=_folded_summary(),
        effective_spans=({"base_start_byte": 5_000},),
        source_revision=4,
        source_generation=1,
        recent_observation={
            "selected_view": "ORDERED_AFTER_ONLY",
            "revision": 3,
            "generation": 1,
            "prompt_tokens": 2_850,
            "completed_requests": 3,
            "cache_state": "HOT_ESTIMATED",
        },
        cost_calibration=_cache_calibration(hysteresis_abs_ms=100.0),
    )
    ordered = result["cost_stage"]["candidate_costs_ms"][
        "ORDERED_AFTER_ONLY"
    ]
    assert ordered["reuse_reason"] == "VERIFIED_STABLE_BASE_COMMON_PREFIX"
    assert result["selected_view"] == "ORDERED_AFTER_ONLY"
    assert result["cost_stage"]["hysteresis"]["retained_incumbent"] is True


def test_cache_aware_cost_cannot_promote_sparse_low_redundancy_folded() -> None:
    """Byte-oracle support alone is not a Folded semantic qualification."""

    binding = safe_binding()
    binding.update(
        source_locator={"status": "PATCH_BOUND_VERIFIED"},
        has_delete=False,
    )
    result = select_request_view_cache_aware(
        binding=binding,
        base_bytes=40_000,
        latest_bytes=40_000,
        patch_count=8,
        ordered_model_visible_bytes=2_000,
        folded_supported=True,
        folded_summary=_folded_summary(
            historical_mutation_bytes=16,
            effective_change_bytes=16,
            effective_update_count=8,
            max_overwrite_depth=1,
        ),
        effective_spans=tuple(
            {"base_start_byte": 1_000 + index * 3_000} for index in range(8)
        ),
        source_revision=9,
        source_generation=1,
        cost_calibration=_cache_calibration(),
    )
    assert result["selected_view"] == "ORDERED_AFTER_ONLY"
    assert result["quality_gate"]["folded_structure_qualified"] is False
    assert "FOLDED_UPDATES_V2" not in result["quality_gate"]["legal_candidates"]
    assert (
        result["quality_gate"]["candidate_reasons"]["FOLDED_UPDATES_V2"]
        == "QUALITY_OR_FOLDED_STRUCTURE_GATE"
    )


def test_cache_aware_keeps_folded_for_verified_repeat_coverage() -> None:
    binding = safe_binding()
    binding.update(
        source_locator={"status": "PATCH_BOUND_VERIFIED"},
        has_delete=False,
    )
    result = select_request_view_cache_aware(
        binding=binding,
        base_bytes=40_000,
        latest_bytes=40_000,
        patch_count=8,
        ordered_model_visible_bytes=4_000,
        folded_supported=True,
        folded_summary=_folded_summary(
            historical_mutation_bytes=800,
            effective_change_bytes=100,
            effective_update_count=1,
            max_overwrite_depth=8,
            effective_current_bytes=100,
            anchor_bytes=80,
        ),
        effective_spans=({"base_start_byte": 1_000},),
        source_revision=9,
        source_generation=1,
        cost_calibration=_cache_calibration(),
    )
    assert result["quality_gate"]["folded_structure_qualified"] is True
    assert "FOLDED_UPDATES_V2" in result["quality_gate"]["legal_candidates"]
    assert result["selected_view"] == "FOLDED_UPDATES_V2"
