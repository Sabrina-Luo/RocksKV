"""Frozen natural-language QA contract and deterministic rubric helpers.

The rubric helper is deliberately offline.  It is used for the consumed V43
diagnostic set and must never be exposed to the model, Selector, or request
path.  New formal questions require a source-grounded rubric frozen before
their first model output.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Mapping, Sequence


PUBLIC_QA_PROTOCOL_V1_ID = "ROCKSKV_PUBLIC_QA_V1"
PUBLIC_QA_PROTOCOL_V1 = (
    "Answer the question using only the supplied current document version. "
    "Give a concise but complete natural-language answer. Preserve every "
    "condition, number, unit, exception, and scope needed to answer the "
    "question. Rephrasing is allowed; do not copy unrelated text. If the "
    "document does not determine the answer, say that it cannot be determined "
    "from the supplied document.\n\n"
)


def protocol_identity() -> dict[str, str]:
    payload = {
        "protocol": PUBLIC_QA_PROTOCOL_V1_ID,
        "system_prompt": PUBLIC_QA_PROTOCOL_V1,
        "scope": "SHARED_ALL_ARMS_NO_GOLD_RUBRIC_OR_METHOD_IDENTITY_IN_PROMPT",
        "maximum_completion_tokens": "FROZEN_BY_CAMPAIGN",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(canonical).hexdigest()}


def normalize_semantic_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.replace("’", "'").replace("–", "-").replace("—", "-")
    return " ".join(re.findall(r"[\w']+", value, flags=re.UNICODE))


def _group_matches(text: str, alternatives: Sequence[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in alternatives)


def validate_rubric(rubric: Mapping[str, Any]) -> None:
    required = rubric.get("required_groups")
    forbidden = rubric.get("forbidden_groups", [])
    if not isinstance(required, list) or not required:
        raise ValueError("rubric requires non-empty required_groups")
    for label, groups in (("required", required), ("forbidden", forbidden)):
        if not isinstance(groups, list):
            raise ValueError(f"{label}_groups must be a list")
        for group in groups:
            if not isinstance(group, dict) or not isinstance(group.get("id"), str):
                raise ValueError(f"invalid {label} rubric group")
            patterns = group.get("patterns")
            if not isinstance(patterns, list) or not patterns or not all(
                isinstance(pattern, str) and pattern for pattern in patterns
            ):
                raise ValueError(f"invalid patterns in {label} rubric group")


def score_with_frozen_rubric(answer: str, rubric: Mapping[str, Any]) -> dict[str, Any]:
    """Return CORRECT/PARTIAL/INCORRECT without treating partial as correct."""

    validate_rubric(rubric)
    normalized = normalize_semantic_text(answer)
    required = {
        group["id"]: _group_matches(normalized, group["patterns"])
        for group in rubric["required_groups"]
    }
    forbidden = {
        group["id"]: _group_matches(normalized, group["patterns"])
        for group in rubric.get("forbidden_groups", [])
    }
    contradicted = sorted(name for name, matched in forbidden.items() if matched)
    missing = sorted(name for name, matched in required.items() if not matched)
    matched = sorted(name for name, present in required.items() if present)
    if contradicted or not normalized:
        category = "INCORRECT"
    elif not missing:
        category = "CORRECT"
    elif matched:
        category = "PARTIAL"
    else:
        category = "INCORRECT"
    return {
        "protocol": "ROCKSKV_SOURCE_GROUNDED_RUBRIC_V1",
        "category": category,
        "correct": category == "CORRECT",
        "matched_required_groups": matched,
        "missing_required_groups": missing,
        "matched_forbidden_groups": contradicted,
        "normalized_answer": normalized,
        "partial_counts_as_correct": False,
    }


__all__ = [
    "PUBLIC_QA_PROTOCOL_V1",
    "PUBLIC_QA_PROTOCOL_V1_ID",
    "normalize_semantic_text",
    "protocol_identity",
    "score_with_frozen_rubric",
    "validate_rubric",
]
