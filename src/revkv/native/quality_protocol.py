"""Versioned, representation-neutral quality protocol for EC15.

The protocol is intentionally independent of ORDERED/FOLDED/FULL rendering.
It changes the instruction given to every arm, but does not relax the exact
source-span correctness rule used by EC14.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

EC15_QA_PROTOCOL_V2 = """You answer using only the latest document view supplied in this request.
Follow the question literally; do not substitute a nearby, more prominent, or memorized fact.
For Markdown structure questions, inspect the entire supplied document in physical order and ignore headings inside fenced code.  In particular, first and last refer to physical document order.
Return exactly the requested source span, with no explanation, label, quotation marks, or Markdown prefix.  If the requested fact is absent or not uniquely supported, return UNKNOWN.

"""

EC15_QA_PROTOCOL_V2_ID = "ROCKSKV_SOURCE_GROUNDED_EXACT_V2"


# EC18 H8 proved that V2's instruction to return an exact source span was
# incompatible with many independently frozen, semantically paraphrased gold
# answers.  V3 changes the answer protocol, not the historical V2 scorer or
# outcomes: every representation receives the same concise semantic rule and
# the original exact-gold score remains reported alongside diagnostics.
EC19_QA_PROTOCOL_V3 = """You answer using only the latest document view supplied in this request.
Follow the question literally; do not substitute a nearby, more prominent, memorized, or superseded fact.
Return the shortest answer that directly satisfies the question, with no explanation, label, quotation marks, or Markdown prefix.
For yes/no questions about what the document states, answer YES only when the latest document explicitly supports the claim; otherwise answer NO.
If a non-yes/no fact is absent or not uniquely supported by the latest document, return UNKNOWN.

"""

EC19_QA_PROTOCOL_V3_ID = "ROCKSKV_LATEST_SEMANTIC_CONCISE_V3"


def normalize_exact(value: str) -> str:
    """Normalize Unicode case and whitespace, matching the frozen EC14 rule."""

    return " ".join(value.strip().casefold().split())


def normalize_wrapper_only(value: str) -> str:
    """Remove presentation-only wrappers for diagnostics, never for strict PASS."""

    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "`\"'":
        value = value[1:-1].strip()
    value = value.lstrip("#").strip()
    return normalize_exact(value)


def score_source_span_v2(answer: str, gold: str) -> dict[str, Any]:
    """Score one answer without granting format-normalized answers a PASS."""

    strict = normalize_exact(answer) == normalize_exact(gold)
    wrapper = not strict and normalize_wrapper_only(answer) == normalize_wrapper_only(gold)
    return {
        "strict_correct": strict,
        "format_normalized_correct": strict or wrapper,
        "formal_pass": strict,
        "error_class": (
            "PASS" if strict else "FORMAT_ONLY" if wrapper else "FACTUAL_OR_EXTRA_CONTENT"
        ),
        "scorer": "ROCKSKV_SOURCE_SPAN_EXACT_V2",
        "protocol": EC15_QA_PROTOCOL_V2_ID,
    }


def protocol_identity() -> dict[str, str]:
    payload = {
        "protocol": EC15_QA_PROTOCOL_V2_ID,
        "system_prompt": EC15_QA_PROTOCOL_V2,
        "formal_pass": "UNICODE_CASEFOLD_WHITESPACE_EXACT_ONLY",
        "format_normalized": "DIAGNOSTIC_ONLY",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(canonical).hexdigest()}


def ec19_protocol_identity() -> dict[str, str]:
    """Return the frozen EC19 development-protocol identity."""

    payload = {
        "protocol": EC19_QA_PROTOCOL_V3_ID,
        "system_prompt": EC19_QA_PROTOCOL_V3,
        "formal_pass": "HISTORICAL_EXACT_GOLD_UNCHANGED",
        "semantic_diagnostic": "SOURCE_REVIEWED_SEPARATE_FROM_FORMAL_PASS",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(canonical).hexdigest()}


EC20_QA_PROTOCOL_V2 = """Answer using only the latest document view in this request.
Return one explicit field value and nothing else. Preserve identifier spelling and required units.
Do not include superseded values, alternatives, explanations, labels, or Markdown.
If the field is absent or not uniquely supported, return UNKNOWN.

"""

EC20_QA_PROTOCOL_V2_ID = "ROCKSKV_EXPLICIT_VERSIONED_SCALAR_V2"
EC20_SCALAR_SCORER_V2_1_ID = "ROCKSKV_EXPLICIT_SCALAR_EXACT_ALIASES_V2_1"
V5_DIMENSIONAL_SCORER_ID = "ROCKSKV_EXPLICIT_SCALAR_DIMENSIONAL_V5"
FACT_EXACT_V1_ID = "ROCKSKV_FACT_EXACT_V1"
FORMAT_COMPLIANCE_V1_ID = "ROCKSKV_FORMAT_COMPLIANCE_V1"


@dataclass(frozen=True)
class ScalarFactSpec:
    """Pre-frozen, source-grounded answer contract for one explicit fact."""

    question_id: str
    answer_type: str
    canonical_answer: str
    accepted_aliases: tuple[str, ...]
    rejected_superseded_answers: tuple[str, ...]
    case_sensitive: bool
    source_repository: str
    source_commit: str
    source_path: str
    evidence_start_byte: int
    evidence_end_byte: int
    evidence_sha256: str
    evidence_review: str
    license_id: str

    def validate(self) -> None:
        if self.answer_type not in {
            "IDENTIFIER",
            "NUMBER",
            "NUMBER_WITH_UNIT",
            "ENUM_OR_OPTION",
        }:
            raise ValueError("unsupported scalar answer_type")
        for name in (
            "question_id",
            "canonical_answer",
            "source_repository",
            "source_commit",
            "source_path",
            "evidence_sha256",
            "evidence_review",
            "license_id",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or "\x00" in value:
                raise ValueError(f"{name} must be non-empty NUL-free text")
        if self.evidence_review not in {"AUTO_VERIFIED", "HUMAN_REVIEWED"}:
            raise ValueError("evidence_review must disclose AUTO or HUMAN review")
        if (
            isinstance(self.evidence_start_byte, bool)
            or not isinstance(self.evidence_start_byte, int)
            or self.evidence_start_byte < 0
            or isinstance(self.evidence_end_byte, bool)
            or not isinstance(self.evidence_end_byte, int)
            or self.evidence_end_byte <= self.evidence_start_byte
        ):
            raise ValueError("evidence byte span is invalid")
        if len(self.evidence_sha256) != 64 or any(
            character not in "0123456789abcdef"
            for character in self.evidence_sha256.casefold()
        ):
            raise ValueError("evidence_sha256 must be a hex SHA-256")
        if self.canonical_answer in self.rejected_superseded_answers:
            raise ValueError("canonical answer cannot also be superseded")


def _scalar_text(value: str, *, case_sensitive: bool) -> str:
    value = value.strip()
    if value.startswith("```") and value.endswith("```"):
        value = value[3:-3].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "`\"'":
        value = value[1:-1].strip()
    value = " ".join(value.split())
    return value if case_sensitive else value.casefold()


def _atom_spans(text: str, atom: str) -> tuple[tuple[int, int], ...]:
    # Do not let 3.2 match 13.20, but preserve punctuation inside API names and
    # units.  This is used only for contradiction diagnosis; PASS remains exact.
    return tuple(
        match.span()
        for match in re.finditer(
            r"(?<![\w.])" + re.escape(atom) + r"(?![\w.])", text
        )
    )


def score_scalar_fact_v2(answer: str, spec: ScalarFactSpec) -> dict[str, Any]:
    """Exact scalar scorer with frozen aliases and old/new contradiction rejection."""

    spec.validate()
    if not isinstance(answer, str):
        raise TypeError("answer must be text")
    normalized = _scalar_text(answer, case_sensitive=spec.case_sensitive)
    accepted = tuple(
        dict.fromkeys(
            _scalar_text(value, case_sensitive=spec.case_sensitive)
            for value in (spec.canonical_answer, *spec.accepted_aliases)
        )
    )
    rejected = tuple(
        dict.fromkeys(
            _scalar_text(value, case_sensitive=spec.case_sensitive)
            for value in spec.rejected_superseded_answers
        )
    )
    exact = normalized in accepted
    exact_rejected = normalized in rejected
    accepted_spans = {
        value: _atom_spans(normalized, value) for value in accepted
    }
    present_accepted = [value for value, spans in accepted_spans.items() if spans]
    occupied_accepted_spans = tuple(
        span for spans in accepted_spans.values() for span in spans
    )
    rejected_spans = {
        value: tuple(
            span
            for span in _atom_spans(normalized, value)
            if not any(
                accepted_start <= span[0] and span[1] <= accepted_end
                for accepted_start, accepted_end in occupied_accepted_spans
            )
        )
        for value in rejected
    }
    present_rejected = [value for value, spans in rejected_spans.items() if spans]
    # An exact current scalar cannot also contain a second answer.  Check it
    # before contradiction diagnostics so a shorter historical scalar that is
    # a lexical prefix of the current value cannot manufacture a conflict.
    if exact:
        error = "PASS"
    elif exact_rejected:
        error = "SUPERSEDED_FACT"
    elif present_rejected and present_accepted:
        error = "CONTRADICTORY_CURRENT_AND_SUPERSEDED"
    elif present_rejected:
        error = "SUPERSEDED_FACT"
    elif len(present_accepted) > 1:
        error = "MULTIPLE_ACCEPTED_VALUES"
    elif present_accepted:
        error = "EXTRA_CONTENT_OR_MULTIPLE_ANSWERS"
    elif normalized == "unknown":
        error = "UNKNOWN_ON_EXPLICIT_FACT"
    else:
        error = "WRONG_VALUE_IDENTIFIER_OR_UNIT"
    # Semantic and output-contract qualification are deliberately separate.
    # This diagnostic is stricter than substring correctness: exactly one
    # pre-frozen accepted atom must be present and no superseded atom may be
    # present. It can mark "30 days' notice" as factually supported while
    # retaining the formal exact-format failure.
    semantic_pass = len(present_accepted) == 1 and not present_rejected
    return {
        "formal_pass": error == "PASS",
        "strict_format_pass": error == "PASS",
        "semantic_pass": semantic_pass,
        "normalized_answer": normalized,
        "canonical_answer": accepted[0],
        "matched_accepted": present_accepted,
        "matched_superseded": present_rejected,
        "error_class": error,
        "scorer": EC20_SCALAR_SCORER_V2_1_ID,
        "protocol": EC20_QA_PROTOCOL_V2_ID,
        "substring_correctness_used": False,
        "semantic_rule": "ONE_FROZEN_ACCEPTED_ATOM_AND_NO_SUPERSEDED_ATOM",
        "aliases_frozen_before_output": True,
    }


def _fact_exact_text(value: str, *, case_sensitive: bool) -> str:
    """Apply only the representation normalization frozen for V29.

    NFC and Unicode whitespace collapsing are representation changes.  They do
    not remove units, labels, punctuation, qualifiers, or explanatory text.
    """

    if not isinstance(value, str):
        raise TypeError("fact answer must be text")
    value = " ".join(unicodedata.normalize("NFC", value).strip().split())
    return value if case_sensitive else value.casefold()


def _contains_atom(text: str, atom: str) -> bool:
    return bool(_atom_spans(text, atom))


def score_fact_exact_v1(answer: str, spec: ScalarFactSpec) -> dict[str, Any]:
    """Score factual equality separately from output-format compliance.

    FACT_EXACT_V1 accepts a frozen canonical value or alias after only the
    declared Unicode/whitespace/case normalization.  It additionally permits
    one terminal sentence period only when removing it yields the canonical
    Gold exactly.  FORMAT_COMPLIANCE_V1 does not grant that exception.

    Diagnostics never upgrade a row: matching a substring in explanation,
    contradictory text, a stale value, or a wrong unit remains a failure.
    """

    spec.validate()
    normalized = _fact_exact_text(answer, case_sensitive=spec.case_sensitive)
    canonical = _fact_exact_text(
        spec.canonical_answer, case_sensitive=spec.case_sensitive
    )
    accepted = tuple(
        dict.fromkeys(
            _fact_exact_text(value, case_sensitive=spec.case_sensitive)
            for value in (spec.canonical_answer, *spec.accepted_aliases)
        )
    )
    rejected = tuple(
        dict.fromkeys(
            _fact_exact_text(value, case_sensitive=spec.case_sensitive)
            for value in spec.rejected_superseded_answers
        )
    )
    format_pass = normalized in accepted
    punctuation_only = False
    alias_punctuation_only = False
    if not format_pass and normalized.endswith((".", "。")):
        without_period = normalized[:-1].rstrip()
        punctuation_only = without_period == canonical
        alias_punctuation_only = without_period in accepted and not punctuation_only
    fact_pass = format_pass or punctuation_only

    present_current = [value for value in accepted if _contains_atom(normalized, value)]
    present_stale = [value for value in rejected if _contains_atom(normalized, value)]
    numeric_answer = _numeric_atoms(normalized)
    numeric_gold = _numeric_atoms(canonical)
    negated = bool(
        re.search(r"(?:^|\s)(?:not|no|never|neither|without)(?:\s|$)", normalized)
    )
    if format_pass:
        category = "PASS_EXACT"
    elif punctuation_only:
        category = "PUNCTUATION_ONLY"
    elif normalized in rejected or present_stale:
        category = "STALE_OR_SUPERSEDED"
    elif present_current and negated:
        category = "NEGATION_OR_CONTRADICTION"
    elif numeric_answer and numeric_gold and numeric_answer == numeric_gold:
        category = "WRONG_UNIT_OR_QUALIFIER"
    elif present_current or alias_punctuation_only:
        category = "AMBIGUOUS_EXTRA_TEXT"
    elif normalized == "unknown":
        category = "UNKNOWN_ON_EXPLICIT_FACT"
    else:
        category = "WRONG_VALUE"
    return {
        "fact_exact_pass": fact_pass,
        "format_compliance_pass": format_pass,
        "category": category,
        "normalized_answer": normalized,
        "normalized_canonical": canonical,
        "matched_current_atoms": present_current,
        "matched_superseded_atoms": present_stale,
        "fact_scorer": FACT_EXACT_V1_ID,
        "format_scorer": FORMAT_COMPLIANCE_V1_ID,
        "terminal_period_exception": punctuation_only,
        "substring_correctness_used": False,
        "aliases_frozen_before_output": True,
    }


def v29_scoring_identity() -> dict[str, str]:
    payload = {
        "fact_scorer": FACT_EXACT_V1_ID,
        "format_scorer": FORMAT_COMPLIANCE_V1_ID,
        "normalization": "NFC+TRIM+UNICODE_WHITESPACE+DECLARED_CASE",
        "terminal_period": "AT_MOST_ONE_ONLY_IF_CANONICAL_GOLD_MATCHES",
        "extra_text": "FAIL_NO_SUBSTRING_PASS",
        "superseded_or_contradictory": "FAIL",
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(canonical).hexdigest()}


def _numeric_atoms(value: str) -> tuple[str, ...]:
    """Extract numeric fact atoms without treating them as a formal answer."""

    return tuple(
        match.group(0)
        for match in re.finditer(r"(?<![\w.])-?\d+(?:[.,]\d+)*(?![\w.])", value)
    )


def score_scalar_fact_v5(answer: str, spec: ScalarFactSpec) -> dict[str, Any]:
    """Keep the strict V2 result while separating fact, unit/scope and format.

    `formal_pass` is deliberately unchanged.  For NUMBER_WITH_UNIT only, a
    unique matching numeric atom can establish the fact-content diagnostic
    even when the required unit or currency is absent.  It never qualifies the
    answer: `unit_scope_pass` and `strict_output_pass` must also hold.  This
    makes `$0.70` versus `0.70` observable without rewriting historical gold.
    """

    result = score_scalar_fact_v2(answer, spec)
    normalized = _scalar_text(answer, case_sensitive=spec.case_sensitive)
    if spec.answer_type == "NUMBER_WITH_UNIT":
        accepted_numbers = {
            atom
            for value in (spec.canonical_answer, *spec.accepted_aliases)
            for atom in _numeric_atoms(
                _scalar_text(value, case_sensitive=spec.case_sensitive)
            )
        }
        rejected_numbers = {
            atom
            for value in spec.rejected_superseded_answers
            for atom in _numeric_atoms(
                _scalar_text(value, case_sensitive=spec.case_sensitive)
            )
        }
        observed_numbers = _numeric_atoms(normalized)
        fact_content_pass = (
            len(observed_numbers) == 1
            and observed_numbers[0] in accepted_numbers
            and observed_numbers[0] not in rejected_numbers
        )
    else:
        fact_content_pass = result["semantic_pass"]
    result.update(
        {
            "fact_content_pass": fact_content_pass,
            "unit_scope_pass": result["semantic_pass"],
            "strict_output_pass": result["strict_format_pass"],
            "dimensional_scorer": V5_DIMENSIONAL_SCORER_ID,
            "fact_only_is_not_formal_pass": True,
        }
    )
    return result


def ec20_protocol_identity() -> dict[str, str]:
    payload = {
        "protocol": EC20_QA_PROTOCOL_V2_ID,
        "system_prompt": EC20_QA_PROTOCOL_V2,
        "scorer": EC20_SCALAR_SCORER_V2_1_ID,
        "formal_pass": "EXACT_SCALAR_OR_PRE_FROZEN_ALIAS",
        "contradiction_rule": (
            "REJECT_SEPARATE_CURRENT_PLUS_SUPERSEDED_OR_MULTIPLE_VALUES;"
            "IGNORE_REJECTED_LEXEMES_NESTED_INSIDE_AN_ACCEPTED_SCALAR"
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(canonical).hexdigest()}
