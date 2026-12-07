"""Conservative request-time selection of RocksKV inference representations.

The selector is deliberately independent of Base maintenance.  It consumes
only information available before the current request executes: authenticated
native material, exact prompt previews from the immutable tokenizer runtime,
and prior cache observations.  Gold answers, model output, future requests and
post-request accepted-token counters are not inputs.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import base64
import binascii
import json
import re
import threading
import time
from typing import Any, Mapping, Sequence

from .quality_protocol import (
    EC15_QA_PROTOCOL_V2,
    EC19_QA_PROTOCOL_V3,
    EC20_QA_PROTOCOL_V2,
)
from .shadow_apc import ShadowAPC


class SelectorContractError(ValueError):
    """A selector input cannot be interpreted without guessing."""


class RequestView(str, Enum):
    ORDERED_AFTER_ONLY = "ORDERED_AFTER_ONLY"
    FOLDED_UPDATES_V2 = "FOLDED_UPDATES_V2"
    FULL_LATEST = "FULL_LATEST"


_STOP_WORDS = {
    "about",
    "according",
    "does",
    "document",
    "from",
    "have",
    "identify",
    "into",
    "latest",
    "policy",
    "states",
    "terms",
    "that",
    "the",
    "their",
    "this",
    "what",
    "when",
    "where",
    "which",
    "with",
}

_FIELD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ADDRESS",
        re.compile(
            r"\b(address|street|road|avenue|boulevard|lane|postal|postcode|zip)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "DURATION",
        re.compile(
            r"\b(day|days|week|weeks|month|months|year|years|period|deadline)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "MONEY",
        re.compile(
            r"(?:[$€£]\s?\d)|\b(fee|price|cost|amount|usd|eur|gbp)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "VERSION",
        re.compile(r"\b(version|release|api|sdk)\b|\bv?\d+\.\d+", re.IGNORECASE),
    ),
    (
        "URL_OR_EMAIL",
        re.compile(r"\b(url|website|email|e-mail)\b|https?://|\S+@\S+", re.IGNORECASE),
    ),
    (
        "PERCENT_OR_LIMIT",
        re.compile(r"\b(percent|percentage|limit|maximum|minimum)\b|\d+\s?%", re.IGNORECASE),
    ),
)


def _terms(text: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"[^\W\d_][\w'-]{2,}", text, flags=re.UNICODE)
        if token.casefold() not in _STOP_WORDS
    }


def _classes(text: str) -> tuple[str, ...]:
    return tuple(name for name, pattern in _FIELD_PATTERNS if pattern.search(text))


def _decoded_patch_text(patch: Mapping[str, Any], field: str) -> str:
    value = patch.get(field)
    return value if isinstance(value, str) else ""


_KNOWN_ANSWER_PROTOCOLS = (
    EC20_QA_PROTOCOL_V2,
    EC19_QA_PROTOCOL_V3,
    EC15_QA_PROTOCOL_V2,
)


def resolve_question_contract(
    question: str,
    *,
    business_question: str | None = None,
    answer_protocol: str | None = None,
) -> dict[str, Any]:
    """Separate model-visible answer instructions from source binding input.

    Explicit callers must prove that the model-visible bytes are exactly the
    concatenation they declare.  Historical callers remain compatible: a
    known, versioned protocol prefix is split deterministically; otherwise the
    entire question is the business question and no protocol is invented.
    """

    if not isinstance(question, str) or not question or "\x00" in question:
        raise SelectorContractError("question must be non-empty text without NUL")
    explicit = business_question is not None or answer_protocol is not None
    if explicit:
        if not isinstance(business_question, str) or not business_question:
            raise SelectorContractError(
                "explicit question contract requires a non-empty business_question"
            )
        if not isinstance(answer_protocol, str):
            raise SelectorContractError(
                "explicit question contract requires answer_protocol text"
            )
        if "\x00" in business_question or "\x00" in answer_protocol:
            raise SelectorContractError("question contract must not contain NUL")
        if question != answer_protocol + business_question:
            raise SelectorContractError(
                "model-visible question differs from answer_protocol + business_question"
            )
        source = "EXPLICIT_CALLER_BOUND"
        # The boundary is authoritative even when the explicit protocol text
        # is application-specific; byte equality prevents a spoofed binding.
        protocol_known = True
    else:
        matched = next(
            (protocol for protocol in _KNOWN_ANSWER_PROTOCOLS if question.startswith(protocol)),
            None,
        )
        if matched is None:
            answer_protocol = ""
            business_question = question
            source = "LEGACY_COMBINED_BOUNDARY_UNKNOWN"
            protocol_known = False
        else:
            answer_protocol = matched
            business_question = question[len(matched) :]
            if not business_question:
                raise SelectorContractError(
                    "known answer protocol prefix lacks a business question"
                )
            source = "KNOWN_VERSIONED_PREFIX_SPLIT"
            protocol_known = True
    assert business_question is not None
    assert answer_protocol is not None
    return {
        "schema": "rockskv.question-contract.v1",
        "business_question": business_question,
        "answer_protocol": answer_protocol,
        "model_question": question,
        "model_question_verified": question == answer_protocol + business_question,
        "source": source,
        "protocol_known": protocol_known,
    }


def _heading_before(data: bytes, position: int) -> str | None:
    """Return the nearest actual Markdown ATX/Setext heading before an offset."""

    if position < 0 or position > len(data):
        return None
    prefix = data[:position].decode("utf-8", errors="strict")
    headings: list[tuple[int, str]] = []
    for match in re.finditer(
        r"(?m)^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", prefix
    ):
        headings.append((match.start(), match.group(1).strip()))
    for match in re.finditer(
        r"(?m)^([^\n]+)\n(?:=+|-+)[ \t]*$", prefix
    ):
        headings.append((match.start(), match.group(1).strip()))
    return max(headings)[1] if headings else None


def _complete_source_headings(data: bytes) -> tuple[tuple[int, int, str], ...]:
    """Index complete headings once for one immutable pre-Revision source."""

    headings: list[tuple[int, int, str]] = []
    for match in re.finditer(
        rb"(?m)^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", data
    ):
        headings.append(
            (match.start(), match.end(), match.group(1).decode("utf-8").strip())
        )
    for match in re.finditer(
        rb"(?m)^([^\n]+)\n(?:=+|-+)[ \t]*$", data
    ):
        headings.append(
            (match.start(), match.end(), match.group(1).decode("utf-8").strip())
        )
    return tuple(sorted(headings))


def _indexed_heading_before(
    data: bytes,
    position: int,
    headings: Sequence[tuple[int, int, str]],
) -> str | None:
    """Match `_heading_before`, with an exact fallback for heading-line edits."""

    line_start = data.rfind(b"\n", 0, position)
    line_start = 0 if line_start < 0 else line_start + 1
    partial = data[line_start:position]
    if partial.startswith(b"#") or re.fullmatch(rb"(?:=+|-+)[ \t]*", partial):
        return _heading_before(data, position)
    eligible = [row for row in headings if row[1] <= position]
    return max(eligible, key=lambda row: row[0])[2] if eligible else None


def _source_context_around(data: bytes, start: int, end: int) -> str:
    """Return the bounded authenticated source line containing one edit.

    A paragraph may contain several independently addressable Markdown list
    rows.  Treating the whole paragraph as one binding produced false matches
    between unrelated controlled fields, so the cheap qualification uses the
    smallest source context with an unambiguous byte boundary.
    """

    left = data.rfind(b"\n", 0, start)
    left = 0 if left < 0 else left + 1
    right = data.find(b"\n", end)
    right = len(data) if right < 0 else right
    if right - left > 2048:
        left = max(left, start - 1024)
        right = min(right, end + 1024)
    return data[left:right].decode("utf-8", errors="strict")


def _source_bound_patch_evidence(
    base_text: str,
    ordered_patches: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Replay patches and derive identity only from source bytes and offsets."""

    rows, complete, _ = _source_bound_patch_evidence_from_current(
        base_text.encode("utf-8"), ordered_patches, index_offset=0
    )
    return rows, complete


def _source_bound_patch_evidence_from_current(
    current: bytes,
    ordered_patches: Sequence[Mapping[str, Any]],
    *,
    index_offset: int,
) -> tuple[list[dict[str, Any]], bool, bytes]:
    """Replay a suffix from an exact, already authenticated revision boundary."""

    rows: list[dict[str, Any]] = []
    complete = True
    cursor = 0
    while cursor < len(ordered_patches):
        revision = ordered_patches[cursor].get(
            "expected_revision", ordered_patches[cursor].get("revision")
        )
        stop = cursor + 1
        while stop < len(ordered_patches) and ordered_patches[stop].get(
            "expected_revision", ordered_patches[stop].get("revision")
        ) == revision:
            stop += 1
        group = ordered_patches[cursor:stop]
        source_headings = _complete_source_headings(current)
        edits: list[tuple[int, int, bytes]] = []
        group_valid = True
        previous_end = -1
        for offset, patch in enumerate(group):
            index = index_offset + cursor + offset
            start = patch.get("start_byte")
            end = patch.get("end_byte")
            removed = _decoded_patch_text(patch, "removed_utf8")
            replacement = _decoded_patch_text(patch, "replacement_utf8")
            valid = (
                isinstance(start, int)
                and not isinstance(start, bool)
                and isinstance(end, int)
                and not isinstance(end, bool)
                and 0 <= start <= end <= len(current)
                and start >= previous_end
                and current[start:end] == removed.encode("utf-8")
            )
            heading = (
                _indexed_heading_before(current, start, source_headings)
                if valid
                else None
            )
            source_context = (
                _source_context_around(current, start, end) if valid else None
            )
            if valid:
                previous_end = end
                edits.append((start, end, replacement.encode("utf-8")))
            else:
                group_valid = False
                complete = False
            rows.append(
                {
                    "index": index,
                    "revision": revision,
                    "start_byte": start,
                    "end_byte": end,
                    "source_heading": heading,
                    "source_context": source_context,
                    "source_position_verified": valid,
                    "removed_utf8": removed,
                    "replacement_utf8": replacement,
                    "kind": str(patch.get("kind", "UNKNOWN")).casefold(),
                }
            )
        if group_valid:
            for start, end, replacement in reversed(edits):
                current = current[:start] + replacement + current[end:]
        cursor = stop
    return rows, complete, current


_LOCATOR_TOKEN_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_LOCATOR_STOP_WORDS = _STOP_WORDS | {
    "answer",
    "current",
    "exactly",
    "give",
    "required",
    "requires",
    "return",
    "value",
}


def _locator_tokens(text: str) -> list[tuple[str, int, int]]:
    return [
        (match.group(0).casefold(), match.start(), match.end())
        for match in _LOCATOR_TOKEN_RE.finditer(text)
    ]


def _count_token_phrase(tokens: Sequence[str], phrase: tuple[str, ...]) -> int:
    width = len(phrase)
    return sum(
        1
        for index in range(0, len(tokens) - width + 1)
        if tuple(tokens[index : index + width]) == phrase
    )


def _token_positions(tokens: Sequence[str]) -> dict[str, list[int]]:
    """Request-local exact index; no cached source or tokenizer semantics."""
    positions: dict[str, list[int]] = {}
    for index, token in enumerate(tokens):
        positions.setdefault(token, []).append(index)
    return positions


@dataclass(frozen=True)
class _PreparedBaseBinding:
    """Immutable-by-convention lexical structure for one exact Base value."""

    text: str
    raw: bytes
    rows: tuple[tuple[str, int, int], ...]
    tokens: tuple[str, ...]
    positions: Mapping[str, tuple[int, ...]]
    terms: frozenset[str]


@dataclass(frozen=True)
class _PreparedSourceBinding:
    """Authenticated replay plus lexical indexes for one exact source state."""

    base: _PreparedBaseBinding
    patch_key: str
    patch_identities: tuple[str, ...]
    source_rows: tuple[Mapping[str, Any], ...]
    source_complete: bool
    current_raw: bytes
    patch_tokens: tuple[tuple[str, ...], ...]
    patch_positions: tuple[Mapping[str, tuple[int, ...]], ...]
    patch_terms: tuple[frozenset[str], ...]
    patch_classes: tuple[tuple[str, ...], ...]


def _prepare_base_binding(base_text: str) -> _PreparedBaseBinding:
    raw = base_text.encode("utf-8")
    rows = tuple(_locator_tokens(base_text))
    tokens = tuple(row[0] for row in rows)
    return _PreparedBaseBinding(
        text=base_text,
        raw=raw,
        rows=rows,
        tokens=tokens,
        positions={
            token: tuple(indexes)
            for token, indexes in _token_positions(tokens).items()
        },
        terms=frozenset(_terms(base_text)),
    )


def _patch_binding_identities(
    ordered_patches: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Exact JSON key for every field consumed by source binding.

    The key is not a digest: equality therefore cannot turn a hash collision
    into cross-source reuse. Values arrive from the authenticated Native JSON
    projection and remain type-sensitive in the canonical encoding.
    """

    fields = (
        "expected_revision",
        "revision",
        "start_byte",
        "end_byte",
        "removed_utf8",
        "replacement_utf8",
        "kind",
    )
    return tuple(
        json.dumps(
            [patch.get(field) for field in fields],
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        for patch in ordered_patches
    )


def _patch_binding_key(ordered_patches: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps(
        _patch_binding_identities(ordered_patches),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _prepare_source_binding(
    base_text: str,
    ordered_patches: Sequence[Mapping[str, Any]],
    *,
    prepared_base: _PreparedBaseBinding | None = None,
    prefix: _PreparedSourceBinding | None = None,
) -> _PreparedSourceBinding:
    base = prepared_base or _prepare_base_binding(base_text)
    if base.text != base_text:
        raise SelectorContractError("prepared Base does not match exact source text")
    identities = _patch_binding_identities(ordered_patches)
    prefix_count = 0
    if prefix is not None:
        prefix_count = len(prefix.patch_identities)
        if (
            prefix.base.text != base_text
            or identities[:prefix_count] != prefix.patch_identities
            or prefix_count >= len(identities)
        ):
            raise SelectorContractError("prepared source prefix mismatch")
        suffix_rows, suffix_complete, current_raw = (
            _source_bound_patch_evidence_from_current(
                prefix.current_raw,
                ordered_patches[prefix_count:],
                index_offset=prefix_count,
            )
        )
        source_rows = list(prefix.source_rows) + suffix_rows
        source_complete = prefix.source_complete and suffix_complete
        patch_tokens = list(prefix.patch_tokens)
        patch_positions = list(prefix.patch_positions)
        patch_terms = list(prefix.patch_terms)
        patch_classes = list(prefix.patch_classes)
        rows_to_prepare = suffix_rows
    else:
        source_rows, source_complete, current_raw = (
            _source_bound_patch_evidence_from_current(
                base.raw, ordered_patches, index_offset=0
            )
        )
        patch_tokens = []
        patch_positions = []
        patch_terms = []
        patch_classes = []
        rows_to_prepare = source_rows
    for source_row in rows_to_prepare:
        locator_text = " ".join(
            (
                str(source_row.get("source_heading") or ""),
                str(source_row.get("source_context") or ""),
                str(source_row.get("removed_utf8") or ""),
                str(source_row.get("replacement_utf8") or ""),
            )
        )
        tokens = tuple(row[0] for row in _locator_tokens(locator_text))
        patch_tokens.append(tokens)
        patch_positions.append(
            {
                token: tuple(indexes)
                for token, indexes in _token_positions(tokens).items()
            }
        )
        visible = " ".join(
            (
                str(source_row.get("removed_utf8") or ""),
                str(source_row.get("replacement_utf8") or ""),
                str(source_row.get("source_heading") or ""),
                str(source_row.get("source_context") or ""),
            )
        )
        patch_terms.append(frozenset(_terms(visible)))
        patch_classes.append(_classes(visible))
    return _PreparedSourceBinding(
        base=base,
        patch_key=_patch_binding_key(ordered_patches),
        patch_identities=identities,
        source_rows=tuple(source_rows),
        source_complete=source_complete,
        current_raw=current_raw,
        patch_tokens=tuple(patch_tokens),
        patch_positions=tuple(patch_positions),
        patch_terms=tuple(patch_terms),
        patch_classes=tuple(patch_classes),
    )


class BoundedSourceBindingMemo:
    """Service-local exact-source memo for selector lexical preparation.

    This cache never stores a selected view or a question-specific answer. A
    lookup key contains the complete Base string and a canonical encoding of
    every Patch field consumed by replay, so ordinary revisions, Rebase, and
    malformed source material cannot alias. Preparation happens outside the
    lock; duplicate concurrent misses are safe and the bounded LRU prevents
    unbounded document retention.
    """

    def __init__(self, *, base_capacity: int = 16, source_capacity: int = 64):
        if (
            isinstance(base_capacity, bool)
            or not isinstance(base_capacity, int)
            or base_capacity <= 0
            or isinstance(source_capacity, bool)
            or not isinstance(source_capacity, int)
            or source_capacity <= 0
        ):
            raise ValueError("source binding memo capacities must be positive integers")
        self._base_capacity = base_capacity
        self._source_capacity = source_capacity
        self._lock = threading.RLock()
        self._bases: OrderedDict[str, _PreparedBaseBinding] = OrderedDict()
        self._sources: OrderedDict[
            tuple[str, str], _PreparedSourceBinding
        ] = OrderedDict()
        self._base_hits = 0
        self._base_misses = 0
        self._source_hits = 0
        self._source_misses = 0
        self._base_evictions = 0
        self._source_evictions = 0
        self._peak_base_entries = 0
        self._peak_source_entries = 0

    @staticmethod
    def _trim(cache: OrderedDict[Any, Any], capacity: int) -> int:
        evictions = 0
        while len(cache) > capacity:
            cache.popitem(last=False)
            evictions += 1
        return evictions

    def prepare(
        self,
        *,
        base_text: str,
        ordered_patches: Sequence[Mapping[str, Any]],
    ) -> _PreparedSourceBinding:
        patch_key = _patch_binding_key(ordered_patches)
        source_key = (base_text, patch_key)
        with self._lock:
            prepared = self._sources.get(source_key)
            if prepared is not None:
                self._source_hits += 1
                self._sources.move_to_end(source_key)
                return prepared
            self._source_misses += 1
            base = self._bases.get(base_text)
            if base is None:
                self._base_misses += 1
            else:
                self._base_hits += 1
                self._bases.move_to_end(base_text)
            identities = _patch_binding_identities(ordered_patches)
            prefix = None
            for (cached_base, _), cached in reversed(self._sources.items()):
                width = len(cached.patch_identities)
                if (
                    cached_base == base_text
                    and 0 < width < len(identities)
                    and identities[:width] == cached.patch_identities
                ):
                    previous_revision = ordered_patches[width - 1].get(
                        "expected_revision",
                        ordered_patches[width - 1].get("revision"),
                    )
                    next_revision = ordered_patches[width].get(
                        "expected_revision", ordered_patches[width].get("revision")
                    )
                    if previous_revision != next_revision:
                        prefix = cached
                        break
        if base is None:
            candidate_base = _prepare_base_binding(base_text)
            with self._lock:
                base = self._bases.get(base_text)
                if base is None:
                    base = candidate_base
                    self._bases[base_text] = base
                    self._base_evictions += self._trim(
                        self._bases, self._base_capacity
                    )
                    self._peak_base_entries = max(
                        self._peak_base_entries, len(self._bases)
                    )
                else:
                    self._bases.move_to_end(base_text)
        candidate = _prepare_source_binding(
            base_text, ordered_patches, prepared_base=base, prefix=prefix
        )
        with self._lock:
            prepared = self._sources.get(source_key)
            if prepared is None:
                prepared = candidate
                self._sources[source_key] = prepared
                self._source_evictions += self._trim(
                    self._sources, self._source_capacity
                )
                self._peak_source_entries = max(
                    self._peak_source_entries, len(self._sources)
                )
            else:
                self._sources.move_to_end(source_key)
            return prepared

    def analyze(
        self,
        *,
        question: str,
        base_text: str,
        ordered_patches: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        prepared = self.prepare(
            base_text=base_text, ordered_patches=ordered_patches
        )
        return _analyze_prepared_question_and_query_binding(
            question=question,
            base_text=base_text,
            ordered_patches=ordered_patches,
            prepared=prepared,
        )

    def status(self) -> dict[str, int | str]:
        with self._lock:
            return {
                "schema": "rockskv.selector-source-binding-memo.v1",
                "base_entries": len(self._bases),
                "source_entries": len(self._sources),
                "base_capacity": self._base_capacity,
                "source_capacity": self._source_capacity,
                "base_hits": self._base_hits,
                "base_misses": self._base_misses,
                "source_hits": self._source_hits,
                "source_misses": self._source_misses,
                "base_evictions": self._base_evictions,
                "source_evictions": self._source_evictions,
                "peak_base_entries": self._peak_base_entries,
                "peak_source_entries": self._peak_source_entries,
            }

    def clear(self) -> None:
        with self._lock:
            self._bases.clear()
            self._sources.clear()


def _phrase_positions(
    tokens: Sequence[str], positions: Mapping[str, Sequence[int]],
    phrase: tuple[str, ...],
) -> list[int]:
    width = len(phrase)
    return [
        index for index in positions.get(phrase[0], ())
        if tuple(tokens[index:index + width]) == phrase
    ]


def analyze_question_source_locator(
    *,
    question: str,
    base_text: str,
    ordered_patches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind a question to Base or edited source without candidate prompts.

    Only an exact 2--4 token question phrase which is unique in the
    authenticated Base or appears in an edited source line is admitted.
    Matching it in an edited line proves that After-only carries a source-bound
    update; otherwise the fact remains Base-only and the selector can fail
    closed to FULL.  Inserted fields may be Patch-only.
    """

    return _analyze_question_source_locator(
        question=question, base_text=base_text,
        source_evidence=_source_bound_patch_evidence(base_text, ordered_patches),
    )


def _analyze_question_source_locator(
    *, question: str, base_text: str,
    source_evidence: tuple[list[dict[str, Any]], bool],
    prepared: _PreparedSourceBinding | None = None,
) -> dict[str, Any]:
    source_rows, source_complete = source_evidence
    question_tokens = [row[0] for row in _locator_tokens(question)]
    base = prepared.base if prepared is not None else _prepare_base_binding(base_text)
    if base.text != base_text:
        raise SelectorContractError("prepared source Base mismatch")
    base_rows = base.rows
    base_tokens = base.tokens
    base_positions = base.positions
    if prepared is None:
        patch_token_sets = [
            tuple(
            row[0]
            for row in _locator_tokens(
                " ".join(
                    (
                        str(source_row.get("source_heading") or ""),
                        str(source_row.get("source_context") or ""),
                        str(source_row.get("removed_utf8") or ""),
                        str(source_row.get("replacement_utf8") or ""),
                    )
                )
            )
            )
            for source_row in source_rows
        ]
        patch_positions = [
            {
                token: tuple(indexes)
                for token, indexes in _token_positions(tokens).items()
            }
            for tokens in patch_token_sets
        ]
    else:
        patch_token_sets = list(prepared.patch_tokens)
        patch_positions = list(prepared.patch_positions)
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for width in (4, 3, 2):
        for index in range(0, len(question_tokens) - width + 1):
            phrase = tuple(question_tokens[index : index + width])
            if phrase in seen:
                continue
            seen.add(phrase)
            informative = [
                token
                for token in phrase
                if token not in _LOCATOR_STOP_WORDS and len(token) >= 2
            ]
            if not informative or not any(
                any(ch.isalpha() for ch in row) for row in phrase
            ):
                continue
            matches = _phrase_positions(base_tokens, base_positions, phrase)
            base_occurrences = len(matches)
            if base_occurrences > 1:
                continue
            patch_indexes = [
                patch_index
                for patch_index, tokens in enumerate(patch_token_sets)
                if _phrase_positions(tokens, patch_positions[patch_index], phrase)
            ]
            if base_occurrences == 1:
                token_index = matches[0]
                start_char = base_rows[token_index][1]
                start_byte: int | None = len(
                    base_text[:start_char].encode("utf-8")
                )
            else:
                start_byte = None
            if start_byte is None and not patch_indexes:
                continue
            if start_byte is None:
                line_start_byte = line_end_byte = None
            else:
                base_raw = base.raw
                line_start_byte = base_raw.rfind(b"\n", 0, start_byte)
                line_start_byte = (
                    0 if line_start_byte < 0 else line_start_byte + 1
                )
                line_end_byte = base_raw.find(b"\n", start_byte)
                line_end_byte = (
                    len(base_raw) if line_end_byte < 0 else line_end_byte
                )
            candidates.append(
                {
                    "phrase": " ".join(phrase),
                    "width": width,
                    "base_occurrences": base_occurrences,
                    "base_start_byte": start_byte,
                    "base_line_start_byte": line_start_byte,
                    "base_line_end_byte": line_end_byte,
                    "base_position_ratio": (
                        None
                        if start_byte is None
                        else start_byte / max(1, len(base.raw))
                    ),
                    "patch_indexes": patch_indexes,
                }
            )

    selected = next((row for row in candidates if row["patch_indexes"]), None)
    if selected is not None:
        status = "PATCH_BOUND_VERIFIED"
    elif any(row["base_occurrences"] == 1 for row in candidates):
        selected = next(row for row in candidates if row["base_occurrences"] == 1)
        status = "UNIQUE_BASE_ONLY_VERIFIED"
    else:
        status = "NO_UNIQUE_SOURCE_LOCATOR"
    if not source_complete:
        status = "SOURCE_REPLAY_UNKNOWN"
    # A lexical match authenticates the source location, not temporal model
    # authority. Keep this independent of Generation and reuse the already
    # replayed evidence: no additional source replay, renderer or tokenizer.
    target_rows = (
        [source_rows[index] for index in selected["patch_indexes"]]
        if selected is not None else []
    )
    replaced_target = bool(
        source_complete and any(
            row["source_position_verified"]
            and bool(row["removed_utf8"])
            and row["removed_utf8"] != row["replacement_utf8"]
            for row in target_rows
        )
    )
    target_state = (
        "UNKNOWN" if not source_complete or selected is None
        else "REPLACED_LOCATED_SOURCE" if replaced_target
        else "INSERTED_SOURCE_TARGET" if target_rows
        else "UNCHANGED_LOCATED_BASE"
    )
    return {
        "schema": "rockskv.question-source-locator.v1",
        "method": "EXACT_UNIQUE_SOURCE_PHRASE",
        "status": status,
        "selected": selected,
        "candidate_count": len(candidates),
        "source_replay_complete": source_complete,
        "current_target": {
            "state": target_state,
            "replacement_patch_indexes": [
                row["index"] for row in target_rows
                if row["removed_utf8"] and row["removed_utf8"] != row["replacement_utf8"]
            ],
            "lexical_association_only": True,
            "model_semantic_authority_proven": False,
        },
        "uses_gold": False,
        "uses_model_output": False,
        "uses_tokenizer": False,
        "renders_candidate_prompt": False,
        "uses_cache_rpc": False,
    }


def analyze_query_binding(
    *,
    question: str,
    base_text: str,
    ordered_patches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Detect a narrow, deterministic stable-field/new-value conflict.

    This is not semantic labelling.  It proves only lexical source binding and
    scalar field classes declared by the question itself.  Ambiguous evidence
    therefore fails closed to FULL instead of inventing an entity name.
    """

    return _analyze_query_binding(
        question=question, base_text=base_text, ordered_patches=ordered_patches,
        source_evidence=_source_bound_patch_evidence(base_text, ordered_patches),
    )


def analyze_question_and_query_binding(
    *, question: str, base_text: str,
    ordered_patches: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Share authenticated replay within ONE immutable request snapshot.

    No external proof injection, cross-request memo, mutable global identity,
    or skipped source validation. Both public standalone APIs remain valid.
    """
    prepared = _prepare_source_binding(base_text, ordered_patches)
    return _analyze_prepared_question_and_query_binding(
        question=question,
        base_text=base_text,
        ordered_patches=ordered_patches,
        prepared=prepared,
    )


def _analyze_prepared_question_and_query_binding(
    *,
    question: str,
    base_text: str,
    ordered_patches: Sequence[Mapping[str, Any]],
    prepared: _PreparedSourceBinding,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if prepared.base.text != base_text:
        raise SelectorContractError("prepared source Base mismatch")
    if prepared.patch_key != _patch_binding_key(ordered_patches):
        raise SelectorContractError("prepared source Patch mismatch")
    evidence = (list(prepared.source_rows), prepared.source_complete)
    return (
        _analyze_question_source_locator(
            question=question,
            base_text=base_text,
            source_evidence=evidence,
            prepared=prepared,
        ),
        _analyze_query_binding(
            question=question, base_text=base_text, ordered_patches=ordered_patches,
            source_evidence=evidence, prepared=prepared,
        ),
    )


def _analyze_query_binding(
    *, question: str, base_text: str,
    ordered_patches: Sequence[Mapping[str, Any]],
    source_evidence: tuple[list[dict[str, Any]], bool],
    prepared: _PreparedSourceBinding | None = None,
) -> dict[str, Any]:
    query_terms = _terms(question)
    query_classes = _classes(question)
    base_terms = prepared.base.terms if prepared is not None else _terms(base_text)
    base_binding = sorted(query_terms & base_terms)
    source_rows, source_complete = source_evidence
    patch_rows: list[dict[str, Any]] = []
    patch_binding: set[str] = set()
    competing_classes: set[str] = set()
    has_delete = False
    for index, patch in enumerate(ordered_patches):
        source_row = source_rows[index]
        removed = str(source_row["removed_utf8"])
        replacement = str(source_row["replacement_utf8"])
        # Never trust caller-supplied structural labels. The only structural
        # identity admitted here is derived from replayed source bytes.
        context = " ".join(
            (
                str(source_row["source_heading"] or ""),
                str(source_row["source_context"] or ""),
            )
        )
        visible = " ".join((removed, replacement, context))
        visible_terms = (
            prepared.patch_terms[index]
            if prepared is not None
            else _terms(visible)
        )
        overlap = sorted(query_terms & visible_terms)
        patch_binding.update(overlap)
        classes = set(
            prepared.patch_classes[index]
            if prepared is not None
            else _classes(visible)
        )
        competing_classes.update(classes & set(query_classes))
        kind = str(source_row["kind"])
        has_delete = has_delete or kind == "delete" or (
            bool(removed) and not replacement
        )
        patch_rows.append(
            {
                "index": index,
                "revision": patch.get("revision"),
                "query_binding_terms": overlap,
                "field_classes": sorted(classes),
                "kind": kind or "UNKNOWN",
                "source_heading": source_row["source_heading"],
                "source_position_verified": source_row["source_position_verified"],
            }
        )

    # Two exact informative terms are required before claiming a stable Base
    # binding.  A newer value of the field class is a conflict only when the
    # patch itself does not bind the same pair; this captures the Roblox
    # Privacy-Manager/DPO case without hard-coding either entity or answer.
    base_only_binding = len(base_binding) >= 2 and len(patch_binding) < 2
    repeated_field_conflict = bool(
        ordered_patches
        and base_only_binding
        and query_classes
        and competing_classes
    )
    reasons: list[str] = []
    if has_delete:
        reasons.append("DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW")
    if repeated_field_conflict:
        reasons.append("STABLE_BASE_BINDING_WITH_NEWER_COMPETING_FIELD_CLASS")
    if ordered_patches and not source_complete:
        reasons.append("SOURCE_BOUND_PATCH_IDENTITY_UNKNOWN")
    return {
        "schema": "rockskv.request-field-binding.v1",
        "method": "DETERMINISTIC_LEXICAL_SOURCE_BINDING",
        "query_terms": sorted(query_terms),
        "query_field_classes": list(query_classes),
        "base_binding_terms": base_binding,
        "patch_binding_terms": sorted(patch_binding),
        "base_only_binding_proven": base_only_binding,
        "competing_field_classes": sorted(competing_classes),
        "repeated_field_conflict": repeated_field_conflict,
        "delete_history": has_delete,
        "source_binding_status": "VERIFIED" if source_complete else "UNKNOWN",
        "risk_reasons": reasons,
        "patch_evidence": patch_rows,
        "uses_gold": False,
        "uses_model_output": False,
    }


def qualify_unchanged_base_binding(
    binding: Mapping[str, Any],
    *,
    effective_spans: Sequence[Mapping[str, Any]],
    folded_summary: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Clear only a field-class conflict proven outside the located Base line."""

    result = dict(binding)
    result["unchanged_base_locator_verified"] = False
    if result.get("repeated_field_conflict") is not True:
        return result
    locator = result.get("source_locator")
    selected = locator.get("selected") if isinstance(locator, Mapping) else None
    if (
        not isinstance(selected, Mapping)
        or locator.get("status") != "UNIQUE_BASE_ONLY_VERIFIED"
        or not isinstance(folded_summary, Mapping)
        or folded_summary.get("whole_base_range") is True
        or folded_summary.get("unresolved_anchor_count") not in {0, None}
    ):
        return result
    line_start = selected.get("base_line_start_byte")
    line_end = selected.get("base_line_end_byte")
    if (
        isinstance(line_start, bool)
        or not isinstance(line_start, int)
        or isinstance(line_end, bool)
        or not isinstance(line_end, int)
        or not 0 <= line_start <= line_end
        or not effective_spans
    ):
        return result
    verified_spans: list[tuple[int, int]] = []
    for index, span in enumerate(effective_spans):
        start = span.get("base_start_byte")
        end = span.get("base_end_byte")
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or not 0 <= start <= end
        ):
            result["unchanged_base_locator_reason"] = (
                f"EFFECTIVE_SPAN_{index}_RANGE_UNKNOWN"
            )
            return result
        verified_spans.append((start, end))
    overlaps = any(start < line_end and end > line_start for start, end in verified_spans)
    if overlaps:
        result["unchanged_base_locator_reason"] = (
            "EFFECTIVE_SPAN_INTERSECTS_LOCATED_BASE_LINE"
        )
        return result
    reasons = list(result.get("risk_reasons") or ())
    conflict = "STABLE_BASE_BINDING_WITH_NEWER_COMPETING_FIELD_CLASS"
    if reasons.count(conflict) != 1:
        return result
    reasons.remove(conflict)
    result["risk_reasons"] = reasons
    result["repeated_field_conflict"] = False
    result["unchanged_base_locator_verified"] = True
    result["unchanged_base_locator_reason"] = (
        "NATIVE_EFFECTIVE_INTERVALS_DISJOINT_FROM_UNIQUE_BASE_LINE"
    )
    result["unchanged_base_line"] = {
        "start_byte": line_start,
        "end_byte": line_end,
    }
    return result


def qualify_unrelated_delete_history(
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Clear a document-wide delete veto for a proven non-delete target.

    After-only still carries the complete ordered delete record.  A delete in
    an unrelated region must not make every later, exactly located replacement
    question in the document use a current-effective view.  The relaxation is
    deliberately request-local: every patch selected by the authenticated
    source locator must exist in the replayed evidence, have a verified source
    position, and be non-delete.  Questions bound to the deleted region, an
    ambiguous locator, or incomplete replay retain the original veto.
    """

    result = dict(binding)
    result["unrelated_delete_history_verified"] = False
    delete_risk = "DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"
    reasons = list(result.get("risk_reasons") or ())
    if delete_risk not in reasons:
        return result
    locator = result.get("source_locator")
    selected = locator.get("selected") if isinstance(locator, Mapping) else None
    indexes = selected.get("patch_indexes") if isinstance(selected, Mapping) else None
    evidence = result.get("patch_evidence")
    if (
        not isinstance(locator, Mapping)
        or locator.get("status") != "PATCH_BOUND_VERIFIED"
        or not isinstance(indexes, list)
        or not indexes
        or any(isinstance(index, bool) or not isinstance(index, int) for index in indexes)
        or not isinstance(evidence, list)
    ):
        return result
    rows = {
        row.get("index"): row
        for row in evidence
        if isinstance(row, Mapping)
        and isinstance(row.get("index"), int)
        and not isinstance(row.get("index"), bool)
    }
    selected_rows = [rows.get(index) for index in indexes]
    if any(
        not isinstance(row, Mapping)
        or row.get("source_position_verified") is not True
        or str(row.get("kind", "")).casefold() == "delete"
        for row in selected_rows
    ):
        return result
    reasons.remove(delete_risk)
    result["risk_reasons"] = reasons
    result["unrelated_delete_history_verified"] = True
    result["unrelated_delete_history_reason"] = (
        "QUESTION_LOCATOR_BINDS_ONLY_VERIFIED_NON_DELETE_PATCHES"
    )
    result["question_bound_patch_indexes"] = list(indexes)
    return result


def plan_preview_candidates(
    *,
    binding: Mapping[str, Any],
    patch_count: int,
    folded_supported: bool,
    folded_effective_update_count: int | None,
) -> dict[str, Any]:
    """Cheap stage-one candidate screening before tokenizer work."""

    risks = binding.get("risk_reasons")
    if not isinstance(risks, list) or any(not isinstance(row, str) for row in risks):
        raise SelectorContractError("binding risk_reasons are malformed")
    if isinstance(patch_count, bool) or not isinstance(patch_count, int) or patch_count < 0:
        raise SelectorContractError("patch_count must be non-negative")
    include: list[RequestView]
    reasons: dict[str, str] = {}
    if risks:
        include = [RequestView.FULL_LATEST]
        reasons[RequestView.FULL_LATEST.value] = "QUALITY_RISK_FAIL_CLOSED"
    elif patch_count == 0:
        include = [RequestView.FULL_LATEST]
        reasons[RequestView.FULL_LATEST.value] = "NO_PATCH_HISTORY_FULL_ONLY"
    else:
        # ORDERED remains the quality-qualified primary path whenever the
        # deterministic binding gate is clean.  FULL token length does not
        # compete with its legal stable prefix, so preparing FULL eagerly can
        # never change this branch's decision.  Defer it until every stable-
        # Base candidate is proven over context.  This removes a complete
        # render/template/tokenizer pass without weakening the FULL fail-safe.
        include = [RequestView.ORDERED_AFTER_ONLY]
        reasons[RequestView.ORDERED_AFTER_ONLY.value] = "PRIMARY_STABLE_BASE_CANDIDATE"
        if (
            folded_supported
            and folded_effective_update_count is not None
            and folded_effective_update_count < patch_count
        ):
            include.append(RequestView.FOLDED_UPDATES_V2)
            reasons[RequestView.FOLDED_UPDATES_V2.value] = (
                "VERIFIED_HISTORY_COMPRESSION_OPPORTUNITY"
            )
    return {
        "schema": "rockskv.selector-screening.v2",
        "stage": "CHEAP_NATIVE_BUNDLE_SCREENING",
        "included": [view.value for view in include],
        "reasons": reasons,
        "folded_overflow_probe_deferred": (
            folded_supported and RequestView.FOLDED_UPDATES_V2 not in include
        ),
        "full_fallback_probe_deferred": (
            patch_count > 0 and not risks and RequestView.FULL_LATEST not in include
        ),
    }


def select_request_view_cheap(
    *,
    binding: Mapping[str, Any],
    base_bytes: int,
    latest_bytes: int,
    patch_count: int,
    ordered_model_visible_bytes: int,
    folded_supported: bool,
    folded_summary: Mapping[str, Any] | None,
    effective_spans: Sequence[Mapping[str, Any]],
    allow_folded_delete_recovery: bool = False,
    heuristics=None,
) -> dict[str, Any]:
    """Choose a view from native geometry without preparing candidate prompts.

    This is deliberately a bounded engineering heuristic, not a tokenizer LCP
    oracle or a cache-residency predictor.  Every input is already present in
    the protected native projection bundle.  The selected view receives the
    runtime's one normal render/tokenize pass; unselected views receive none.
    """

    from .policy_config import SelectorHeuristics
    if heuristics is None:
        heuristics = SelectorHeuristics()
    if type(heuristics) is not SelectorHeuristics:
        raise SelectorContractError("heuristics must be validated SelectorHeuristics")
    started = time.perf_counter_ns()
    integers = {
        "base_bytes": base_bytes,
        "latest_bytes": latest_bytes,
        "patch_count": patch_count,
        "ordered_model_visible_bytes": ordered_model_visible_bytes,
    }
    for name, value in integers.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SelectorContractError(f"{name} must be a non-negative integer")
    risks = binding.get("risk_reasons")
    if not isinstance(risks, list) or any(not isinstance(row, str) for row in risks):
        raise SelectorContractError("binding risk_reasons are malformed")
    if not isinstance(folded_supported, bool):
        raise SelectorContractError("folded_supported must be boolean")
    if not isinstance(allow_folded_delete_recovery, bool):
        raise SelectorContractError(
            "allow_folded_delete_recovery must be boolean"
        )

    starts: list[int] = []
    for index, span in enumerate(effective_spans):
        raw = span.get("base_start_byte")
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise SelectorContractError(
                f"effective_spans[{index}].base_start_byte is invalid"
            )
        starts.append(raw)
    first_change = min(starts) if starts else None
    first_change_ratio = (
        None if first_change is None else first_change / max(1, base_bytes)
    )
    bucket = (
        "NO_EFFECTIVE_CHANGE"
        if first_change_ratio is None
        else "EARLY"
        if first_change_ratio < heuristics.early_position_fraction
        else "MIDDLE"
        if first_change_ratio < heuristics.middle_position_fraction
        else "LATE"
    )

    summary = dict(folded_summary or {})

    def metric(name: str, default: int = 0) -> int:
        value = summary.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SelectorContractError(f"folded summary {name} is invalid")
        return value

    history_bytes = metric("historical_mutation_bytes")
    effective_bytes = metric("effective_change_bytes")
    redundancy_bytes = max(0, history_bytes - effective_bytes)
    redundancy_ratio = redundancy_bytes / history_bytes if history_bytes else 0.0
    effective_count = metric("effective_update_count")
    overwrite_depth = metric("max_overwrite_depth")
    anchor_bytes = metric("anchor_bytes")
    current_bytes = metric("effective_current_bytes")
    # This is a byte estimate, not tokenization.  The small per-span allowance
    # accounts for fixed authority labels in the model renderer and is exposed
    # so experiments cannot mistake it for an observed token count.
    folded_model_visible_bytes_estimate = (
        current_bytes + anchor_bytes + effective_count * heuristics.per_span_estimate_bytes
    )
    effective_change_ratio = effective_bytes / max(1, base_bytes)
    # Native's interval oracle collapses all superseded changes into the
    # effective span set.  This count ratio is a deterministic overlap proxy,
    # not a semantic similarity score or a token-length observation.
    overlap_ratio = max(0.0, 1.0 - (effective_count / max(1, patch_count)))
    folded_clean = bool(
        folded_supported
        and effective_count > 0
        and metric("paragraph_expansion_count") == 0
        and metric("unresolved_anchor_count") == 0
        and summary.get("whole_base_range") is not True
    )
    repeated_cover = bool(
        folded_clean
        and patch_count >= 2
        and overwrite_depth >= 2
        and overlap_ratio >= heuristics.overlap_fraction
        and redundancy_ratio >= heuristics.redundancy_fraction
        and folded_model_visible_bytes_estimate < ordered_model_visible_bytes
    )
    # Production AUTO continues to fail closed on delete-bearing history.  A
    # research run may opt into the current-effective Folded view only when
    # Native has proved its interval oracle, the question is bound to an
    # edited source region, and *no other* quality risk is present.  This is
    # not an ORDERED relaxation: the model receives the verified current
    # effective update and the stable Base, never the ambiguous delete log.
    folded_delete_recovery_eligible = bool(
        allow_folded_delete_recovery
        and set(risks) == {"DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"}
        and binding.get("has_delete") is True
        and isinstance(binding.get("source_locator"), Mapping)
        and binding["source_locator"].get("status") == "PATCH_BOUND_VERIFIED"
        and folded_clean
    )

    if folded_delete_recovery_eligible:
        selected = RequestView.FOLDED_UPDATES_V2
        reason = "QUALIFIED_CURRENT_EFFECTIVE_DELETE_RECOVERY"
    elif risks:
        selected = RequestView.FULL_LATEST
        reason = "QUALITY_RISK_FAIL_CLOSED"
    elif patch_count == 0 or not starts:
        selected = RequestView.FULL_LATEST
        reason = "NO_EFFECTIVE_CHANGE"
    elif repeated_cover:
        selected = RequestView.FOLDED_UPDATES_V2
        reason = "VERIFIED_REPEAT_COVERAGE_COMPRESSION"
    elif bucket == "EARLY" and metric("history_replacement_bytes") <= max(
        heuristics.early_replacement_floor_bytes, base_bytes // heuristics.early_base_divisor
    ):
        selected = RequestView.ORDERED_AFTER_ONLY
        reason = "EARLY_SMALL_CHANGE_PRESERVES_STABLE_BASE"
    elif bucket == "MIDDLE" and metric("history_replacement_bytes") <= max(
        heuristics.middle_replacement_floor_bytes, base_bytes // heuristics.middle_base_divisor
    ):
        selected = RequestView.ORDERED_AFTER_ONLY
        reason = "MIDDLE_BOUNDED_CHANGE_PRESERVES_STABLE_BASE"
    elif (
        isinstance(binding.get("source_locator"), Mapping)
        and binding["source_locator"].get("status") == "PATCH_BOUND_VERIFIED"
    ):
        # A verified question-to-Patch binding is stronger quality evidence
        # than the document-wide mutation-volume heuristic.  Keep the actual
        # per-Revision After-only history visible for this request even when
        # many unrelated regions have changed.  Repeated-cover Folded remains
        # preferred above, and every risk/delete/base-only case already fails
        # closed before reaching this branch.
        selected = RequestView.ORDERED_AFTER_ONLY
        reason = "VERIFIED_PATCH_BOUND_AFTER_ONLY"
    else:
        selected = RequestView.FULL_LATEST
        reason = "LATE_OR_LARGE_CHANGE_FULL_CONSERVATIVE"

    return {
        "schema": "rockskv.cheap-geometry-view-selector.v1",
        "decision_axis": "REQUEST_REPRESENTATION_ONLY",
        "mode": "AUTO_CHEAP_GEOMETRY",
        "research_opt_in": {
            "allow_folded_delete_recovery": allow_folded_delete_recovery,
            "folded_delete_recovery_eligible": folded_delete_recovery_eligible,
            "production_default_unchanged": True,
        },
        "selected_view": selected.value,
        "selection_reason": reason,
        "binding": dict(binding),
        "features": {
            "base_bytes": base_bytes,
            "latest_bytes": latest_bytes,
            "patch_count": patch_count,
            "first_effective_change_byte": first_change,
            "first_effective_change_ratio": first_change_ratio,
            "first_effective_change_bucket": bucket,
            "history_mutation_bytes": history_bytes,
            "effective_change_bytes": effective_bytes,
            "effective_change_ratio": effective_change_ratio,
            "historical_redundancy_bytes": redundancy_bytes,
            "historical_redundancy_ratio": redundancy_ratio,
            "effective_span_count": effective_count,
            "max_overwrite_depth": overwrite_depth,
            "overlap_ratio": overlap_ratio,
            "ordered_model_visible_bytes": ordered_model_visible_bytes,
            "folded_model_visible_bytes_estimate": (
                folded_model_visible_bytes_estimate if folded_supported else None
            ),
            "folded_oracle_supported": folded_supported,
            "folded_clean_interval_map": folded_clean,
        },
        "candidate_tokenization_calls": 0,
        "candidate_prompt_preview_calls": 0,
        "extra_cache_status_rpc_calls": 0,
        "selector_cpu_ns": time.perf_counter_ns() - started,
        "uses_gold": False,
        "uses_model_output": False,
        "uses_future_events": False,
        "uses_post_request_accepted_tokens": False,
        "uses_live_cache_residency": False,
        "mutates_generation": False,
        "maintenance_action": None,
    }


def _current_effective_locator(
    binding: Mapping[str, Any], effective_spans: Sequence[Mapping[str, Any]],
    *, base_text: str | None = None,
) -> dict[str, Any]:
    """Narrow source-structure eligibility, NOT a model-quality guarantee.

    Only called on Native-oracle qualified interval maps. A unique exact
    question locator must be present in one current, nonempty effective region
    and its verified bounded anchors. No Gold or generated answer is read.
    """
    locator = binding.get("source_locator") or {}
    selected = locator.get("selected") or {}
    phrase = tuple(row[0] for row in _locator_tokens(str(selected.get("phrase", ""))))
    matches: list[int] = []
    if locator.get("status") == "PATCH_BOUND_VERIFIED" and 2 <= len(phrase) <= 4:
        for index, span in enumerate(effective_spans):
            if span.get("anchor_unique") is not True:
                continue
            try:
                chunks = [base64.b64decode(span[key], validate=True).decode("utf-8")
                          for key in ("context_before_base64", "current_base64", "context_after_base64")]
            except (KeyError, TypeError, ValueError, binascii.Error, UnicodeDecodeError):
                continue
            if not chunks[1].strip():
                continue
            tokens = [row[0] for row in _locator_tokens("".join(chunks))]
            if len(_phrase_positions(tokens, _token_positions(tokens), phrase)) == 1:
                matches.append(index)
            elif base_text is not None and _adjacent_heading_span(base_text, selected, span, phrase):
                matches.append(index)
    return dict(status="UNIQUE_CURRENT_EFFECTIVE_REGION" if len(matches) == 1 else "NOT_QUALIFIED",
                effective_span_indexes=matches, locator_phrase=" ".join(phrase),
                model_semantic_authority_proven=False, uses_gold=False)


def _adjacent_heading_span(base_text, selected, span, phrase) -> bool:
    """A unique source heading immediately owns one paragraph, not a section.

    Native interval trimming may omit an unchanged heading from its bounded
    anchors. Accept only its immediately following single paragraph, with
    exact Base preimage, not a nearby offset or a matching identifier alone.
    """
    if selected.get("base_occurrences") != 1:
        return False
    lo, hi = selected.get("base_line_start_byte"), selected.get("base_line_end_byte")
    start, end = span.get("base_start_byte"), span.get("base_end_byte")
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (lo, hi, start, end)):
        return False
    raw = base_text.encode("utf-8")
    if not (0 <= lo < hi < start <= end <= len(raw)):
        return False
    try:
        heading = raw[lo:hi].decode("utf-8")
        expected = base64.b64decode(span["expected_base_base64"], validate=True)
    except (UnicodeDecodeError, KeyError, TypeError, ValueError, binascii.Error):
        return False
    if raw[start:end] != expected or not re.match(r"^#{1,6}\s+\S", heading):
        return False
    tokens = [row[0] for row in _locator_tokens(heading)]
    if len(_phrase_positions(tokens, _token_positions(tokens), phrase)) != 1:
        return False
    body_start = hi + 1
    while body_start < len(raw) and raw[body_start:body_start+1] in {b"\n", b"\r"}:
        body_start += 1
    boundary = re.search(rb"\r?\n[ \t]*\r?\n", raw[body_start:])
    paragraph_end = body_start + boundary.start() if boundary else len(raw)
    body = raw[body_start:paragraph_end]
    return body_start <= start <= end <= paragraph_end and re.search(rb"(?m)^#{1,6}\s", body) is None


def select_request_view_cache_aware(
    *,
    binding: Mapping[str, Any],
    base_bytes: int,
    latest_bytes: int,
    patch_count: int,
    ordered_model_visible_bytes: int,
    folded_supported: bool,
    folded_summary: Mapping[str, Any] | None,
    effective_spans: Sequence[Mapping[str, Any]],
    source_revision: int,
    source_generation: int,
    recent_observation: Mapping[str, Any] | None = None,
    cost_calibration: Mapping[str, Any] | None = None,
    allow_folded_delete_recovery: bool = True,
    base_text: str | None = None,
    heuristics=None,
) -> dict[str, Any]:
    """Quality-gate views, then choose a bounded predicted service cost.

    The online path uses Native geometry plus at most one bounded, past-only
    observation.  It never renders or tokenizes an unselected candidate.  When
    no measured calibration is supplied, it retains the existing geometry
    decision and labels the cost state UNKNOWN instead of inventing a price.
    """

    started = time.perf_counter_ns()
    if (
        isinstance(source_revision, bool)
        or not isinstance(source_revision, int)
        or source_revision < 1
        or isinstance(source_generation, bool)
        or not isinstance(source_generation, int)
        or source_generation < 1
    ):
        raise SelectorContractError("source revision/generation must be positive")
    geometry = select_request_view_cheap(
        binding=binding,
        base_bytes=base_bytes,
        latest_bytes=latest_bytes,
        patch_count=patch_count,
        ordered_model_visible_bytes=ordered_model_visible_bytes,
        folded_supported=folded_supported,
        folded_summary=folded_summary,
        effective_spans=effective_spans,
        allow_folded_delete_recovery=allow_folded_delete_recovery,
        heuristics=heuristics,
    )
    features = geometry["features"]
    risks = frozenset(binding.get("risk_reasons") or ())
    folded_delete = bool(
        risks == {"DELETE_HISTORY_REQUIRES_CURRENT_STATE_VIEW"}
        and geometry["research_opt_in"]["folded_delete_recovery_eligible"]
    )
    has_effective_change = (
        patch_count > 0
        and features["first_effective_change_byte"] is not None
    )
    if cost_calibration is not None and not isinstance(cost_calibration, Mapping):
        raise SelectorContractError("cost calibration must be a mapping")
    quality_contract = (
        cost_calibration.get("ordered_quality_contract", "LEGACY_V40")
        if cost_calibration is not None else "LEGACY_V40"
    )
    if quality_contract not in {"LEGACY_V40", "SOURCE_REPLACEMENT_V1", "CURRENT_EFFECTIVE_SOURCE_V2", "CURRENT_EFFECTIVE_SOURCE_V3"}:
        raise SelectorContractError("unknown ORDERED quality contract")
    current_effective = (
        _current_effective_locator(binding, effective_spans,
            base_text=base_text if quality_contract == "CURRENT_EFFECTIVE_SOURCE_V3" else None)
        if quality_contract in {"CURRENT_EFFECTIVE_SOURCE_V2", "CURRENT_EFFECTIVE_SOURCE_V3"}
        and features["folded_clean_interval_map"] and not risks
        else {"status": "NOT_ENABLED_OR_NOT_CLEAN"}
    )
    # A verified interval oracle proves byte reconstruction, but it does not
    # by itself prove that a compressed current-effective rendering is the
    # safest model input for an arbitrary set of unrelated edits.  Folded is
    # structurally eligible by default for repeated coverage or verified
    # current-effective delete recovery. The explicit V2 research contract
    # additionally admits a unique authenticated current-region locator; it
    # is not a model-quality guarantee and keeps the temporal ORDERED veto.
    folded_structure_qualified = bool(
        folded_delete
        or geometry.get("selection_reason")
        == "VERIFIED_REPEAT_COVERAGE_COMPRESSION"
        or current_effective["status"] == "UNIQUE_CURRENT_EFFECTIVE_REGION"
    )
    legal = {
        RequestView.FULL_LATEST: True,
        RequestView.ORDERED_AFTER_ONLY: has_effective_change and not risks,
        RequestView.FOLDED_UPDATES_V2: bool(
            features["folded_clean_interval_map"]
            and features["effective_span_count"] > 0
            and folded_structure_qualified
            and (not risks or folded_delete)
        ),
    }
    locator = binding.get("source_locator") or {}
    target = locator.get("current_target") or {}
    repeated_current_effective = bool(
        geometry.get("selection_reason") == "VERIFIED_REPEAT_COVERAGE_COMPRESSION"
        and legal[RequestView.FOLDED_UPDATES_V2]
    )
    ordered_temporal_veto = bool(
        quality_contract in {"SOURCE_REPLACEMENT_V1", "CURRENT_EFFECTIVE_SOURCE_V2", "CURRENT_EFFECTIVE_SOURCE_V3"}
        and has_effective_change
        and (
            target.get("state", "UNKNOWN") in {"REPLACED_LOCATED_SOURCE", "UNKNOWN"}
            or repeated_current_effective
        )
    )
    if ordered_temporal_veto:
        # Hard admissibility, not a price penalty: hysteresis and a favorable
        # prefix estimate cannot resurrect an unsafe ORDERED incumbent.
        legal[RequestView.ORDERED_AFTER_ONLY] = False
    legal_reasons = {
        RequestView.FULL_LATEST.value: "AUTHORITATIVE_LATEST_BYTES",
        RequestView.ORDERED_AFTER_ONLY.value: (
            "CURRENT_TARGET_REPLACEMENT_OR_REPEAT_COVERAGE_REQUIRES_CURRENT_VIEW"
            if ordered_temporal_veto else
            "AUTHENTICATED_STABLE_BASE_AND_ORDERED_HISTORY"
            if legal[RequestView.ORDERED_AFTER_ONLY]
            else "QUALITY_OR_EMPTY_HISTORY_GATE"
        ),
        RequestView.FOLDED_UPDATES_V2.value: (
            (
                "VERIFIED_CURRENT_EFFECTIVE_DELETE_RECOVERY"
                if folded_delete
                else "UNIQUE_CURRENT_EFFECTIVE_SOURCE_REGION"
                if current_effective["status"] == "UNIQUE_CURRENT_EFFECTIVE_REGION"
                else "VERIFIED_REPEAT_COVERAGE_COMPRESSION"
            )
            if legal[RequestView.FOLDED_UPDATES_V2]
            else "QUALITY_OR_FOLDED_STRUCTURE_GATE"
        ),
    }
    selected = RequestView(geometry["selected_view"])
    if not legal[selected]:
        selected = RequestView.FULL_LATEST
    stage2: dict[str, Any] = {
        "status": "UNCALIBRATED_GEOMETRY_FALLBACK",
        "estimated": True,
        "cache_state": "UNKNOWN",
        "candidate_costs_ms": {},
        "hysteresis": None,
    }

    if cost_calibration is not None:
        if not isinstance(cost_calibration, Mapping):
            raise SelectorContractError("cost_calibration must be a mapping")

        def number(name: str, *, positive: bool = False) -> float:
            value = cost_calibration.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
                or positive
                and value <= 0
            ):
                raise SelectorContractError(f"invalid cache-aware calibration {name}")
            return float(value)

        tokens_per_byte = number("tokens_per_byte", positive=True)
        intercept = number("prompt_token_intercept")
        prefill_ms_per_token = number("prefill_ms_per_token", positive=True)
        decode_ms = number("decode_ms")
        other_ms = number("other_ms")
        switch_penalty_ms = number("switch_penalty_ms")
        absolute_guard = number("hysteresis_abs_ms")
        relative_guard = number("hysteresis_relative")
        if relative_guard > 1:
            raise SelectorContractError("hysteresis_relative must be at most one")
        capacity = cost_calibration.get("apc_capacity_tokens")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise SelectorContractError("invalid cache-aware APC capacity")
        short_window = cost_calibration.get("short_window_requests")
        if (
            isinstance(short_window, bool)
            or not isinstance(short_window, int)
            or not 1 <= short_window <= 16
        ):
            raise SelectorContractError(
                "short_window_requests must be an integer in [1, 16]"
            )
        prepare = cost_calibration.get("prepare_ms_by_view")
        if not isinstance(prepare, Mapping):
            raise SelectorContractError("prepare_ms_by_view calibration is required")
        prepare_ms: dict[RequestView, float] = {}
        for view in RequestView:
            value = prepare.get(view.value)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise SelectorContractError(
                    f"invalid prepare price for {view.value}"
                )
            prepare_ms[view] = float(value)
        common_stable_prefix = (
            cost_calibration.get("stable_view_common_prefix_verified") is True
        )
        folded_bytes = features["folded_model_visible_bytes_estimate"]
        visible_bytes = {
            RequestView.FULL_LATEST: latest_bytes,
            RequestView.ORDERED_AFTER_ONLY: base_bytes
            + ordered_model_visible_bytes,
            RequestView.FOLDED_UPDATES_V2: (
                base_bytes + int(folded_bytes or 0)
            ),
        }
        observation = dict(recent_observation or {})
        last_view_raw = observation.get("selected_view")
        try:
            last_view = (
                RequestView(str(last_view_raw))
                if last_view_raw is not None
                else None
            )
        except ValueError as exc:
            raise SelectorContractError("invalid recent selected view") from exc
        last_revision = observation.get("revision")
        last_generation = observation.get("generation")
        last_prompt = observation.get("prompt_tokens")
        completed = observation.get("completed_requests", 0)
        cache_state = str(observation.get("cache_state", "UNKNOWN"))
        if last_view is not None and (
            isinstance(last_revision, bool)
            or not isinstance(last_revision, int)
            or last_revision < 1
            or isinstance(last_generation, bool)
            or not isinstance(last_generation, int)
            or last_generation < 1
            or isinstance(last_prompt, bool)
            or not isinstance(last_prompt, int)
            or last_prompt <= 0
            or isinstance(completed, bool)
            or not isinstance(completed, int)
            or completed < 1
        ):
            raise SelectorContractError("recent selector observation is incomplete")
        hot = bool(
            last_view is not None
            and cache_state in {"HOT_OBSERVED", "HOT_ESTIMATED"}
            and last_generation == source_generation
        )
        rows: dict[RequestView, dict[str, Any]] = {}
        for view in RequestView:
            if not legal[view]:
                continue
            prompt_tokens = max(
                1, int(round(intercept + tokens_per_byte * visible_bytes[view]))
            )
            reusable = 0
            reuse_reason = "CACHE_UNKNOWN_OR_COLD"
            if hot and last_view is not None:
                if view is last_view and last_revision == source_revision:
                    reusable = min(prompt_tokens, int(last_prompt))
                    reuse_reason = "SAME_VIEW_SAME_REVISION_OBSERVED_HOT"
                elif (
                    view in {
                        RequestView.ORDERED_AFTER_ONLY,
                        RequestView.FOLDED_UPDATES_V2,
                    }
                    and last_view
                    in {
                        RequestView.ORDERED_AFTER_ONLY,
                        RequestView.FOLDED_UPDATES_V2,
                    }
                    and common_stable_prefix
                ):
                    reusable = int(round(tokens_per_byte * base_bytes))
                    reuse_reason = "VERIFIED_STABLE_BASE_COMMON_PREFIX"
                elif (
                    view is RequestView.FULL_LATEST
                    and last_view is RequestView.FULL_LATEST
                    and features["first_effective_change_byte"] is not None
                ):
                    reusable = int(
                        round(
                            tokens_per_byte
                            * int(features["first_effective_change_byte"])
                        )
                    )
                    reuse_reason = "FULL_PREFIX_BEFORE_FIRST_EFFECTIVE_CHANGE"
            reusable = max(0, min(prompt_tokens, capacity, reusable))
            remaining = prompt_tokens - reusable
            switching = last_view is not None and view is not last_view
            if view is RequestView.FULL_LATEST:
                future_remaining = max(
                    0,
                    int(
                        round(
                            tokens_per_byte
                            * (
                                latest_bytes
                                - int(
                                    features[
                                        "first_effective_change_byte"
                                    ]
                                    or 0
                                )
                            )
                        )
                    ),
                )
            elif view is RequestView.ORDERED_AFTER_ONLY:
                future_remaining = max(
                    1,
                    int(
                        round(
                            tokens_per_byte
                            * ordered_model_visible_bytes
                        )
                    ),
                )
            else:
                future_remaining = max(
                    1,
                    int(round(tokens_per_byte * int(folded_bytes or 0))),
                )
            horizon_remaining = remaining + (
                short_window - 1
            ) * future_remaining
            components = {
                "prepare": prepare_ms[view] * short_window,
                "restore": 0.0,
                "remaining_prefill": (
                    horizon_remaining * prefill_ms_per_token
                ),
                "decode": decode_ms * short_window,
                "other": other_ms * short_window
                + (switch_penalty_ms if switching else 0.0),
            }
            rows[view] = {
                "legal": True,
                "prompt_tokens_estimated": prompt_tokens,
                "reusable_prefix_tokens_estimated": reusable,
                "remaining_prefill_tokens_estimated": remaining,
                "future_remaining_prefill_tokens_per_request_estimated": (
                    future_remaining
                ),
                "short_window_requests": short_window,
                "short_window_remaining_prefill_tokens_estimated": (
                    horizon_remaining
                ),
                "reuse_reason": reuse_reason,
                "switching": switching,
                "components_ms": components,
                "total_ms": sum(components.values()),
            }
        best = min(rows, key=lambda view: rows[view]["total_ms"])
        incumbent = last_view if last_view in rows else None
        hysteresis: dict[str, Any] | None = None
        if incumbent is not None and best is not incumbent:
            improvement = rows[incumbent]["total_ms"] - rows[best]["total_ms"]
            threshold = max(
                absolute_guard,
                relative_guard * rows[incumbent]["total_ms"],
            )
            retained = improvement <= threshold
            hysteresis = {
                "incumbent": incumbent.value,
                "candidate": best.value,
                "predicted_improvement_ms": improvement,
                "threshold_ms": threshold,
                "retained_incumbent": retained,
            }
            if retained:
                best = incumbent
        selected = best
        stage2 = {
            "status": "MEASURED_LINEAR_COST_ESTIMATE",
            "estimated": True,
            "cache_state": cache_state,
            "candidate_costs_ms": {
                view.value: row for view, row in rows.items()
            },
            "hysteresis": hysteresis,
            "calibration_id": cost_calibration.get("calibration_id"),
            "apc_capacity_tokens": capacity,
            "uses_live_cache_rpc": False,
            "uses_completed_requests_only": True,
        }

    if selected is RequestView.FULL_LATEST and patch_count == 0:
        reason = "NO_EFFECTIVE_CHANGE_FULL"
    elif stage2["status"] == "MEASURED_LINEAR_COST_ESTIMATE":
        reason = "LOWEST_PREDICTED_SERVICE_COST_ABOVE_GUARD"
    else:
        reason = geometry["selection_reason"]
    return {
        "schema": "rockskv.cache-aware-view-selector.v1",
        "decision_axis": "REQUEST_REPRESENTATION_ONLY",
        "mode": "AUTO_CACHE_AWARE_RESEARCH",
        "selected_view": selected.value,
        "selection_reason": reason,
        "quality_gate": {
            "ordered_quality_contract": quality_contract,
            "ordered_temporal_veto": ordered_temporal_veto,
            "current_target_state": target.get("state", "UNKNOWN"),
            "legal_candidates": [
                view.value for view in RequestView if legal[view]
            ],
            "candidate_reasons": legal_reasons,
            "risk_reasons": list(risks),
            "folded_delete_recovery_eligible": folded_delete,
            "folded_structure_qualified": folded_structure_qualified,
            "current_effective_source_qualification": current_effective,
        },
        "cost_stage": stage2,
        "geometry_fallback": geometry,
        "binding": dict(binding),
        "features": dict(features),
        "candidate_tokenization_calls": 0,
        "candidate_prompt_preview_calls": 0,
        "extra_cache_status_rpc_calls": 0,
        "selector_cpu_ns": time.perf_counter_ns() - started,
        "uses_gold": False,
        "uses_model_output": False,
        "uses_future_events": False,
        "uses_post_request_accepted_tokens": False,
        "uses_live_cache_residency": False,
        "mutates_generation": False,
        "maintenance_action": None,
    }


@dataclass(frozen=True)
class PreviewCandidate:
    view: RequestView
    supported: bool
    support_reason: str
    prompt_tokens: int | None
    required_tokens: int | None
    max_model_len: int | None
    stable_prefix_tokens: int | None
    aligned_prefix_tokens: int | None
    prompt_token_ids_sha256: str | None
    renderer_version: str | None
    cache_state: str = "UNKNOWN"
    preparation_ms: float | None = None

    def validate(self) -> "PreviewCandidate":
        if not isinstance(self.view, RequestView):
            raise SelectorContractError("candidate view is invalid")
        if not isinstance(self.supported, bool):
            raise SelectorContractError("candidate supported must be boolean")
        if not self.support_reason:
            raise SelectorContractError("candidate support reason is required")
        numeric = (
            self.prompt_tokens,
            self.required_tokens,
            self.max_model_len,
            self.stable_prefix_tokens,
            self.aligned_prefix_tokens,
        )
        if self.supported and any(
            value is None or isinstance(value, bool) or int(value) < 0
            for value in numeric
        ):
            raise SelectorContractError(
                "supported candidate requires complete non-negative prompt geometry"
            )
        if self.supported and not self.prompt_token_ids_sha256:
            raise SelectorContractError("supported candidate requires token identity")
        if not isinstance(self.cache_state, str) or not self.cache_state:
            raise SelectorContractError("candidate cache state is required")
        return self

    @property
    def context_fits(self) -> bool:
        return bool(
            self.supported
            and self.required_tokens is not None
            and self.max_model_len is not None
            and self.required_tokens <= self.max_model_len
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "view": self.view.value,
            "supported": self.supported,
            "support_reason": self.support_reason,
            "prompt_tokens": self.prompt_tokens,
            "required_tokens": self.required_tokens,
            "max_model_len": self.max_model_len,
            "context_fits": self.context_fits,
            "stable_prefix_tokens": self.stable_prefix_tokens,
            "aligned_prefix_tokens": self.aligned_prefix_tokens,
            "prompt_token_ids_sha256": self.prompt_token_ids_sha256,
            "renderer_version": self.renderer_version,
            "cache_state": self.cache_state,
            "preparation_ms": self.preparation_ms,
        }


def select_request_view(
    candidates: Sequence[PreviewCandidate],
    *,
    binding: Mapping[str, Any],
    patch_count: int,
    folded_effective_update_count: int | None,
    requested: RequestView | None = None,
) -> dict[str, Any]:
    """Select one request view with deterministic quality-first gates."""

    started = time.perf_counter_ns()
    if isinstance(patch_count, bool) or patch_count < 0:
        raise SelectorContractError("patch_count must be non-negative")
    rows = {candidate.view: candidate.validate() for candidate in candidates}
    required = set(RequestView)
    if set(rows) != required or len(rows) != len(candidates):
        raise SelectorContractError("exactly one candidate per request view is required")
    rejects: dict[RequestView, list[str]] = {view: [] for view in RequestView}
    for view, candidate in rows.items():
        if not candidate.supported:
            rejects[view].append("UNSUPPORTED:" + candidate.support_reason)
        elif not candidate.context_fits:
            rejects[view].append("CONTEXT_LIMIT_EXCEEDED")

    risk_reasons = binding.get("risk_reasons")
    if not isinstance(risk_reasons, list) or any(
        not isinstance(reason, str) for reason in risk_reasons
    ):
        raise SelectorContractError("binding risk_reasons are malformed")
    if risk_reasons:
        rejects[RequestView.ORDERED_AFTER_ONLY].extend(risk_reasons)
        # Current-effective Folded is safer than chronological history for
        # overwritten regions, but a stable Base fact competing with an
        # unrelated same-class update remains ambiguous to the model.
        if binding.get("repeated_field_conflict") is True:
            rejects[RequestView.FOLDED_UPDATES_V2].append(
                "AMBIGUOUS_STABLE_BASE_FIELD_BINDING"
            )

    selected: RequestView | None = None
    reason: str
    fallback: dict[str, Any] | None = None
    if requested is not None:
        if not rejects[requested]:
            selected = requested
            reason = "EXPLICIT_SUPPORTED_REQUEST"
        else:
            fallback = {
                "from": requested.value,
                "reasons": list(rejects[requested]),
            }
            reason = "EXPLICIT_REQUEST_FAILED_CLOSED"
    else:
        reason = "AUTO_QUALITY_FIRST"

    if selected is None:
        full = rows[RequestView.FULL_LATEST]
        ordered = rows[RequestView.ORDERED_AFTER_ONLY]
        folded = rows[RequestView.FOLDED_UPDATES_V2]
        if risk_reasons and not rejects[RequestView.FULL_LATEST]:
            selected = RequestView.FULL_LATEST
            reason = "FULL_FALLBACK_FOR_VERIFIED_AMBIGUITY"
        elif "CONTEXT_LIMIT_EXCEEDED" in rejects[RequestView.ORDERED_AFTER_ONLY]:
            if not rejects[RequestView.FOLDED_UPDATES_V2]:
                selected = RequestView.FOLDED_UPDATES_V2
                reason = "FOLDED_RECOVERS_ORDERED_CONTEXT_OVERFLOW"
            elif not rejects[RequestView.FULL_LATEST]:
                selected = RequestView.FULL_LATEST
                reason = "FULL_RECOVERS_ORDERED_CONTEXT_OVERFLOW"
        elif (
            not rejects[RequestView.FOLDED_UPDATES_V2]
            and folded_effective_update_count is not None
            and folded_effective_update_count < patch_count
            and folded.prompt_tokens is not None
            and ordered.prompt_tokens is not None
            and folded.prompt_tokens < ordered.prompt_tokens
        ):
            selected = RequestView.FOLDED_UPDATES_V2
            reason = "FOLDED_REMOVES_VERIFIED_HISTORY_REDUNDANCY"
        elif not rejects[RequestView.ORDERED_AFTER_ONLY]:
            # Token count alone is not a cache-cost model: ORDERED may retain
            # a much longer legal prefix even when FULL is shorter.  The V4
            # selector therefore keeps quality-qualified stable Base here;
            # an independently qualified cost snapshot may advise otherwise.
            selected = RequestView.ORDERED_AFTER_ONLY
            reason = "ORDERED_STABLE_BASE_QUALIFIED"
        elif not rejects[RequestView.FULL_LATEST]:
            selected = RequestView.FULL_LATEST
            reason = "FULL_ONLY_QUALIFIED_VIEW"
        elif not rejects[RequestView.FOLDED_UPDATES_V2]:
            selected = RequestView.FOLDED_UPDATES_V2
            reason = "FOLDED_ONLY_QUALIFIED_VIEW"

    if selected is None:
        raise SelectorContractError("no supported representation fits the context")
    if fallback is not None:
        fallback["to"] = selected.value
    elapsed = time.perf_counter_ns() - started
    return {
        "schema": "rockskv.quality-aware-view-selector.v1",
        "decision_axis": "REQUEST_REPRESENTATION_ONLY",
        "requested_view": requested.value if requested is not None else "AUTO",
        "selected_view": selected.value,
        "selection_reason": reason,
        "fallback": fallback,
        "binding": dict(binding),
        "patch_count": patch_count,
        "folded_effective_update_count": folded_effective_update_count,
        "candidates": [rows[view].to_dict() for view in RequestView],
        "rejected_candidates": {
            view.value: values for view, values in rejects.items() if values
        },
        "selector_cpu_ns": elapsed,
        "candidate_tokenization_ms": sum(
            float(candidate.preparation_ms or 0.0) for candidate in rows.values()
        ),
        "uses_gold": False,
        "uses_model_output": False,
        "uses_future_events": False,
        "uses_post_request_accepted_tokens": False,
        "mutates_generation": False,
        "maintenance_action": None,
    }


def select_request_view_v39_exact(
    *,
    quality_decision: Mapping[str, Any],
    candidate_token_ids: Mapping[str, Sequence[int]],
    shadow: ShadowAPC,
    cache_salt: str,
    compute_identity: str,
    cost_calibration: Mapping[str, Any],
    future_remaining_prefill_tokens: Mapping[str, int],
    patch_count: int,
    incumbent_view: str | None = None,
) -> dict[str, Any]:
    """V39 opt-in exact-current-cost stage behind existing quality gates.

    The quality selector remains authoritative about candidate legality.  This
    stage only ranks legal views by exact current prompt geometry plus the
    previously frozen two-request linear envelope.  ``peek`` is read-only and
    therefore neither warms APC nor changes a later candidate's estimate.
    """

    started = time.perf_counter_ns()
    if quality_decision.get("schema") != "rockskv.quality-aware-view-selector.v1":
        raise SelectorContractError("V39 exact cost requires the quality selector")
    if isinstance(patch_count, bool) or not isinstance(patch_count, int) or patch_count < 0:
        raise SelectorContractError("patch_count must be a non-negative integer")

    def number(name: str, *, positive: bool = False) -> float:
        value = cost_calibration.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (positive and value <= 0)
            or (not positive and value < 0)
        ):
            raise SelectorContractError(f"invalid V39 calibration {name}")
        return float(value)

    price = number("prefill_ms_per_token", positive=True)
    decode = number("decode_ms")
    other = number("other_ms")
    switch = number("switch_penalty_ms")
    absolute = number("hysteresis_abs_ms")
    relative = number("hysteresis_relative")
    if relative > 1:
        raise SelectorContractError("hysteresis_relative must be at most one")
    short = cost_calibration.get("short_window_requests")
    if short != 2:
        raise SelectorContractError("V39 freezes short_window_requests=2")
    prepare = cost_calibration.get("prepare_ms_by_view")
    if not isinstance(prepare, Mapping):
        raise SelectorContractError("V39 prepare_ms_by_view is required")

    rejected = quality_decision.get("rejected_candidates", {})
    if not isinstance(rejected, Mapping):
        raise SelectorContractError("quality rejected_candidates is malformed")
    candidate_rows = quality_decision.get("candidates")
    if not isinstance(candidate_rows, list):
        raise SelectorContractError("quality candidates are malformed")
    supported = {
        str(row.get("view"))
        for row in candidate_rows
        if isinstance(row, Mapping)
        and row.get("supported") is True
        and row.get("context_fits") is True
        and str(row.get("view")) not in rejected
    }
    # Empty history retains the pre-existing FULL-only legality rule.  The
    # hypothetical empty ORDERED preview is maintenance geometry, not an
    # authorization to execute it before a later real update.
    if patch_count == 0:
        supported &= {RequestView.FULL_LATEST.value}
    if not supported:
        raise SelectorContractError("V39 has no quality-qualified exact candidate")

    rows: dict[str, dict[str, Any]] = {}
    for view in sorted(supported):
        tokens = candidate_token_ids.get(view)
        if tokens is None:
            raise SelectorContractError(f"V39 candidate lacks token IDs: {view}")
        token_tuple = tuple(tokens)
        if not token_tuple or any(
            isinstance(token, bool) or not isinstance(token, int) or token < 0
            for token in token_tuple
        ):
            raise SelectorContractError("V39 candidate token IDs are invalid")
        reusable = shadow.peek(token_tuple, cache_salt, compute_identity)
        current_remaining = len(token_tuple) - reusable
        future = future_remaining_prefill_tokens.get(view)
        if isinstance(future, bool) or not isinstance(future, int) or future < 0:
            raise SelectorContractError(f"V39 future estimate missing: {view}")
        preparation = prepare.get(view)
        if (
            isinstance(preparation, bool)
            or not isinstance(preparation, (int, float))
            or preparation < 0
        ):
            raise SelectorContractError(f"V39 preparation price invalid: {view}")
        switching = incumbent_view is not None and view != incumbent_view
        components = {
            "prepare": float(preparation) * short,
            "restore": 0.0,
            "remaining_prefill": (current_remaining + future) * price,
            "decode": decode * short,
            "other": other * short + (switch if switching else 0.0),
        }
        rows[view] = {
            "legal": True,
            "prompt_tokens_exact": len(token_tuple),
            "reusable_prefix_tokens_shadow": reusable,
            "current_remaining_prefill_tokens": current_remaining,
            "future_remaining_prefill_tokens_estimated": future,
            "short_window_requests": short,
            "switching": switching,
            "components_ms": components,
            "total_ms": sum(components.values()),
            "estimated": True,
        }

    selected = min(rows, key=lambda view: (rows[view]["total_ms"], view))
    hysteresis = None
    if incumbent_view in rows and selected != incumbent_view:
        improvement = rows[incumbent_view]["total_ms"] - rows[selected]["total_ms"]
        threshold = max(absolute, relative * rows[incumbent_view]["total_ms"])
        retained = improvement <= threshold
        hysteresis = {
            "incumbent": incumbent_view,
            "candidate": selected,
            "predicted_improvement_ms": improvement,
            "threshold_ms": threshold,
            "retained_incumbent": retained,
        }
        if retained:
            selected = incumbent_view
    return {
        "schema": "rockskv.v39.exact-shadow-selector.v1",
        "decision_axis": "REQUEST_REPRESENTATION_ONLY",
        "selected_view": selected,
        "selection_reason": "QUALITY_GATE_THEN_LOWEST_EXACT_SHADOW_COST",
        "quality_selector": dict(quality_decision),
        "candidate_costs_ms": rows,
        "hysteresis": hysteresis,
        "shadow_snapshot": shadow.snapshot(),
        "candidate_tokenization_calls": len(rows),
        "uses_gold": False,
        "uses_model_output": False,
        "uses_future_events": False,
        "uses_post_request_accepted_tokens": False,
        "uses_live_cache_residency": False,
        "mutates_generation": False,
        "maintenance_action": None,
        "selector_cpu_ns": time.perf_counter_ns() - started,
    }


__all__ = [
    "PreviewCandidate",
    "RequestView",
    "SelectorContractError",
    "analyze_question_source_locator",
    "analyze_query_binding",
    "plan_preview_candidates",
    "qualify_unchanged_base_binding",
    "resolve_question_contract",
    "select_request_view",
    "select_request_view_v39_exact",
    "select_request_view_cache_aware",
    "select_request_view_cheap",
]
