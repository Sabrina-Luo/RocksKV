"""Deterministic full-document editing plans for the RocksKV product UI.

EditPlan V2 emits canonical, disjoint hunks whose coordinates all refer to the
same pre-edit snapshot.  The native layer publishes those hunks as one
CompoundRevision.  The original contiguous planner remains available only as
an explicit bounded fallback for inputs outside the V2 support envelope.
"""

from __future__ import annotations

import hashlib
import json
from difflib import SequenceMatcher
from typing import Any


EDIT_PLAN_SCHEMA = "revkv.e3.contiguous-edit-plan.v1"
EDIT_SAVE_MODE = "ATOMIC_CONTIGUOUS_SPAN"
EDIT_SAVE_LIMITATION = (
    "DISJOINT_EDITS_ARE_COLLAPSED_TO_ONE_CONTIGUOUS_REPLACEMENT"
)
PREVIEW_EXCERPT_CHARACTERS = 4096
EDIT_PLAN_V2_SCHEMA = "rockskv.edit-plan.v2"
EDIT_SAVE_MODE_V2 = "NATIVE_ATOMIC_COMPOUND_REVISION"
EDIT_PLAN_V2_ALGORITHM = "HYBRID_LINE_ANCHORED_CODEPOINT_V2"
DEFAULT_MAX_HUNKS = 256
DEFAULT_MAX_DIFF_CHARACTERS = 1_000_000
DIRECT_CODEPOINT_DIFF_CHARACTERS = 16_384
MAX_REFINEMENT_CHARACTERS = 65_536


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _excerpt(value: str) -> dict[str, Any]:
    """Return a bounded, explicit preview without losing range metadata."""

    if len(value) <= PREVIEW_EXCERPT_CHARACTERS:
        text = value
        truncated = False
    else:
        half = PREVIEW_EXCERPT_CHARACTERS // 2
        text = value[:half] + "\n…[preview truncated]…\n" + value[-half:]
        truncated = True
    return {
        "text": text,
        "truncated": truncated,
        "character_count": len(value),
        "byte_count": len(value.encode("utf-8")),
        "sha256": _sha256_text(value),
    }


def _paragraph_range(value: str, start: int, end: int) -> dict[str, int]:
    """Describe newline-delimited, one-based paragraphs touched by a range."""

    start_paragraph = value.count("\n", 0, start) + 1
    if end > start:
        last_character = end - 1
        end_paragraph = value.count("\n", 0, last_character + 1) + 1
    else:
        end_paragraph = start_paragraph
    return {
        "start": start_paragraph,
        "end": end_paragraph,
        "count": end_paragraph - start_paragraph + 1,
    }


def build_contiguous_edit_plan(
    original: str,
    proposed: str,
    *,
    max_content_bytes: int,
    max_replacement_bytes: int,
) -> dict[str, Any]:
    """Build the one span that exactly transforms ``original`` to ``proposed``.

    Character offsets are Python/Unicode code-point offsets.  Byte offsets are
    UTF-8 offsets over the same authoritative text.  Prefix/suffix discovery is
    linear and position based, so repeated substrings are never searched for or
    guessed.
    """

    if not isinstance(original, str) or not isinstance(proposed, str):
        raise TypeError("editor inputs must be strings")
    if (
        isinstance(max_content_bytes, bool)
        or not isinstance(max_content_bytes, int)
        or max_content_bytes < 1
    ):
        raise ValueError("max_content_bytes must be a positive integer")
    if (
        isinstance(max_replacement_bytes, bool)
        or not isinstance(max_replacement_bytes, int)
        or max_replacement_bytes < 1
    ):
        raise ValueError("max_replacement_bytes must be a positive integer")

    original_bytes = original.encode("utf-8", errors="strict")
    proposed_bytes = proposed.encode("utf-8", errors="strict")
    prefix = 0
    shared_limit = min(len(original), len(proposed))
    while prefix < shared_limit and original[prefix] == proposed[prefix]:
        prefix += 1

    suffix = 0
    original_remaining = len(original) - prefix
    proposed_remaining = len(proposed) - prefix
    suffix_limit = min(original_remaining, proposed_remaining)
    while (
        suffix < suffix_limit
        and original[len(original) - suffix - 1]
        == proposed[len(proposed) - suffix - 1]
    ):
        suffix += 1

    old_end_char = len(original) - suffix
    new_end_char = len(proposed) - suffix
    removed = original[prefix:old_end_char]
    replacement = proposed[prefix:new_end_char]
    prefix_bytes = original[:prefix].encode("utf-8")
    removed_bytes = removed.encode("utf-8")
    replacement_bytes = replacement.encode("utf-8")
    start_byte = len(prefix_bytes)
    end_byte = start_byte + len(removed_bytes)
    new_end_byte = start_byte + len(replacement_bytes)
    changed = original != proposed

    if not changed:
        operation = "none"
        hunk: dict[str, Any] | None = None
    else:
        operation = (
            "insert"
            if not removed and replacement
            else "delete"
            if removed and not replacement
            else "replace"
        )
        hunk = {
            "operation": operation,
            "old_range": {
                "start_char": prefix,
                "end_char": old_end_char,
                "start_byte": start_byte,
                "end_byte": end_byte,
            },
            "new_range": {
                "start_char": prefix,
                "end_char": new_end_char,
                "start_byte": start_byte,
                "end_byte": new_end_byte,
            },
            "removed": _excerpt(removed),
            "replacement": _excerpt(replacement),
            "affected_paragraphs": {
                "original": _paragraph_range(original, prefix, old_end_char),
                "proposed": _paragraph_range(proposed, prefix, new_end_char),
            },
        }

    variable_payload_bytes = len(removed_bytes) + len(replacement_bytes)
    return {
        "schema": EDIT_PLAN_SCHEMA,
        "changed": changed,
        "operation": operation,
        "save_mode": EDIT_SAVE_MODE,
        "persisted_hunk_count": 1 if changed else 0,
        "limitation": EDIT_SAVE_LIMITATION,
        "hunk": hunk,
        "source": {
            "character_count": len(original),
            "byte_count": len(original_bytes),
            "sha256": hashlib.sha256(original_bytes).hexdigest(),
        },
        "result": {
            "character_count": len(proposed),
            "byte_count": len(proposed_bytes),
            "sha256": hashlib.sha256(proposed_bytes).hexdigest(),
        },
        "cost": {
            "removed_bytes": len(removed_bytes),
            "replacement_bytes": len(replacement_bytes),
            "variable_delta_payload_bytes_lower_bound": variable_payload_bytes,
            "result_content_bytes": len(proposed_bytes),
            "max_content_bytes": max_content_bytes,
            "max_replacement_bytes": max_replacement_bytes,
            "content_within_limit": len(proposed_bytes) <= max_content_bytes,
            "replacement_within_limit": (
                len(replacement_bytes) <= max_replacement_bytes
            ),
        },
        "atomicity": {
            "scope": "CONTENT_REVISION_PUBLICATION",
            "content_revisions_created": 1 if changed else 0,
            "content_publication_rocksdb_write_batches": 1 if changed else 0,
            "partial_hunk_publication_possible": False,
            "automatic_compaction_is_separate_maintenance_action": True,
        },
    }


def _byte_offset(value: str, character_offset: int) -> int:
    return len(value[:character_offset].encode("utf-8", errors="strict"))


def _operation(removed: str, replacement: str) -> str:
    if not removed and replacement:
        return "insert"
    if removed and not replacement:
        return "delete"
    return "replace"


def _canonical_plan_digest(hunks: list[dict[str, Any]]) -> str:
    identity = [
        {
            "old_start_byte": hunk["old_range"]["start_byte"],
            "old_end_byte": hunk["old_range"]["end_byte"],
            "new_start_byte": hunk["new_range"]["start_byte"],
            "new_end_byte": hunk["new_range"]["end_byte"],
            "removed_sha256": hunk["removed"]["sha256"],
            "replacement_sha256": hunk["replacement"]["sha256"],
        }
        for hunk in hunks
    ]
    encoded = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _line_offsets(lines: list[str]) -> list[int]:
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    return offsets


def _non_equal_ranges(
    original: str,
    proposed: str,
) -> list[tuple[int, int, int, int]]:
    """Return exact changed ranges without quadratic whole-document matching.

    ``SequenceMatcher`` over every code point becomes prohibitively expensive
    for long, repetitive documentation even when only a few lines changed.
    Small inputs retain the original character-level behavior.  Long inputs
    are first anchored by complete lines and only bounded changed line groups
    are refined at code-point granularity.  A very large unanchored group is
    intentionally kept as one exact replacement; correctness and the byte
    oracle take precedence over artificially fine hunks.
    """

    if max(len(original), len(proposed)) <= DIRECT_CODEPOINT_DIFF_CHARACTERS:
        matcher = SequenceMatcher(None, original, proposed, autojunk=False)
        return [
            (old_start, old_end, new_start, new_end)
            for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes()
            if tag != "equal"
        ]

    old_lines = original.splitlines(keepends=True)
    new_lines = proposed.splitlines(keepends=True)
    old_offsets = _line_offsets(old_lines)
    new_offsets = _line_offsets(new_lines)
    # Popular blank/directive lines are poor anchors in large documentation.
    # SequenceMatcher's deterministic popularity filter prevents them from
    # recreating the same quadratic behavior at line granularity.
    matcher = SequenceMatcher(
        None,
        old_lines,
        new_lines,
        autojunk=max(len(old_lines), len(new_lines)) >= 200,
    )
    ranges: list[tuple[int, int, int, int]] = []
    for (
        tag,
        old_line_start,
        old_line_end,
        new_line_start,
        new_line_end,
    ) in matcher.get_opcodes():
        if tag == "equal":
            continue
        old_start = old_offsets[old_line_start]
        old_end = old_offsets[old_line_end]
        new_start = new_offsets[new_line_start]
        new_end = new_offsets[new_line_end]
        old_group = original[old_start:old_end]
        new_group = proposed[new_start:new_end]
        if (
            tag == "replace"
            and max(len(old_group), len(new_group)) <= MAX_REFINEMENT_CHARACTERS
        ):
            refinement = SequenceMatcher(
                None,
                old_group,
                new_group,
                autojunk=False,
            )
            ranges.extend(
                (
                    old_start + inner_old_start,
                    old_start + inner_old_end,
                    new_start + inner_new_start,
                    new_start + inner_new_end,
                )
                for (
                    inner_tag,
                    inner_old_start,
                    inner_old_end,
                    inner_new_start,
                    inner_new_end,
                ) in refinement.get_opcodes()
                if inner_tag != "equal"
            )
        else:
            ranges.append((old_start, old_end, new_start, new_end))
    return ranges


def _apply_character_hunks(original: str, hunks: list[dict[str, Any]]) -> str:
    """Apply original-snapshot hunks once, in a streaming reconstruction."""

    output: list[str] = []
    cursor = 0
    for hunk in hunks:
        old_range = hunk["old_range"]
        start = int(old_range["start_char"])
        end = int(old_range["end_char"])
        if start < cursor or end < start or end > len(original):
            raise ValueError("edit plan contains overlapping or invalid hunks")
        output.append(original[cursor:start])
        output.append(str(hunk["_replacement_text"]))
        cursor = end
    output.append(original[cursor:])
    return "".join(output)


def _fallback_v2_plan(
    original: str,
    proposed: str,
    *,
    max_content_bytes: int,
    max_replacement_bytes: int,
    reason_code: str,
    reason: str,
) -> dict[str, Any]:
    contiguous = build_contiguous_edit_plan(
        original,
        proposed,
        max_content_bytes=max_content_bytes,
        max_replacement_bytes=max_replacement_bytes,
    )
    return {
        **contiguous,
        "schema": EDIT_PLAN_V2_SCHEMA,
        "algorithm": EDIT_PLAN_V2_ALGORITHM,
        "save_mode": EDIT_SAVE_MODE,
        "native_multi_supported": False,
        "fallback": {
            "applied": True,
            "reason_code": reason_code,
            "reason": reason,
            "to": EDIT_SAVE_MODE,
        },
        "hunks": [] if contiguous["hunk"] is None else [contiguous["hunk"]],
        "canonical_plan_sha256": None,
    }


def build_multi_hunk_edit_plan(
    original: str,
    proposed: str,
    *,
    max_content_bytes: int,
    max_replacement_bytes: int,
    max_hunks: int = DEFAULT_MAX_HUNKS,
    max_diff_characters: int = DEFAULT_MAX_DIFF_CHARACTERS,
) -> dict[str, Any]:
    """Build canonical V2 hunks over one immutable pre-edit snapshot.

    Small diffs are computed over Unicode code points with ``autojunk``
    disabled.  Long documents use deterministic complete-line anchors and
    bounded code-point refinement.  Every coordinate is exported in both code
    points and UTF-8 bytes.  No hunk is located by searching for its content.
    Inputs outside the declared complexity/fragmentation envelope return an
    explicit contiguous fallback rather than guessing.
    """

    if not isinstance(original, str) or not isinstance(proposed, str):
        raise TypeError("editor inputs must be strings")
    for value, name in (
        (max_content_bytes, "max_content_bytes"),
        (max_replacement_bytes, "max_replacement_bytes"),
        (max_hunks, "max_hunks"),
        (max_diff_characters, "max_diff_characters"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    original_bytes = original.encode("utf-8", errors="strict")
    proposed_bytes = proposed.encode("utf-8", errors="strict")
    if max(len(original), len(proposed)) > max_diff_characters:
        return _fallback_v2_plan(
            original,
            proposed,
            max_content_bytes=max_content_bytes,
            max_replacement_bytes=max_replacement_bytes,
            reason_code="DIFF_CHARACTER_LIMIT_EXCEEDED",
            reason="document exceeds the declared deterministic diff envelope",
        )

    raw = _non_equal_ranges(original, proposed)
    # Both matcher modes normally emit maximal opcodes.  Merging touching
    # non-equal ranges makes that property explicit and version-stable.
    canonical: list[tuple[int, int, int, int]] = []
    for old_start, old_end, new_start, new_end in raw:
        if (
            canonical
            and canonical[-1][1] == old_start
            and canonical[-1][3] == new_start
        ):
            prior = canonical[-1]
            canonical[-1] = (prior[0], old_end, prior[2], new_end)
        else:
            canonical.append((old_start, old_end, new_start, new_end))
    if len(canonical) > max_hunks:
        return _fallback_v2_plan(
            original,
            proposed,
            max_content_bytes=max_content_bytes,
            max_replacement_bytes=max_replacement_bytes,
            reason_code="HUNK_LIMIT_EXCEEDED",
            reason=f"canonical diff produced {len(canonical)} hunks; limit is {max_hunks}",
        )

    hunks: list[dict[str, Any]] = []
    total_removed = 0
    total_replacement = 0
    for index, (old_start, old_end, new_start, new_end) in enumerate(canonical):
        removed = original[old_start:old_end]
        replacement = proposed[new_start:new_end]
        old_start_byte = _byte_offset(original, old_start)
        old_end_byte = _byte_offset(original, old_end)
        new_start_byte = _byte_offset(proposed, new_start)
        new_end_byte = _byte_offset(proposed, new_end)
        removed_bytes = removed.encode("utf-8")
        replacement_bytes = replacement.encode("utf-8")
        total_removed += len(removed_bytes)
        total_replacement += len(replacement_bytes)
        hunks.append(
            {
                "index": index,
                "operation": _operation(removed, replacement),
                "coordinate_basis": "SOURCE_SNAPSHOT",
                "old_range": {
                    "start_char": old_start,
                    "end_char": old_end,
                    "start_byte": old_start_byte,
                    "end_byte": old_end_byte,
                },
                "new_range": {
                    "start_char": new_start,
                    "end_char": new_end,
                    "start_byte": new_start_byte,
                    "end_byte": new_end_byte,
                },
                "removed": _excerpt(removed),
                "replacement": _excerpt(replacement),
                "affected_paragraphs": {
                    "original": _paragraph_range(original, old_start, old_end),
                    "proposed": _paragraph_range(proposed, new_start, new_end),
                },
                # Private payloads are removed by ``public_edit_plan``.  They
                # let the service pass the exact verified bytes to the native
                # ABI without re-searching repeated text.
                "_expected_old": removed,
                "_replacement_text": replacement,
            }
        )

    if total_replacement > max_replacement_bytes:
        return _fallback_v2_plan(
            original,
            proposed,
            max_content_bytes=max_content_bytes,
            max_replacement_bytes=max_replacement_bytes,
            reason_code="MULTI_REPLACEMENT_LIMIT_EXCEEDED",
            reason=(
                f"compound replacement payload is {total_replacement} bytes; "
                f"limit is {max_replacement_bytes}"
            ),
        )
    reconstructed = _apply_character_hunks(original, hunks)
    if reconstructed != proposed or reconstructed.encode("utf-8") != proposed_bytes:
        raise AssertionError("canonical multi-hunk reconstruction mismatch")
    public_hunks = [
        {key: value for key, value in hunk.items() if not key.startswith("_")}
        for hunk in hunks
    ]
    changed = original != proposed
    return {
        "schema": EDIT_PLAN_V2_SCHEMA,
        "algorithm": EDIT_PLAN_V2_ALGORITHM,
        "changed": changed,
        "operation": "compound" if len(hunks) > 1 else (
            hunks[0]["operation"] if hunks else "none"
        ),
        "save_mode": EDIT_SAVE_MODE_V2,
        "native_multi_supported": True,
        "coordinate_basis": "ONE_PRE_EDIT_SOURCE_SNAPSHOT",
        "persisted_hunk_count": len(hunks),
        "hunk": public_hunks[0] if len(public_hunks) == 1 else None,
        "hunks": public_hunks,
        "_native_hunks": [
            {
                "start_byte": hunk["old_range"]["start_byte"],
                "end_byte": hunk["old_range"]["end_byte"],
                "expected_old": hunk["_expected_old"],
                "replacement": hunk["_replacement_text"],
            }
            for hunk in hunks
        ],
        "canonical_plan_sha256": _canonical_plan_digest(hunks),
        "fallback": None,
        "source": {
            "character_count": len(original),
            "byte_count": len(original_bytes),
            "sha256": hashlib.sha256(original_bytes).hexdigest(),
        },
        "result": {
            "character_count": len(proposed),
            "byte_count": len(proposed_bytes),
            "sha256": hashlib.sha256(proposed_bytes).hexdigest(),
        },
        "cost": {
            "removed_bytes": total_removed,
            "replacement_bytes": total_replacement,
            "variable_delta_payload_bytes_lower_bound": (
                total_removed + total_replacement
            ),
            "result_content_bytes": len(proposed_bytes),
            "max_content_bytes": max_content_bytes,
            "max_replacement_bytes": max_replacement_bytes,
            "content_within_limit": len(proposed_bytes) <= max_content_bytes,
            "replacement_within_limit": total_replacement <= max_replacement_bytes,
        },
        "oracle": {
            "algorithm": "SINGLE_PASS_STREAM_RECONSTRUCTION",
            "byte_equal": True,
            "result_sha256": hashlib.sha256(proposed_bytes).hexdigest(),
        },
        "atomicity": {
            "scope": "ONE_NATIVE_COMPOUND_REVISION",
            "content_revisions_created": 1 if changed else 0,
            "content_publication_rocksdb_write_batches": 1 if changed else 0,
            "partial_hunk_publication_possible": False,
            "all_hunks_share_source_snapshot": True,
            "automatic_compaction_is_separate_maintenance_action": True,
        },
    }


def public_edit_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Remove native-only full payload fields from an HTTP/UI plan."""

    return {key: value for key, value in plan.items() if not key.startswith("_")}


__all__ = [
    "DEFAULT_MAX_DIFF_CHARACTERS",
    "DEFAULT_MAX_HUNKS",
    "EDIT_PLAN_SCHEMA",
    "EDIT_PLAN_V2_ALGORITHM",
    "EDIT_PLAN_V2_SCHEMA",
    "EDIT_SAVE_LIMITATION",
    "EDIT_SAVE_MODE",
    "EDIT_SAVE_MODE_V2",
    "PREVIEW_EXCERPT_CHARACTERS",
    "build_contiguous_edit_plan",
    "build_multi_hunk_edit_plan",
    "public_edit_plan",
]
