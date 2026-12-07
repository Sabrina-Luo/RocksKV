"""Deterministic first-release compaction policy.

The policy consumes measurements produced by the prompt/tokenizer layer.  It
does not inspect model answers and therefore cannot route using a quality gold
label.  A context limit is a safety boundary: it may force compaction even for
otherwise non-proactive policies, but it never authorizes truncation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any


class PolicyError(ValueError):
    pass


class CompactionPolicy(str, Enum):
    MANUAL = "manual"
    ALWAYS = "always"
    FIXED_THRESHOLD = "fixed_threshold"
    NEVER_UNTIL_CONTEXT_LIMIT = "never_until_context_limit"


@dataclass(frozen=True)
class CompactionLimits:
    max_updates: int = 8
    max_update_tokens: int = 1024
    max_update_to_base_ratio: float = 0.25
    reserve_output_tokens: int = 256

    def validate(self) -> "CompactionLimits":
        for name in ("max_updates", "max_update_tokens", "reserve_output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PolicyError(f"{name} must be a non-negative integer")
        ratio = self.max_update_to_base_ratio
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(float(ratio))
            or ratio < 0
        ):
            raise PolicyError(
                "max_update_to_base_ratio must be finite and non-negative"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_updates": self.max_updates,
            "max_update_tokens": self.max_update_tokens,
            "max_update_to_base_ratio": self.max_update_to_base_ratio,
            "reserve_output_tokens": self.reserve_output_tokens,
        }


@dataclass(frozen=True)
class CompactionDecision:
    policy: str
    action: str
    should_compact: bool
    forced_by_context: bool
    reasons: tuple[str, ...]
    update_count: int
    update_tokens: int
    base_tokens: int
    delta_prompt_tokens: int
    compacted_prompt_tokens: int
    max_context_tokens: int
    reserve_output_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "reasons": list(self.reasons),
        }


def _count(value: int, name: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PolicyError(f"{name} must be an integer")
    minimum = 1 if positive else 0
    if value < minimum:
        qualifier = "positive" if positive else "non-negative"
        raise PolicyError(f"{name} must be {qualifier}")
    return value


def decide_compaction(
    *,
    policy: str | CompactionPolicy,
    limits: CompactionLimits,
    update_count: int,
    update_tokens: int,
    base_tokens: int,
    delta_prompt_tokens: int,
    compacted_prompt_tokens: int,
    max_context_tokens: int,
) -> CompactionDecision:
    """Choose COMPACT, CONTINUE, or REJECT_CONTEXT without truncating input."""

    try:
        selected = CompactionPolicy(policy)
    except ValueError as exc:
        raise PolicyError(f"unknown compaction policy: {policy}") from exc
    limits.validate()
    update_count = _count(update_count, "update_count")
    update_tokens = _count(update_tokens, "update_tokens")
    base_tokens = _count(base_tokens, "base_tokens")
    delta_prompt_tokens = _count(delta_prompt_tokens, "delta_prompt_tokens")
    compacted_prompt_tokens = _count(
        compacted_prompt_tokens, "compacted_prompt_tokens"
    )
    max_context_tokens = _count(max_context_tokens, "max_context_tokens", positive=True)

    delta_over_limit = (
        delta_prompt_tokens + limits.reserve_output_tokens > max_context_tokens
    )
    compacted_over_limit = (
        compacted_prompt_tokens + limits.reserve_output_tokens > max_context_tokens
    )
    if delta_over_limit and compacted_over_limit:
        return CompactionDecision(
            policy=selected.value,
            action="REJECT_CONTEXT",
            should_compact=False,
            forced_by_context=True,
            reasons=("DELTA_AND_COMPACTED_INPUT_EXCEED_CONTEXT",),
            update_count=update_count,
            update_tokens=update_tokens,
            base_tokens=base_tokens,
            delta_prompt_tokens=delta_prompt_tokens,
            compacted_prompt_tokens=compacted_prompt_tokens,
            max_context_tokens=max_context_tokens,
            reserve_output_tokens=limits.reserve_output_tokens,
        )
    if delta_over_limit:
        return CompactionDecision(
            policy=selected.value,
            action="COMPACT",
            should_compact=True,
            forced_by_context=True,
            reasons=("DELTA_INPUT_EXCEEDS_CONTEXT",),
            update_count=update_count,
            update_tokens=update_tokens,
            base_tokens=base_tokens,
            delta_prompt_tokens=delta_prompt_tokens,
            compacted_prompt_tokens=compacted_prompt_tokens,
            max_context_tokens=max_context_tokens,
            reserve_output_tokens=limits.reserve_output_tokens,
        )

    reasons: list[str] = []
    if selected is CompactionPolicy.ALWAYS and update_count > 0:
        reasons.append("POLICY_ALWAYS")
    elif selected is CompactionPolicy.FIXED_THRESHOLD and update_count > 0:
        if update_count >= limits.max_updates:
            reasons.append("MAX_UPDATES")
        if update_tokens >= limits.max_update_tokens:
            reasons.append("MAX_UPDATE_TOKENS")
        ratio = float("inf") if base_tokens == 0 else update_tokens / base_tokens
        if ratio >= limits.max_update_to_base_ratio:
            reasons.append("MAX_UPDATE_TO_BASE_RATIO")

    should_compact = bool(reasons)
    return CompactionDecision(
        policy=selected.value,
        action="COMPACT" if should_compact else "CONTINUE",
        should_compact=should_compact,
        forced_by_context=False,
        reasons=tuple(reasons),
        update_count=update_count,
        update_tokens=update_tokens,
        base_tokens=base_tokens,
        delta_prompt_tokens=delta_prompt_tokens,
        compacted_prompt_tokens=compacted_prompt_tokens,
        max_context_tokens=max_context_tokens,
        reserve_output_tokens=limits.reserve_output_tokens,
    )


__all__ = [
    "CompactionDecision",
    "CompactionLimits",
    "CompactionPolicy",
    "PolicyError",
    "decide_compaction",
]
