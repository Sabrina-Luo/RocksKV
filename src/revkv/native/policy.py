"""Auditable three-factor KEEP/REBASE policy for the native product path."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class RebaseDecision(str, Enum):
    KEEP = "KEEP"
    REBASE = "REBASE"


class SemanticRisk(str, Enum):
    LOW = "LOW"
    HIGH = "HIGH"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class RebasePolicyConfig:
    soft_patch_count: int = 4
    hard_patch_count: int = 12
    hard_patch_bytes: int = 64 * 1024
    hard_read_cost_us: int = 5_000
    cache_protection_ratio: float = 0.75

    def __post_init__(self) -> None:
        if self.soft_patch_count < 1 or self.hard_patch_count < self.soft_patch_count:
            raise ValueError("patch thresholds must be positive and ordered")
        if self.hard_patch_bytes < 1 or self.hard_read_cost_us < 1:
            raise ValueError("byte/read thresholds must be positive")
        if not 0.0 <= self.cache_protection_ratio <= 1.0:
            raise ValueError("cache_protection_ratio must be in [0, 1]")


class ThreeFactorRebasePolicy:
    """Combine edit/read cost, cache state, and semantic risk without guessing."""

    def __init__(self, config: RebasePolicyConfig | None = None) -> None:
        self.config = config or RebasePolicyConfig()

    def decide(
        self,
        *,
        patch_count: int,
        patch_bytes: int,
        read_cost_us: int | None,
        cache_coverage_ratio: float | None,
        cache_recently_hit: bool | None,
        semantic_risk: SemanticRisk,
        compaction_opportunity: bool,
    ) -> dict[str, Any]:
        for name, value in (("patch_count", patch_count), ("patch_bytes", patch_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise TypeError(f"{name} must be a nonnegative integer")
        if read_cost_us is not None and (
            isinstance(read_cost_us, bool)
            or not isinstance(read_cost_us, int)
            or read_cost_us < 0
        ):
            raise TypeError("read_cost_us must be a nonnegative integer or None")
        if cache_coverage_ratio is not None and not 0.0 <= cache_coverage_ratio <= 1.0:
            raise ValueError("cache_coverage_ratio must be in [0, 1] or None")
        if cache_recently_hit not in {True, False, None}:
            raise TypeError("cache_recently_hit must be boolean or None")
        if not isinstance(semantic_risk, SemanticRisk):
            raise TypeError("semantic_risk must be a SemanticRisk")

        reasons: list[str] = []
        hard = False
        if patch_count >= self.config.hard_patch_count:
            hard = True
            reasons.append("PATCH_COUNT_HARD_LIMIT")
        if patch_bytes >= self.config.hard_patch_bytes:
            hard = True
            reasons.append("PATCH_BYTES_HARD_LIMIT")
        if read_cost_us is not None and read_cost_us >= self.config.hard_read_cost_us:
            hard = True
            reasons.append("READ_COST_HARD_LIMIT")
        if semantic_risk == SemanticRisk.HIGH:
            hard = True
            reasons.append("SEMANTIC_RISK_HIGH")

        cache_protected = (
            cache_coverage_ratio is not None
            and cache_coverage_ratio >= self.config.cache_protection_ratio
            and cache_recently_hit is True
        )
        soft = patch_count >= self.config.soft_patch_count
        if semantic_risk == SemanticRisk.UNKNOWN:
            reasons.append("SEMANTIC_RISK_UNKNOWN")
        if cache_coverage_ratio is None or cache_recently_hit is None:
            reasons.append("CACHE_STATE_UNKNOWN")

        if hard:
            decision = RebaseDecision.REBASE
        elif soft and compaction_opportunity and not cache_protected:
            decision = RebaseDecision.REBASE
            reasons.append("SOFT_LIMIT_AT_COMPACTION_OPPORTUNITY")
        else:
            decision = RebaseDecision.KEEP
            reasons.append(
                "HOT_CACHE_PROTECTED"
                if cache_protected and soft
                else "BELOW_SAFE_REBASE_THRESHOLD"
            )
        return {
            "schema": "revkv.native.rebase-policy-decision.v1",
            "decision": decision.value,
            "reasons": reasons,
            "factors": {
                "edit_read_cost": {
                    "patch_count": patch_count,
                    "patch_bytes": patch_bytes,
                    "read_cost_us": read_cost_us,
                },
                "cache": {
                    "coverage_ratio": cache_coverage_ratio,
                    "recently_hit": cache_recently_hit,
                    "protected": cache_protected,
                },
                "semantic": {"risk": semantic_risk.value},
                "compaction_opportunity": compaction_opportunity,
            },
        }


__all__ = [
    "RebaseDecision",
    "RebasePolicyConfig",
    "SemanticRisk",
    "ThreeFactorRebasePolicy",
]
