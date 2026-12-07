"""Generation-scoped cache identity and logical lifecycle."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class CacheError(ValueError):
    pass


class CacheState(str, Enum):
    ABSENT = "ABSENT"
    BUILDING = "BUILDING"
    READY = "READY"
    RETIRED = "RETIRED"
    RECLAIM_PENDING = "RECLAIM_PENDING"
    RECLAIMED = "RECLAIMED"
    DEGRADED = "DEGRADED"


_TRANSITIONS: Mapping[CacheState, frozenset[CacheState]] = {
    CacheState.ABSENT: frozenset({CacheState.BUILDING, CacheState.DEGRADED, CacheState.RETIRED}),
    CacheState.BUILDING: frozenset({CacheState.READY, CacheState.ABSENT, CacheState.DEGRADED, CacheState.RETIRED}),
    CacheState.READY: frozenset({CacheState.DEGRADED, CacheState.RETIRED}),
    CacheState.DEGRADED: frozenset(
        {CacheState.BUILDING, CacheState.RETIRED, CacheState.RECLAIM_PENDING}
    ),
    CacheState.RETIRED: frozenset({CacheState.RECLAIM_PENDING}),
    CacheState.RECLAIM_PENDING: frozenset({CacheState.RECLAIMED, CacheState.RETIRED}),
    CacheState.RECLAIMED: frozenset(),
}


def validate_cache_transition(current: str | CacheState, target: str | CacheState) -> None:
    try:
        source = CacheState(current)
        destination = CacheState(target)
    except ValueError as exc:
        raise CacheError("unknown cache state") from exc
    if source == destination:
        return
    if destination not in _TRANSITIONS[source]:
        raise CacheError(f"invalid cache transition {source.value} -> {destination.value}")


@dataclass(frozen=True)
class CacheIdentity:
    tenant_id: str
    doc_id: str
    base_generation: int
    model_content_sha256: str
    tokenizer_sha256: str
    template_sha256: str
    kv_dtype: str
    layout_signature: str
    parallelism_signature: str
    backend_signature: str
    isolation_epoch: str
    # ``None`` preserves the exact E1 natural-language namespace.  Explicit
    # output contracts add their digest so differently constrained prompts
    # can never share a logical cache namespace accidentally.
    output_contract_sha256: str | None = None

    def as_mapping(self) -> dict[str, Any]:
        if isinstance(self.base_generation, bool) or self.base_generation < 1:
            raise CacheError("base_generation must be positive")
        result = {
            "schema": "revkv.e1.cache-identity.v1",
            "tenant_id": self.tenant_id,
            "doc_id": self.doc_id,
            "base_generation": self.base_generation,
            "model_content_sha256": self.model_content_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "template_sha256": self.template_sha256,
            "kv_dtype": self.kv_dtype,
            "layout_signature": self.layout_signature,
            "parallelism_signature": self.parallelism_signature,
            "backend_signature": self.backend_signature,
            "isolation_epoch": self.isolation_epoch,
        }
        if self.output_contract_sha256 is not None:
            digest = self.output_contract_sha256
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise CacheError(
                    "output_contract_sha256 must be a lowercase SHA-256 digest"
                )
            result["output_contract_sha256"] = digest
        for key, value in result.items():
            if key in {"schema", "base_generation"}:
                continue
            if not isinstance(value, str) or not value or "\x00" in value:
                raise CacheError(f"{key} must be non-empty NUL-free text")
        return result


def build_cache_namespace(identity: CacheIdentity) -> str:
    material = json.dumps(
        identity.as_mapping(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    # cache_salt in the fixed vLLM/LMCache path accepts a short safe string.
    return "e1-" + hashlib.sha256(material).hexdigest()
