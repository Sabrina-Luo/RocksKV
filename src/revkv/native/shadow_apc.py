"""Bounded, side-effect-free estimates of vLLM-style prefix-block reuse.

This is a research observer, not an allocator replica.  It deliberately models
only the contract RocksKV can prove from exact token streams: complete
16-token prefix blocks, chained identities, a finite LRU, and opaque tail /
decode reservations.  Candidate inspection never mutates the observer; only a
completed real request may be committed with :meth:`observe_completed`.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from copy import deepcopy
import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


class ShadowAPC:
    """A deterministic bounded LRU over exact prefix-chain block identities."""

    schema = "rockskv.shadow-apc.v1"

    def __init__(
        self,
        *,
        capacity_blocks: int = 1281,
        block_size: int = 16,
        recent_requests: int = 16,
    ) -> None:
        for name, value in (
            ("capacity_blocks", capacity_blocks),
            ("block_size", block_size),
            ("recent_requests", recent_requests),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self._lru: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._recent: deque[dict[str, Any]] = deque(maxlen=recent_requests)
        self._completed_ids: OrderedDict[str, None] = OrderedDict()

    @staticmethod
    def _namespace(cache_salt: str, compute_identity: str) -> str:
        if not isinstance(cache_salt, str) or not cache_salt or "\x00" in cache_salt:
            raise ValueError("cache_salt must be non-empty NUL-free text")
        if (
            not isinstance(compute_identity, str)
            or not compute_identity
            or "\x00" in compute_identity
        ):
            raise ValueError("compute_identity must be non-empty NUL-free text")
        return _digest(["rockskv.shadow-apc.namespace.v1", cache_salt, compute_identity])

    def prefix_keys(
        self,
        prompt_token_ids: Sequence[int],
        cache_salt: str,
        compute_identity: str,
    ) -> list[str]:
        tokens = self._tokens(prompt_token_ids)
        parent = self._namespace(cache_salt, compute_identity)
        keys: list[str] = []
        for offset in range(0, len(tokens) - self.block_size + 1, self.block_size):
            block = tokens[offset : offset + self.block_size]
            parent = _digest(
                ["rockskv.shadow-apc.block.v1", parent, list(block)]
            )
            keys.append(parent)
        return keys

    @staticmethod
    def _tokens(values: Sequence[int]) -> tuple[int, ...]:
        if isinstance(values, (str, bytes, bytearray)):
            raise TypeError("token IDs must be an integer sequence")
        result = tuple(values)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in result):
            raise ValueError("token IDs must be non-negative integers")
        return result

    def peek(
        self,
        prompt_token_ids: Sequence[int],
        cache_salt: str,
        compute_identity: str,
    ) -> int:
        """Return the contiguous complete-block prefix without touching LRU."""

        matched = 0
        for key in self.prefix_keys(prompt_token_ids, cache_salt, compute_identity):
            if key not in self._lru:
                break
            matched += self.block_size
        return matched

    def observe_completed(
        self,
        actual_prompt_token_ids: Sequence[int],
        cache_salt: str,
        compute_identity: str,
        completion_tokens: int | None,
        request_id: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Commit one completed request and its opaque prompt/decode tail.

        A request ID is idempotent.  Existing hit blocks are protected while
        missing blocks and the opaque tail are allocated, matching the useful
        serial-request invariant without claiming allocator equivalence.
        """

        if not isinstance(request_id, str) or not request_id or "\x00" in request_id:
            raise ValueError("request_id must be non-empty NUL-free text")
        if request_id in self._completed_ids:
            raise ValueError("request_id was already observed")
        tokens = self._tokens(actual_prompt_token_ids)
        if completion_tokens is not None and (
            isinstance(completion_tokens, bool)
            or not isinstance(completion_tokens, int)
            or completion_tokens < 0
        ):
            raise ValueError("completion_tokens must be non-negative or None")
        charged_completion = 32 if completion_tokens is None else completion_tokens
        keys = self.prefix_keys(tokens, cache_salt, compute_identity)
        predicted = self.peek(tokens, cache_salt, compute_identity)
        protected = set(keys[: predicted // self.block_size])

        # Hits are touched once by the actual request, never by candidate peek.
        for key in keys:
            if key not in self._lru:
                break
            self._lru.move_to_end(key)

        inserted: list[str] = []
        for index, key in enumerate(keys):
            if key in self._lru:
                continue
            retained = self._allocate(
                key,
                {
                    "kind": "PREFIX",
                    "request_id": request_id,
                    "block_index": index,
                },
                protected,
            )
            if retained:
                inserted.append(key)

        prompt_tail = len(tokens) % self.block_size
        opaque_tokens = prompt_tail + charged_completion
        opaque_blocks = math.ceil(opaque_tokens / self.block_size) if opaque_tokens else 0
        for index in range(opaque_blocks):
            key = _digest(
                [
                    "rockskv.shadow-apc.opaque.v1",
                    request_id,
                    index,
                    prompt_tail,
                    charged_completion,
                ]
            )
            retained = self._allocate(
                key,
                {"kind": "OPAQUE_TAIL", "request_id": request_id, "block_index": index},
                protected,
            )
            if retained:
                inserted.append(key)

        receipt = {
            "schema": self.schema + ".receipt",
            "request_id": request_id,
            "prompt_tokens": len(tokens),
            "predicted_prefix_tokens_before_observe": predicted,
            "completion_tokens_observed": completion_tokens,
            "completion_tokens_charged": charged_completion,
            "completion_tokens_estimated": completion_tokens is None,
            "opaque_tail_blocks": opaque_blocks,
            "inserted_blocks": len(inserted),
            "resident_blocks_after": len(self._lru),
            "estimated": True,
            "allocator_equivalence": False,
            "metadata": dict(metadata or {}),
        }
        self._recent.append(receipt)
        self._completed_ids[request_id] = None
        while len(self._completed_ids) > 4096:
            self._completed_ids.popitem(last=False)
        return receipt

    def _allocate(
        self,
        key: str,
        value: dict[str, Any],
        protected: set[str],
    ) -> bool:
        if key in self._lru:
            self._lru.move_to_end(key)
            return False
        while len(self._lru) >= self.capacity_blocks:
            victim = next((candidate for candidate in self._lru if candidate not in protected), None)
            if victim is None:
                # A single request can protect the whole cache.  New blocks are
                # then not retained by this bounded approximation.
                return False
            self._lru.pop(victim)
        self._lru[key] = value
        return True

    def union_blocks(
        self,
        prompts: Iterable[tuple[Sequence[int], str, str]],
        *,
        completion_tokens: int | None = 32,
    ) -> dict[str, Any]:
        """Return a non-mutating deduplicated capacity estimate."""

        keys: set[str] = set()
        opaque = 0
        prompt_count = 0
        for token_ids, salt, compute in prompts:
            tokens = self._tokens(token_ids)
            prompt_count += 1
            keys.update(self.prefix_keys(tokens, salt, compute))
            charged = 32 if completion_tokens is None else completion_tokens
            opaque += math.ceil(((len(tokens) % self.block_size) + charged) / self.block_size)
        blocks = len(keys) + opaque
        return {
            "schema": self.schema + ".union.v1",
            "prompt_count": prompt_count,
            "deduplicated_prefix_blocks": len(keys),
            "opaque_tail_blocks": opaque,
            "token_equivalent": blocks * self.block_size,
            "capacity_blocks": self.capacity_blocks,
            "estimated": True,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "capacity_blocks": self.capacity_blocks,
            "block_size": self.block_size,
            "resident_blocks": len(self._lru),
            "recent_completed": list(self._recent),
            "estimated": True,
            "allocator_equivalence": False,
            "touch_order": "ACTUAL_HITS_THEN_MISSING_PREFIX_THEN_OPAQUE_TAIL",
        }

    def fork(self) -> "ShadowAPC":
        clone = ShadowAPC(
            capacity_blocks=self.capacity_blocks,
            block_size=self.block_size,
            recent_requests=self._recent.maxlen or 16,
        )
        clone._lru = deepcopy(self._lru)
        clone._recent = deepcopy(self._recent)
        clone._completed_ids = deepcopy(self._completed_ids)
        return clone


__all__ = ["ShadowAPC"]
