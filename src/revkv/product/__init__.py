"""RevKV E1 single-host functional product prototype.

The product namespace is deliberately separate from the immutable R0--R3A
reproduction contracts.  It connects a generation-aware RocksDB store, stable
prompt materialization, cache identity, inference adapters, and one service API.
"""

from .cache import CacheIdentity, CacheState, build_cache_namespace
from .ownership import PrimaryWriterError, PrimaryWriterLock
from .policy import (
    CompactionDecision,
    CompactionLimits,
    CompactionPolicy,
    decide_compaction,
)
from .prompt import ProductPromptBuilder, PromptArtifact

__all__ = [
    "CacheIdentity",
    "CacheState",
    "CompactionDecision",
    "CompactionLimits",
    "CompactionPolicy",
    "PrimaryWriterError",
    "PrimaryWriterLock",
    "ProductPromptBuilder",
    "PromptArtifact",
    "build_cache_namespace",
    "decide_compaction",
]
