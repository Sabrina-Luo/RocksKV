"""Fail-closed bindings for the modified RocksDB RevKV document engine."""

from .abi import NativeABI, NativeBuildExpectation
from .external_dependency import DaseRConflict, DaseRError, DaseRUnavailable
from .errors import (
    NativeABIMismatch,
    NativeBusy,
    NativeCallError,
    NativeConflict,
    NativeCorruption,
    NativeEngineError,
    NativeInternalError,
    NativeInvalidArgument,
    NativeIOError,
    NativeLibraryUnavailable,
    NativeNotFound,
    NativeProtocolError,
    NativeStoreClosed,
    NativeUnsupported,
)
from .owners import OwnerLedger, OwnerLedgerError
from .runtime_compat import (
    ModelLayout,
    RuntimeCompatibilityError,
    build_cache_identity,
    derive_model_layout,
    load_model_layout,
    validate_runtime_geometry,
)
from .service import NativeRevKVService
from .store import NativeDocumentStore
from .tasks import CacheTaskIdentity, CacheTaskManager, CacheTaskState

__all__ = [
    "CacheTaskIdentity",
    "CacheTaskManager",
    "CacheTaskState",
    "DaseRConflict",
    "DaseRError",
    "DaseRUnavailable",
    "NativeABI",
    "NativeABIMismatch",
    "NativeBuildExpectation",
    "NativeBusy",
    "NativeCallError",
    "NativeConflict",
    "NativeCorruption",
    "NativeDocumentStore",
    "NativeEngineError",
    "NativeIOError",
    "NativeInternalError",
    "NativeInvalidArgument",
    "NativeLibraryUnavailable",
    "NativeNotFound",
    "ModelLayout",
    "OwnerLedger",
    "OwnerLedgerError",
    "NativeProtocolError",
    "NativeRevKVService",
    "NativeStoreClosed",
    "NativeUnsupported",
    "RuntimeCompatibilityError",
    "build_cache_identity",
    "derive_model_layout",
    "load_model_layout",
    "validate_runtime_geometry",
]
