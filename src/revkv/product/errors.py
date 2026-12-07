"""Stable typed errors for the E1 product storage protocol."""

from __future__ import annotations

from typing import Any


class ProductStoreError(RuntimeError):
    code = "STORE_ERROR"

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": self.message, "details": self.details}


class InputValidationError(ProductStoreError):
    code = "INVALID_INPUT"


class DocumentNotFoundError(ProductStoreError):
    code = "DOCUMENT_NOT_FOUND"


class DocumentExistsError(ProductStoreError):
    code = "DOCUMENT_EXISTS"


class RevisionNotFoundError(ProductStoreError):
    code = "REVISION_NOT_FOUND"


class RevisionPrunedError(ProductStoreError):
    code = "REVISION_PRUNED"


class RevisionConflictError(ProductStoreError):
    code = "REVISION_CONFLICT"


class IdempotencyConflictError(ProductStoreError):
    code = "IDEMPOTENCY_CONFLICT"


class ContentHashMismatchError(ProductStoreError):
    code = "CONTENT_HASH_MISMATCH"


class ExpectedOldMismatchError(ProductStoreError):
    code = "EXPECTED_OLD_MISMATCH"


class CompactionConflictError(ProductStoreError):
    code = "COMPACTION_CONFLICT"


class PreparedCompactionNotFoundError(ProductStoreError):
    code = "PREPARED_COMPACTION_NOT_FOUND"


class LeaseNotFoundError(ProductStoreError):
    code = "LEASE_NOT_FOUND"


class LeaseConflictError(ProductStoreError):
    code = "LEASE_CONFLICT"


class LeaseRecoveryError(ProductStoreError):
    code = "LEASE_RECOVERY_BLOCKED"


class GCBlockedError(ProductStoreError):
    code = "GC_BLOCKED"


class CacheStateConflictError(ProductStoreError):
    code = "CACHE_STATE_CONFLICT"


class CorruptionError(ProductStoreError):
    code = "CORRUPTION"


class StoreClosedError(ProductStoreError):
    code = "STORE_CLOSED"


class CapacityError(ProductStoreError):
    code = "CAPACITY_LIMIT"


__all__ = [
    "CacheStateConflictError",
    "CapacityError",
    "CompactionConflictError",
    "ContentHashMismatchError",
    "CorruptionError",
    "DocumentExistsError",
    "DocumentNotFoundError",
    "ExpectedOldMismatchError",
    "GCBlockedError",
    "IdempotencyConflictError",
    "InputValidationError",
    "LeaseConflictError",
    "LeaseRecoveryError",
    "LeaseNotFoundError",
    "PreparedCompactionNotFoundError",
    "ProductStoreError",
    "RevisionConflictError",
    "RevisionNotFoundError",
    "RevisionPrunedError",
    "StoreClosedError",
]
