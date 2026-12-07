"""Typed failures for the fail-closed RevKV native engine boundary.

These errors deliberately do not inherit from the legacy product store errors.
The native engine is a separate authority and must never be mistaken for a
``rocksdict`` fallback.
"""

from __future__ import annotations

from typing import Any, Mapping


class NativeEngineError(RuntimeError):
    """Base error exposed by the Python/native boundary."""

    code = "NATIVE_ENGINE_ERROR"

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": self.code,
            "message": self.message,
            "details": dict(self.details),
        }


class NativeLibraryUnavailable(NativeEngineError):
    code = "NATIVE_LIBRARY_UNAVAILABLE"


class NativeABIMismatch(NativeEngineError):
    code = "NATIVE_ABI_MISMATCH"


class NativeProtocolError(NativeEngineError):
    code = "NATIVE_PROTOCOL_ERROR"


class NativeStoreClosed(NativeEngineError):
    code = "NATIVE_STORE_CLOSED"


class NativeCallError(NativeEngineError):
    """A typed error returned by the C ABI.

    ``code`` comes from the native JSON payload.  ``status`` is retained
    independently so a malformed or over-broad native error code cannot hide
    which ABI status was returned.
    """

    code = "NATIVE_CALL_ERROR"

    def __init__(
        self,
        message: str,
        *,
        status: int,
        native_code: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status=status,
            native_code=native_code,
            native_details=dict(details or {}),
        )
        self.status = status
        self.native_code = native_code
        # HTTP and CLI adapters already understand an exception ``code``.
        self.code = native_code


class NativeInvalidArgument(NativeCallError):
    pass


class NativeConflict(NativeCallError):
    pass


class NativeNotFound(NativeCallError):
    pass


class NativeCorruption(NativeCallError):
    pass


class NativeIOError(NativeCallError):
    pass


class NativeBusy(NativeCallError):
    pass


class NativeUnsupported(NativeCallError):
    pass


class NativeInternalError(NativeCallError):
    pass


STATUS_ERROR_TYPES: dict[int, type[NativeCallError]] = {
    1: NativeInvalidArgument,
    2: NativeConflict,
    3: NativeNotFound,
    4: NativeCorruption,
    5: NativeIOError,
    6: NativeBusy,
    7: NativeUnsupported,
    8: NativeInternalError,
}


__all__ = [
    "NativeABIMismatch",
    "NativeBusy",
    "NativeCallError",
    "NativeConflict",
    "NativeCorruption",
    "NativeEngineError",
    "NativeIOError",
    "NativeInternalError",
    "NativeInvalidArgument",
    "NativeLibraryUnavailable",
    "NativeNotFound",
    "NativeProtocolError",
    "NativeStoreClosed",
    "NativeUnsupported",
    "STATUS_ERROR_TYPES",
]
