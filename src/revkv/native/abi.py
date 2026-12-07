"""Strict ``ctypes`` bridge to the modified RocksDB RevKV C ABI.

The loader accepts one explicit absolute shared-library path, uses
``RTLD_LOCAL``, validates the complete build identity, and binds one exact ABI.
There is intentionally no import of, probe for, or fallback to ``rocksdict``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from .errors import (
    NativeABIMismatch,
    NativeCallError,
    NativeLibraryUnavailable,
    NativeProtocolError,
    NativeStoreClosed,
    STATUS_ERROR_TYPES,
)


ABI_VERSION = 1
BUILD_IDENTITY_SCHEMA = "revkv.native.build-identity.v1"
ENGINE_NAME = "revkv-modified-rocksdb"
ROCKSDB_UPSTREAM_SHA = "410c5623195ecbe4699b9b5a5f622c7325cec6fe"
MAX_RESPONSE_BYTES = 128 * 1024 * 1024
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")


class RevKVNativeBuffer(ctypes.Structure):
    """Owned bytes returned by ``librevkv_document``."""

    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_uint8)),
        ("len", ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class NativeBuildExpectation:
    """Exact identity pinned by the caller before a database can be opened."""

    patch_sha256: str
    upstream_sha: str = ROCKSDB_UPSTREAM_SHA
    abi_version: int = ABI_VERSION
    schema: str = BUILD_IDENTITY_SCHEMA
    engine: str = ENGINE_NAME

    def __post_init__(self) -> None:
        if _SHA256.fullmatch(self.patch_sha256) is None:
            raise ValueError("patch_sha256 must be exactly 64 lowercase hex characters")
        if _GIT_SHA.fullmatch(self.upstream_sha) is None:
            raise ValueError("upstream_sha must be exactly 40 lowercase hex characters")
        if isinstance(self.abi_version, bool) or self.abi_version < 1:
            raise ValueError("abi_version must be a positive integer")


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    """Encode one binary-safe ABI request without making business decisions."""

    try:
        return json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8", errors="strict")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise NativeProtocolError(
            "native request is not canonical JSON", cause=type(exc).__name__
        ) from exc


_CDLLFactory = Callable[..., Any]


class NativeABI:
    """One verified, process-local native library and its exact C ABI."""

    _HANDLE_OPERATIONS = (
        "put",
        "patch",
        "patch_multi",
        "mutation_replay",
        "get_latest",
        "get_inference_view",
        "get_policy_metadata",
        "get_projection_bundle",
        "begin_inference",
        "end_inference",
        "rebase",
        "delete",
        "compact",
        "snapshot",
        "trace",
        "ledger_apply",
        "ledger_snapshot",
    )
    # Explicitly pinned historical libraries still use the complete read path.
    _OPTIONAL_HANDLE_OPERATIONS = ("ledger_get", "ledger_owner_index", "ledger_owner_related")

    def __init__(
        self,
        *,
        library: Any,
        library_path: Path,
        expectation: NativeBuildExpectation,
    ) -> None:
        self._library = library
        self.library_path = library_path
        self.expectation = expectation
        self._bind_symbols()
        identity = self._call_global(self._build_identity, "build_identity")
        self.build_identity = self._validate_build_identity(identity)

    @classmethod
    def load(
        cls,
        library_path: str | os.PathLike[str],
        *,
        expectation: NativeBuildExpectation,
        cdll_factory: _CDLLFactory = ctypes.CDLL,
    ) -> "NativeABI":
        raw = os.fspath(library_path)
        path = Path(raw)
        if not path.is_absolute():
            raise NativeLibraryUnavailable(
                "native library path must be absolute", path=raw
            )
        try:
            resolved = path.resolve(strict=True)
        except OSError as exc:
            raise NativeLibraryUnavailable(
                "native library does not exist",
                path=raw,
                cause=type(exc).__name__,
            ) from exc
        if not resolved.is_file():
            raise NativeLibraryUnavailable(
                "native library path is not a regular file", path=str(resolved)
            )
        mode = int(getattr(ctypes, "RTLD_LOCAL", 0)) | int(
            getattr(os, "RTLD_NOW", 0)
        )
        try:
            library = cdll_factory(str(resolved), mode=mode)
        except OSError as exc:
            raise NativeLibraryUnavailable(
                "failed to load the RevKV native library",
                path=str(resolved),
                cause=type(exc).__name__,
            ) from exc
        return cls(
            library=library,
            library_path=resolved,
            expectation=expectation,
        )

    def _symbol(self, suffix: str) -> Any:
        name = f"revkv_native_{suffix}"
        try:
            return getattr(self._library, name)
        except AttributeError as exc:
            raise NativeABIMismatch(
                "native library is missing a required symbol",
                library_path=str(self.library_path),
                symbol=name,
            ) from exc

    def _bind_symbols(self) -> None:
        self._buffer_free = self._symbol("buffer_free")
        self._buffer_free.argtypes = [ctypes.POINTER(RevKVNativeBuffer)]
        self._buffer_free.restype = None

        self._build_identity = self._symbol("build_identity")
        self._build_identity.argtypes = [ctypes.POINTER(RevKVNativeBuffer)]
        self._build_identity.restype = ctypes.c_int

        self._open = self._symbol("open")
        self._open.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(RevKVNativeBuffer),
        ]
        self._open.restype = ctypes.c_int

        self._close = self._symbol("close")
        self._close.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(RevKVNativeBuffer),
        ]
        self._close.restype = ctypes.c_int

        self._operations: dict[str, Any] = {}
        for operation in self._HANDLE_OPERATIONS + self._OPTIONAL_HANDLE_OPERATIONS:
            if operation in self._OPTIONAL_HANDLE_OPERATIONS:
                function = getattr(self._library, f"revkv_native_{operation}", None)
                if function is None:
                    continue
            else:
                function = self._symbol(operation)
            function.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_size_t,
                ctypes.POINTER(RevKVNativeBuffer),
            ]
            function.restype = ctypes.c_int
            self._operations[operation] = function

    def supports(self, operation: str) -> bool:
        return operation in self._operations

    def _read_and_free(self, buffer: RevKVNativeBuffer, operation: str) -> Any:
        try:
            length = int(buffer.len)
            if length < 1:
                raise NativeProtocolError(
                    "native call returned an empty JSON buffer",
                    operation=operation,
                )
            if length > MAX_RESPONSE_BYTES:
                raise NativeProtocolError(
                    "native response exceeds the Python boundary limit",
                    operation=operation,
                    length=length,
                    maximum=MAX_RESPONSE_BYTES,
                )
            if not bool(buffer.data):
                raise NativeProtocolError(
                    "native call returned a null pointer with nonzero length",
                    operation=operation,
                    length=length,
                )
            encoded = ctypes.string_at(buffer.data, length)
            try:
                text = encoded.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise NativeProtocolError(
                    "native response is not valid UTF-8",
                    operation=operation,
                ) from exc
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise NativeProtocolError(
                    "native response is not valid JSON",
                    operation=operation,
                ) from exc
            if not isinstance(value, dict):
                raise NativeProtocolError(
                    "native response must be a JSON object",
                    operation=operation,
                    response_type=type(value).__name__,
                )
            # Both directions use exactly one representation.  Rejecting a
            # semantically equivalent but non-canonical response catches ABI
            # drift instead of silently normalizing it in Python.
            if canonical_json_bytes(value) != encoded:
                raise NativeProtocolError(
                    "native response is not canonical JSON",
                    operation=operation,
                )
            return value
        finally:
            self._buffer_free(ctypes.byref(buffer))

    @staticmethod
    def _payload_pointer(payload: bytes) -> tuple[Any, Any]:
        if not payload:
            return None, None
        storage = (ctypes.c_uint8 * len(payload)).from_buffer_copy(payload)
        return storage, ctypes.cast(storage, ctypes.POINTER(ctypes.c_uint8))

    def _raise_status(self, status: int, operation: str, payload: Any) -> None:
        if status == 0:
            return
        if status not in STATUS_ERROR_TYPES:
            raise NativeProtocolError(
                "native call returned an unknown ABI status",
                operation=operation,
                status=status,
            )
        if not isinstance(payload, Mapping):
            raise NativeProtocolError(
                "native error payload must be an object",
                operation=operation,
                status=status,
            )
        code = payload.get("code")
        message = payload.get("message")
        details = payload.get("details", {})
        if (
            not isinstance(code, str)
            or not code
            or not isinstance(message, str)
            or not message
            or not isinstance(details, Mapping)
        ):
            raise NativeProtocolError(
                "native error payload has an invalid shape",
                operation=operation,
                status=status,
            )
        error_type = STATUS_ERROR_TYPES.get(status, NativeCallError)
        raise error_type(
            message,
            status=status,
            native_code=code,
            details=details,
        )

    def _call_global(self, function: Any, operation: str) -> dict[str, Any]:
        output = RevKVNativeBuffer()
        status = int(function(ctypes.byref(output)))
        payload = self._read_and_free(output, operation)
        self._raise_status(status, operation, payload)
        return dict(payload)

    def _validate_build_identity(
        self, identity: Mapping[str, Any]
    ) -> dict[str, Any]:
        expected = self.expectation
        required = {
            "schema": expected.schema,
            "abi_version": expected.abi_version,
            "engine": expected.engine,
            "upstream_sha": expected.upstream_sha,
            "patch_sha256": expected.patch_sha256,
            "native_authority": True,
            "python_fallback": False,
        }
        required_types = {
            "schema": str,
            "abi_version": int,
            "engine": str,
            "upstream_sha": str,
            "patch_sha256": str,
            "native_authority": bool,
            "python_fallback": bool,
        }
        mismatches = {
            name: {"expected": value, "actual": identity.get(name)}
            for name, value in required.items()
            if type(identity.get(name)) is not required_types[name]
            or identity.get(name) != value
        }
        if mismatches:
            raise NativeABIMismatch(
                "native build identity does not match the pinned expectation",
                library_path=str(self.library_path),
                mismatches=mismatches,
            )
        return dict(identity)

    def open_handle(self, request: Mapping[str, Any]) -> tuple[ctypes.c_void_p, dict[str, Any]]:
        encoded = canonical_json_bytes(request)
        storage, pointer = self._payload_pointer(encoded)
        handle = ctypes.c_void_p()
        output = RevKVNativeBuffer()
        status = int(
            self._open(pointer, len(encoded), ctypes.byref(handle), ctypes.byref(output))
        )
        # Keep input storage alive until the native function has returned.
        del storage
        payload = self._read_and_free(output, "open")
        self._raise_status(status, "open", payload)
        if not handle.value:
            raise NativeProtocolError(
                "native open succeeded without returning a handle"
            )
        return handle, dict(payload)

    def call(
        self,
        handle: ctypes.c_void_p,
        operation: str,
        request: Mapping[str, Any],
    ) -> dict[str, Any]:
        if not handle.value:
            raise NativeStoreClosed("native store handle is closed")
        try:
            function = self._operations[operation]
        except KeyError as exc:
            raise ValueError(f"unsupported native operation: {operation}") from exc
        encoded = canonical_json_bytes(request)
        storage, pointer = self._payload_pointer(encoded)
        output = RevKVNativeBuffer()
        status = int(function(handle, pointer, len(encoded), ctypes.byref(output)))
        # Keep input storage alive until the native function has returned.
        del storage
        payload = self._read_and_free(output, operation)
        self._raise_status(status, operation, payload)
        return dict(payload)

    def close_handle(self, handle: ctypes.c_void_p) -> dict[str, Any]:
        if not handle.value:
            return {"closed": True, "idempotent": True}
        output = RevKVNativeBuffer()
        status = int(self._close(handle, ctypes.byref(output)))
        payload = self._read_and_free(output, "close")
        self._raise_status(status, "close", payload)
        return dict(payload)


__all__ = [
    "ABI_VERSION",
    "BUILD_IDENTITY_SCHEMA",
    "ENGINE_NAME",
    "MAX_RESPONSE_BYTES",
    "NativeABI",
    "NativeBuildExpectation",
    "ROCKSDB_UPSTREAM_SHA",
    "RevKVNativeBuffer",
    "canonical_json_bytes",
]
