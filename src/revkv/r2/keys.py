"""Binary RocksDB key encoding for the R2 versioned-document namespace.

The encoding deliberately does not use a printable separator such as ``/`` or
``:``.  Identifiers are strict UTF-8 strings, may contain either of those
characters, and may not contain U+0000.  A NUL terminator is therefore an
unambiguous component boundary.  For document-index keys the document bytes
appear directly after the tenant prefix, so RocksDB's byte ordering is exactly
the bytewise UTF-8 ordering promised by :func:`scan_documents`.

This module contains no RocksDB import and is safe to use in CPU-only tooling.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final


KEY_SCHEMA_VERSION: Final[int] = 1
KEYSPACE_PREFIX: Final[bytes] = b"\x00revkv\x00r2\x00v1\x00"

# A kind byte followed by NUL makes the prefixes self-delimiting and keeps all
# data keys out of the global metadata range.
BASE_PREFIX: Final[bytes] = KEYSPACE_PREFIX + b"B\x00"
DELTA_PREFIX: Final[bytes] = KEYSPACE_PREFIX + b"D\x00"
HEAD_PREFIX: Final[bytes] = KEYSPACE_PREFIX + b"H\x00"
DOCUMENT_INDEX_PREFIX: Final[bytes] = KEYSPACE_PREFIX + b"I\x00"
IDEMPOTENCY_PREFIX: Final[bytes] = KEYSPACE_PREFIX + b"Q\x00"
META_PREFIX: Final[bytes] = KEYSPACE_PREFIX + b"M\x00"

TENANT_ID_MAX_BYTES: Final[int] = 256
DOC_ID_MAX_BYTES: Final[int] = 256
REQUEST_ID_MAX_BYTES: Final[int] = 256
META_NAME_MAX_BYTES: Final[int] = 128
MAX_REVISION: Final[int] = (1 << 64) - 1


class KeyCodecError(ValueError):
    """Raised when an identifier or encoded R2 key violates the key schema."""


class KeyKind(str, Enum):
    BASE = "base"
    DELTA = "delta"
    HEAD = "head"
    DOCUMENT_INDEX = "document_index"
    IDEMPOTENCY = "idempotency"
    META = "meta"


@dataclass(frozen=True)
class DecodedDocumentKey:
    """Decoded identity shared by base, head, index, and delta keys."""

    tenant_id: str
    doc_id: str
    revision: int | None = None


def validate_identifier(value: str, *, name: str, max_bytes: int) -> str:
    """Validate one non-empty, NUL-free identifier without normalizing it.

    Returning the original string is intentional: callers can validate at a
    stricter configured limit before storing the identifier.  Key constructors
    then perform the same check at the on-disk schema limit and encode it using
    strict UTF-8.
    """

    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or max_bytes < 1
    ):
        raise KeyCodecError("max_bytes must be a positive integer")
    if not isinstance(value, str):
        raise KeyCodecError(f"{name} must be a string")
    if not value:
        raise KeyCodecError(f"{name} must not be empty")
    if "\x00" in value:
        raise KeyCodecError(f"{name} must not contain U+0000")
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise KeyCodecError(f"{name} must be valid Unicode encodable as UTF-8") from exc
    if len(encoded) > max_bytes:
        raise KeyCodecError(
            f"{name} is {len(encoded)} UTF-8 bytes; maximum is {max_bytes}"
        )
    return value


def _identifier_bytes(value: str, *, field: str, max_bytes: int) -> bytes:
    validated = validate_identifier(value, name=field, max_bytes=max_bytes)
    return validated.encode("utf-8", errors="strict")


def validate_tenant_id(value: str) -> bytes:
    """Validate a tenant namespace and return its exact UTF-8 bytes."""

    return _identifier_bytes(value, field="tenant_id", max_bytes=TENANT_ID_MAX_BYTES)


def validate_doc_id(value: str) -> bytes:
    """Validate a document identifier and return its exact UTF-8 bytes."""

    return _identifier_bytes(value, field="doc_id", max_bytes=DOC_ID_MAX_BYTES)


def validate_request_id(value: str) -> bytes:
    """Validate an idempotency request identifier and return its UTF-8 bytes."""

    return _identifier_bytes(value, field="request_id", max_bytes=REQUEST_ID_MAX_BYTES)


def validate_meta_name(value: str) -> bytes:
    return _identifier_bytes(value, field="meta_name", max_bytes=META_NAME_MAX_BYTES)


def _terminated(value: bytes) -> bytes:
    # _identifier_bytes has already established that NUL cannot occur in value.
    return value + b"\x00"


def _document_suffix(tenant_id: str, doc_id: str) -> bytes:
    return _terminated(validate_tenant_id(tenant_id)) + _terminated(
        validate_doc_id(doc_id)
    )


def revision_bytes(revision: int) -> bytes:
    """Encode a positive immutable revision as fixed-width unsigned big endian."""

    if isinstance(revision, bool) or not isinstance(revision, int):
        raise KeyCodecError("revision must be an integer")
    if revision < 1 or revision > MAX_REVISION:
        raise KeyCodecError(f"revision must be in [1, {MAX_REVISION}]")
    return revision.to_bytes(8, byteorder="big", signed=False)


def decode_revision(value: bytes) -> int:
    if not isinstance(value, bytes) or len(value) != 8:
        raise KeyCodecError("encoded revision must be exactly 8 bytes")
    revision = int.from_bytes(value, byteorder="big", signed=False)
    if revision < 1:
        raise KeyCodecError("encoded revision must be positive")
    return revision


def base_key(tenant_id: str, doc_id: str) -> bytes:
    return BASE_PREFIX + _document_suffix(tenant_id, doc_id)


def delta_key(tenant_id: str, doc_id: str, revision: int) -> bytes:
    return DELTA_PREFIX + _document_suffix(tenant_id, doc_id) + revision_bytes(revision)


def delta_document_prefix(tenant_id: str, doc_id: str) -> bytes:
    """Return the exact prefix shared by every delta of one document."""

    return DELTA_PREFIX + _document_suffix(tenant_id, doc_id)


def head_key(tenant_id: str, doc_id: str) -> bytes:
    return HEAD_PREFIX + _document_suffix(tenant_id, doc_id)


def document_index_key(tenant_id: str, doc_id: str) -> bytes:
    return DOCUMENT_INDEX_PREFIX + _document_suffix(tenant_id, doc_id)


def document_index_prefix(tenant_id: str) -> bytes:
    """Return the exact RocksDB scan prefix for one tenant's documents."""

    return DOCUMENT_INDEX_PREFIX + _terminated(validate_tenant_id(tenant_id))


def prefix_upper_bound(prefix: bytes) -> bytes:
    """Return the smallest byte string strictly above every key with ``prefix``.

    R2's public prefixes always contain a byte below 0xff, but this helper is
    total for arbitrary non-empty byte strings so callers cannot accidentally
    construct an unbounded RocksDB range.
    """

    if not isinstance(prefix, bytes) or not prefix:
        raise KeyCodecError("prefix must be non-empty bytes")
    mutable = bytearray(prefix)
    for index in range(len(mutable) - 1, -1, -1):
        if mutable[index] != 0xFF:
            mutable[index] += 1
            return bytes(mutable[: index + 1])
    raise KeyCodecError("all-0xff prefix has no finite upper bound")


def document_index_bounds(tenant_id: str) -> tuple[bytes, bytes]:
    lower = document_index_prefix(tenant_id)
    return lower, prefix_upper_bound(lower)


def idempotency_key(tenant_id: str, request_id: str) -> bytes:
    """Encode the global-per-tenant idempotency identity.

    ``doc_id`` is intentionally absent: the R2 contract binds
    ``(tenant_id, request_id)`` to exactly one canonical request.
    """

    return (
        IDEMPOTENCY_PREFIX
        + _terminated(validate_tenant_id(tenant_id))
        + _terminated(validate_request_id(request_id))
    )


def meta_key(name: str) -> bytes:
    """Encode a global R2 metadata key."""

    return META_PREFIX + _terminated(validate_meta_name(name))


def schema_version_key() -> bytes:
    return meta_key("schema-version")


def _decode_utf8_component(raw: bytes, field: str) -> str:
    if not raw:
        raise KeyCodecError(f"encoded {field} must not be empty")
    try:
        value = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise KeyCodecError(f"encoded {field} is not valid UTF-8") from exc
    # Re-run the public validation to enforce byte limits and NUL constraints.
    if field == "tenant_id":
        validate_tenant_id(value)
    elif field == "doc_id":
        validate_doc_id(value)
    elif field == "request_id":
        validate_request_id(value)
    elif field == "meta_name":
        validate_meta_name(value)
    else:  # pragma: no cover - internal programming error guard
        raise AssertionError(f"unknown identifier field: {field}")
    return value


def _parse_terminated_components(payload: bytes, *, count: int) -> list[bytes]:
    if not isinstance(payload, bytes):
        raise KeyCodecError("key must be bytes")
    parts = payload.split(b"\x00")
    if len(parts) != count + 1 or parts[-1] != b"":
        raise KeyCodecError("key has malformed or ambiguous identifier boundaries")
    if any(not part for part in parts[:-1]):
        raise KeyCodecError("key contains an empty identifier")
    return parts[:-1]


def _parse_document_key(key: bytes, prefix: bytes) -> DecodedDocumentKey:
    if not isinstance(key, bytes) or not key.startswith(prefix):
        raise KeyCodecError("key has the wrong R2 record prefix")
    tenant_raw, doc_raw = _parse_terminated_components(key[len(prefix) :], count=2)
    return DecodedDocumentKey(
        tenant_id=_decode_utf8_component(tenant_raw, "tenant_id"),
        doc_id=_decode_utf8_component(doc_raw, "doc_id"),
    )


def parse_base_key(key: bytes) -> tuple[str, str]:
    decoded = _parse_document_key(key, BASE_PREFIX)
    return decoded.tenant_id, decoded.doc_id


def parse_head_key(key: bytes) -> tuple[str, str]:
    decoded = _parse_document_key(key, HEAD_PREFIX)
    return decoded.tenant_id, decoded.doc_id


def parse_document_index_key(key: bytes) -> tuple[str, str]:
    decoded = _parse_document_key(key, DOCUMENT_INDEX_PREFIX)
    return decoded.tenant_id, decoded.doc_id


def parse_delta_key(key: bytes) -> tuple[str, str, int]:
    if not isinstance(key, bytes) or not key.startswith(DELTA_PREFIX):
        raise KeyCodecError("key has the wrong R2 delta prefix")
    payload = key[len(DELTA_PREFIX) :]
    if len(payload) < 12:  # one byte each for two IDs plus two NULs and 8-byte revision
        raise KeyCodecError("delta key is truncated")
    document_part, revision_part = payload[:-8], payload[-8:]
    tenant_raw, doc_raw = _parse_terminated_components(document_part, count=2)
    return (
        _decode_utf8_component(tenant_raw, "tenant_id"),
        _decode_utf8_component(doc_raw, "doc_id"),
        decode_revision(revision_part),
    )


def parse_idempotency_key(key: bytes) -> tuple[str, str]:
    if not isinstance(key, bytes) or not key.startswith(IDEMPOTENCY_PREFIX):
        raise KeyCodecError("key has the wrong R2 idempotency prefix")
    tenant_raw, request_raw = _parse_terminated_components(
        key[len(IDEMPOTENCY_PREFIX) :], count=2
    )
    return (
        _decode_utf8_component(tenant_raw, "tenant_id"),
        _decode_utf8_component(request_raw, "request_id"),
    )


def parse_meta_key(key: bytes) -> str:
    if not isinstance(key, bytes) or not key.startswith(META_PREFIX):
        raise KeyCodecError("key has the wrong R2 metadata prefix")
    (name_raw,) = _parse_terminated_components(key[len(META_PREFIX) :], count=1)
    return _decode_utf8_component(name_raw, "meta_name")


__all__ = [
    "BASE_PREFIX",
    "DELTA_PREFIX",
    "DOC_ID_MAX_BYTES",
    "DOCUMENT_INDEX_PREFIX",
    "DecodedDocumentKey",
    "HEAD_PREFIX",
    "IDEMPOTENCY_PREFIX",
    "KEYSPACE_PREFIX",
    "KEY_SCHEMA_VERSION",
    "KeyCodecError",
    "KeyKind",
    "MAX_REVISION",
    "META_PREFIX",
    "REQUEST_ID_MAX_BYTES",
    "TENANT_ID_MAX_BYTES",
    "base_key",
    "decode_revision",
    "delta_key",
    "delta_document_prefix",
    "document_index_bounds",
    "document_index_key",
    "document_index_prefix",
    "head_key",
    "idempotency_key",
    "meta_key",
    "parse_base_key",
    "parse_delta_key",
    "parse_document_index_key",
    "parse_head_key",
    "parse_idempotency_key",
    "parse_meta_key",
    "prefix_upper_bound",
    "revision_bytes",
    "schema_version_key",
    "validate_doc_id",
    "validate_identifier",
    "validate_meta_name",
    "validate_request_id",
    "validate_tenant_id",
]
