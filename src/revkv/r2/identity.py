"""Canonical document, prompt, and metadata-only cache identities for R2.

Nothing in this module captures or persists a model KV payload.  A cache
descriptor is only an auditable statement about an identity and its current
validity.  In particular, no cross-revision transition is automatically valid.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from .keys import MAX_REVISION, validate_doc_id, validate_tenant_id


DOCUMENT_REVISION_REF_SCHEMA = "revkv.r2.document-revision-ref.v1"
PROMPT_EXECUTION_IDENTITY_SCHEMA = "revkv.r2.prompt-execution-identity.v1"
CACHE_DESCRIPTOR_SCHEMA = "revkv.r2.cache-descriptor.v1"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class IdentityError(ValueError):
    """Raised when an identity is incomplete, ambiguous, or non-canonical."""


class PromptRepresentation(str, Enum):
    FULL_LATEST = "FULL_LATEST"
    BASE_PLUS_LATEST_UPDATE = "BASE_PLUS_LATEST_UPDATE"
    CURRENT_AT_END = "CURRENT_AT_END"


class CacheValidity(str, Enum):
    VALID = "VALID"
    NEEDS_REVALIDATION = "NEEDS_REVALIDATION"
    INVALID = "INVALID"


def canonical_json_bytes(value: Any) -> bytes:
    """Encode a JSON value with the canonical R2 hashing representation."""

    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise IdentityError("identity material must be finite JSON data") from exc
    return text.encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def bytes_sha256(value: bytes) -> str:
    if not isinstance(value, bytes):
        raise IdentityError("hash input must be bytes")
    return hashlib.sha256(value).hexdigest()


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    values = _validate_token_ids(token_ids)
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def _validate_token_ids(token_ids: Sequence[int]) -> list[int]:
    if isinstance(token_ids, (str, bytes, bytearray)) or not isinstance(
        token_ids, Sequence
    ):
        raise IdentityError("prompt token IDs must be a sequence")
    values = list(token_ids)
    if not values:
        raise IdentityError("prompt token IDs must not be empty")
    if not all(
        isinstance(token, int) and not isinstance(token, bool) and token >= 0
        for token in values
    ):
        raise IdentityError("prompt token IDs must be non-negative integers")
    return values


def _sha256_hex(value: str, field: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise IdentityError(f"{field} must be a lowercase SHA-256 hex string")
    return value


def _label(value: str, field: str, *, max_bytes: int = 512) -> str:
    if not isinstance(value, str) or not value:
        raise IdentityError(f"{field} must be a non-empty string")
    if "\x00" in value:
        raise IdentityError(f"{field} must not contain U+0000")
    try:
        encoded = value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise IdentityError(f"{field} must be encodable as UTF-8") from exc
    if len(encoded) > max_bytes:
        raise IdentityError(f"{field} exceeds {max_bytes} UTF-8 bytes")
    return value


def _positive_revision(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IdentityError("revision must be an integer")
    if value < 1 or value > MAX_REVISION:
        raise IdentityError(f"revision must be in [1, {MAX_REVISION}]")
    return value


@dataclass(frozen=True)
class DocumentRevisionRef:
    """An immutable content-addressed document revision."""

    tenant_id: str
    doc_id: str
    revision: int
    content_sha256: str

    def __post_init__(self) -> None:
        try:
            validate_tenant_id(self.tenant_id)
            validate_doc_id(self.doc_id)
        except ValueError as exc:
            raise IdentityError(str(exc)) from exc
        _positive_revision(self.revision)
        _sha256_hex(self.content_sha256, "content_sha256")

    @classmethod
    def from_content(
        cls, *, tenant_id: str, doc_id: str, revision: int, content_utf8: bytes
    ) -> "DocumentRevisionRef":
        if not isinstance(content_utf8, bytes):
            raise IdentityError("content_utf8 must be bytes")
        try:
            content_utf8.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise IdentityError("content_utf8 must contain valid UTF-8") from exc
        return cls(
            tenant_id=tenant_id,
            doc_id=doc_id,
            revision=revision,
            content_sha256=bytes_sha256(content_utf8),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DocumentRevisionRef":
        if not isinstance(value, Mapping):
            raise IdentityError("document revision identity must be an object")
        if value.get("schema") not in {None, DOCUMENT_REVISION_REF_SCHEMA}:
            raise IdentityError("unsupported DocumentRevisionRef schema")
        required = {"tenant_id", "doc_id", "revision", "content_sha256"}
        if required - set(value):
            raise IdentityError("document revision identity is missing required fields")
        extra = set(value) - required - {"schema"}
        if extra:
            raise IdentityError(
                "document revision identity has unknown fields: "
                f"{sorted(map(str, extra))}"
            )
        return cls(
            tenant_id=value["tenant_id"],
            doc_id=value["doc_id"],
            revision=value["revision"],
            content_sha256=value["content_sha256"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": DOCUMENT_REVISION_REF_SCHEMA,
            "tenant_id": self.tenant_id,
            "doc_id": self.doc_id,
            "revision": self.revision,
            "content_sha256": self.content_sha256,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    @property
    def identity_sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class PromptExecutionIdentity:
    """Exact, reproducible identity of one final model prompt execution.

    The prompt and token lists themselves remain in their owned evidence; this
    identity retains complete hashes plus every setting that can change token
    construction.  ``model_identity_sha256`` may be the fixed local content
    manifest identity when an immutable upstream model revision is unavailable.
    """

    document_ref: DocumentRevisionRef
    representation: PromptRepresentation
    prompt_text_sha256: str
    prompt_token_ids_sha256: str
    prompt_token_count: int
    model_identity_sha256: str
    tokenizer_identity_sha256: str
    chat_template_sha256: str
    model_runtime: str
    model_runtime_version: str
    tokenizer_runtime_version: str
    thinking_enabled: bool
    normalization_signature_sha256: str
    special_token_settings_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.document_ref, DocumentRevisionRef):
            raise IdentityError("document_ref must be a DocumentRevisionRef")
        try:
            representation = PromptRepresentation(self.representation)
        except (TypeError, ValueError) as exc:
            raise IdentityError("unsupported prompt representation") from exc
        object.__setattr__(self, "representation", representation)
        for field in (
            "prompt_text_sha256",
            "prompt_token_ids_sha256",
            "model_identity_sha256",
            "tokenizer_identity_sha256",
            "chat_template_sha256",
            "normalization_signature_sha256",
            "special_token_settings_sha256",
        ):
            _sha256_hex(getattr(self, field), field)
        if (
            isinstance(self.prompt_token_count, bool)
            or not isinstance(self.prompt_token_count, int)
            or self.prompt_token_count < 1
        ):
            raise IdentityError("prompt_token_count must be a positive integer")
        _label(self.model_runtime, "model_runtime")
        _label(self.model_runtime_version, "model_runtime_version")
        _label(self.tokenizer_runtime_version, "tokenizer_runtime_version")
        if not isinstance(self.thinking_enabled, bool):
            raise IdentityError("thinking_enabled must be boolean")

    @classmethod
    def from_material(
        cls,
        *,
        document_ref: DocumentRevisionRef,
        representation: PromptRepresentation | str,
        prompt_text: str,
        prompt_token_ids: Sequence[int],
        model_identity_sha256: str,
        tokenizer_identity_sha256: str,
        chat_template_sha256: str,
        model_runtime: str,
        model_runtime_version: str,
        tokenizer_runtime_version: str,
        thinking_enabled: bool,
        normalization_settings: Mapping[str, Any],
        special_token_settings: Mapping[str, Any],
    ) -> "PromptExecutionIdentity":
        if not isinstance(prompt_text, str) or not prompt_text:
            raise IdentityError("prompt_text must be a non-empty string")
        try:
            prompt_bytes = prompt_text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise IdentityError("prompt_text must be encodable as UTF-8") from exc
        tokens = _validate_token_ids(prompt_token_ids)
        if not isinstance(normalization_settings, Mapping):
            raise IdentityError("normalization_settings must be an object")
        if not isinstance(special_token_settings, Mapping):
            raise IdentityError("special_token_settings must be an object")
        try:
            prompt_representation = PromptRepresentation(representation)
        except (TypeError, ValueError) as exc:
            raise IdentityError("unsupported prompt representation") from exc
        return cls(
            document_ref=document_ref,
            representation=prompt_representation,
            prompt_text_sha256=bytes_sha256(prompt_bytes),
            prompt_token_ids_sha256=token_ids_sha256(tokens),
            prompt_token_count=len(tokens),
            model_identity_sha256=model_identity_sha256,
            tokenizer_identity_sha256=tokenizer_identity_sha256,
            chat_template_sha256=chat_template_sha256,
            model_runtime=model_runtime,
            model_runtime_version=model_runtime_version,
            tokenizer_runtime_version=tokenizer_runtime_version,
            thinking_enabled=thinking_enabled,
            normalization_signature_sha256=canonical_sha256(
                dict(normalization_settings)
            ),
            special_token_settings_sha256=canonical_sha256(
                dict(special_token_settings)
            ),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PromptExecutionIdentity":
        if not isinstance(value, Mapping):
            raise IdentityError("prompt execution identity must be an object")
        if value.get("schema") not in {None, PROMPT_EXECUTION_IDENTITY_SCHEMA}:
            raise IdentityError("unsupported PromptExecutionIdentity schema")
        document_value = value.get("document_ref")
        if not isinstance(document_value, Mapping):
            raise IdentityError("prompt execution identity lacks document_ref")
        field_names = (
            "representation",
            "prompt_text_sha256",
            "prompt_token_ids_sha256",
            "prompt_token_count",
            "model_identity_sha256",
            "tokenizer_identity_sha256",
            "chat_template_sha256",
            "model_runtime",
            "model_runtime_version",
            "tokenizer_runtime_version",
            "thinking_enabled",
            "normalization_signature_sha256",
            "special_token_settings_sha256",
        )
        missing = [field for field in field_names if field not in value]
        if missing:
            raise IdentityError(f"prompt execution identity is missing: {missing}")
        allowed = {"schema", "document_ref", *field_names}
        extra = set(value) - allowed
        if extra:
            raise IdentityError(
                "prompt execution identity has unknown fields: "
                f"{sorted(map(str, extra))}"
            )
        return cls(
            document_ref=DocumentRevisionRef.from_dict(document_value),
            **{field: value[field] for field in field_names},
        )

    @property
    def document(self) -> DocumentRevisionRef:
        """Readable alias for integrations that call the reference document."""

        return self.document_ref

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PROMPT_EXECUTION_IDENTITY_SCHEMA,
            "document_ref": self.document_ref.to_dict(),
            "representation": self.representation.value,
            "prompt_text_sha256": self.prompt_text_sha256,
            "prompt_token_ids_sha256": self.prompt_token_ids_sha256,
            "prompt_token_count": self.prompt_token_count,
            "model_identity_sha256": self.model_identity_sha256,
            "tokenizer_identity_sha256": self.tokenizer_identity_sha256,
            "chat_template_sha256": self.chat_template_sha256,
            "model_runtime": self.model_runtime,
            "model_runtime_version": self.model_runtime_version,
            "tokenizer_runtime_version": self.tokenizer_runtime_version,
            "thinking_enabled": self.thinking_enabled,
            "normalization_signature_sha256": self.normalization_signature_sha256,
            "special_token_settings_sha256": self.special_token_settings_sha256,
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    @property
    def identity_sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


@dataclass(frozen=True)
class CacheDescriptor:
    """Metadata-only description of a possible future external KV entry."""

    prompt_identity: PromptExecutionIdentity
    validity: CacheValidity = CacheValidity.VALID
    kv_payload_present: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.prompt_identity, PromptExecutionIdentity):
            raise IdentityError(
                "prompt_identity must be a PromptExecutionIdentity"
            )
        try:
            validity = CacheValidity(self.validity)
        except (TypeError, ValueError) as exc:
            raise IdentityError("unsupported cache validity") from exc
        object.__setattr__(self, "validity", validity)
        if self.kv_payload_present is not False:
            raise IdentityError("R2 cache descriptors cannot contain or claim a KV payload")

    @property
    def document_ref(self) -> DocumentRevisionRef:
        return self.prompt_identity.document_ref

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CACHE_DESCRIPTOR_SCHEMA,
            "prompt_identity": self.prompt_identity.to_dict(),
            "validity": self.validity.value,
            "kv_payload_present": False,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CacheDescriptor":
        if not isinstance(value, Mapping):
            raise IdentityError("cache descriptor must be an object")
        if value.get("schema") not in {None, CACHE_DESCRIPTOR_SCHEMA}:
            raise IdentityError("unsupported CacheDescriptor schema")
        identity = value.get("prompt_identity")
        if not isinstance(identity, Mapping):
            raise IdentityError("cache descriptor lacks prompt_identity")
        if value.get("kv_payload_present") is not False:
            raise IdentityError("R2 cache descriptor must say kv_payload_present=false")
        allowed = {"schema", "prompt_identity", "validity", "kv_payload_present"}
        extra = set(value) - allowed
        if extra:
            raise IdentityError(
                f"cache descriptor has unknown fields: {sorted(map(str, extra))}"
            )
        return cls(
            prompt_identity=PromptExecutionIdentity.from_dict(identity),
            validity=value.get("validity"),
            kv_payload_present=False,
        )

    @property
    def identity_sha256(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class CacheCompatibility:
    validity: CacheValidity
    reason: str

    @property
    def reusable(self) -> bool:
        return self.validity is CacheValidity.VALID


def assess_cache_compatibility(
    descriptor: CacheDescriptor,
    requested: PromptExecutionIdentity,
    *,
    cross_revision: CacheValidity = CacheValidity.NEEDS_REVALIDATION,
) -> CacheCompatibility:
    """Fail closed when considering metadata from a possible external cache.

    Exact prompt identities may be valid.  A different representation, model,
    template, tokenizer/settings signature, text, or tokens is invalid even at
    the same revision.  A different immutable revision can only be
    ``NEEDS_REVALIDATION`` (the default) or ``INVALID``; it is never promoted
    merely because an edit was small.
    """

    if not isinstance(descriptor, CacheDescriptor):
        raise IdentityError("descriptor must be a CacheDescriptor")
    if not isinstance(requested, PromptExecutionIdentity):
        raise IdentityError("requested must be a PromptExecutionIdentity")
    try:
        cross_revision = CacheValidity(cross_revision)
    except (TypeError, ValueError) as exc:
        raise IdentityError("unsupported cross-revision disposition") from exc
    if cross_revision is CacheValidity.VALID:
        raise IdentityError("cross-revision cache use cannot default to VALID")

    if descriptor.validity is CacheValidity.INVALID:
        return CacheCompatibility(CacheValidity.INVALID, "descriptor_marked_invalid")

    cached = descriptor.prompt_identity
    if cached == requested:
        if descriptor.validity is CacheValidity.VALID:
            return CacheCompatibility(CacheValidity.VALID, "exact_identity_match")
        return CacheCompatibility(
            CacheValidity.NEEDS_REVALIDATION,
            "exact_identity_but_descriptor_requires_revalidation",
        )

    cached_doc = cached.document_ref
    requested_doc = requested.document_ref
    if (cached_doc.tenant_id, cached_doc.doc_id) != (
        requested_doc.tenant_id,
        requested_doc.doc_id,
    ):
        return CacheCompatibility(CacheValidity.INVALID, "different_document_identity")

    if cached_doc.revision == requested_doc.revision:
        if cached_doc.content_sha256 != requested_doc.content_sha256:
            return CacheCompatibility(
                CacheValidity.INVALID,
                "same_revision_with_different_content_hash",
            )
        return CacheCompatibility(
            CacheValidity.INVALID,
            "same_revision_but_prompt_execution_identity_differs",
        )

    return CacheCompatibility(cross_revision, "cross_revision_not_automatically_reusable")


def cache_validity_for(
    descriptor: CacheDescriptor,
    requested: PromptExecutionIdentity,
    *,
    cross_revision: CacheValidity = CacheValidity.NEEDS_REVALIDATION,
) -> CacheValidity:
    return assess_cache_compatibility(
        descriptor, requested, cross_revision=cross_revision
    ).validity


# Descriptive compatibility alias retained for callers that use "evaluate"
# terminology.  It returns the complete decision (including the audit reason),
# while cache_validity_for returns only the enum.
evaluate_cache_compatibility = assess_cache_compatibility


__all__ = [
    "CACHE_DESCRIPTOR_SCHEMA",
    "DOCUMENT_REVISION_REF_SCHEMA",
    "PROMPT_EXECUTION_IDENTITY_SCHEMA",
    "CacheCompatibility",
    "CacheDescriptor",
    "CacheValidity",
    "DocumentRevisionRef",
    "IdentityError",
    "PromptExecutionIdentity",
    "PromptRepresentation",
    "assess_cache_compatibility",
    "bytes_sha256",
    "cache_validity_for",
    "canonical_json_bytes",
    "canonical_sha256",
    "evaluate_cache_compatibility",
    "token_ids_sha256",
]
