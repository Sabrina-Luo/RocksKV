"""Model-neutral runtime and external-KV cache identity contracts.

The native service stores a ``compute_signature`` with every cache owner.  A
model name is not a sufficient signature: two checkpoints with the same name
can have different weights, and equal weights can still be unsafe to share
when tokenization, rendering, execution profile, or KV layout differs.  This
module derives the standard attention geometry used by vLLM/DaseR and builds a
fail-closed identity over every one of those inputs.

It deliberately has no transformers, torch, or GPU dependency.  Qualification
runners can therefore validate a downloaded model before reserving a GPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence


class RuntimeCompatibilityError(ValueError):
    """A model/runtime cannot safely participate in the external-KV path."""


_HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DTYPE_ALIASES = {
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "torch.bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "torch.float16": "float16",
    "fp32": "float32",
    "float32": "float32",
    "torch.float32": "float32",
    "fp8": "float8",
    "float8": "float8",
    "uint8": "uint8",
}
_DTYPE_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "float8": 1,
    "uint8": 1,
}
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "chat_template.jinja",
)
MODEL_CONTENT_MANIFEST_SCHEMA = "rockskv.model-content-manifest.v1"
RENDERER_SOURCE_MANIFEST_SCHEMA = "rockskv.renderer-source-manifest.v1"
RUNTIME_IDENTITY_ARTIFACT_SCHEMA = "rockskv.runtime-identity-artifact.v1"
RUNTIME_IDENTITY_PROOF_SCHEMA = "rockskv.runtime-identity-proof.v1"
POSITION_ENCODING_IDENTITY_SCHEMA = "rockskv.position-encoding-identity.v1"
_MAX_IDENTITY_ARTIFACT_BYTES = 16 * 1024 * 1024


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RuntimeCompatibilityError(
            "runtime identity contains a non-canonical JSON value"
        ) from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_object(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise RuntimeCompatibilityError(
                f"runtime identity artifact repeats JSON key {key!r}"
            )
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise RuntimeCompatibilityError(
        f"runtime identity artifact contains non-finite number {value!r}"
    )


def _safe_relative_path(value: Any, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RuntimeCompatibilityError(f"{label} must be non-empty NUL-free text")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or relative.as_posix() != value
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise RuntimeCompatibilityError(f"{label} is not a safe relative path")
    return relative


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeCompatibilityError(f"{label} must be a non-negative integer")
    return value


def _stable_file_row(root: Path, relative: PurePosixPath, label: str) -> dict[str, Any]:
    path = root.joinpath(*relative.parts)
    if path.is_symlink() or not path.is_file():
        raise RuntimeCompatibilityError(f"{label} is absent, symlinked, or non-regular")
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise RuntimeCompatibilityError(f"{label} escapes its declared root") from exc
    before = path.stat()
    digest = _sha256_file(path)
    after = path.stat()
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    after_identity = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if before_identity != after_identity:
        raise RuntimeCompatibilityError(f"{label} changed while it was hashed")
    return {
        "path": relative.as_posix(),
        "size_bytes": after.st_size,
        "sha256": digest,
    }


def _manifest_from_rows(schema: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    normalized = [dict(row) for row in rows]
    return {
        "schema": schema,
        "files": normalized,
        "file_count": len(normalized),
        "total_size_bytes": sum(int(row["size_bytes"]) for row in normalized),
        "files_sha256": _sha256_bytes(_canonical_json_bytes(normalized)),
    }


def model_content_manifest(model_dir: Path) -> dict[str, Any]:
    """Hash the exact regular-file set below one resolved local model root."""

    root = Path(model_dir).expanduser().resolve(strict=True)
    if not root.is_dir() or root.is_symlink():
        raise RuntimeCompatibilityError("resolved model root must be a real directory")
    relatives: list[PurePosixPath] = []
    for candidate in root.rglob("*"):
        if candidate.is_symlink():
            raise RuntimeCompatibilityError(
                f"model tree contains a symlink: {candidate}"
            )
        if candidate.is_file():
            relatives.append(PurePosixPath(candidate.relative_to(root).as_posix()))
        elif not candidate.is_dir():
            raise RuntimeCompatibilityError(
                f"model tree contains a non-regular entry: {candidate}"
            )
    if not relatives:
        raise RuntimeCompatibilityError("model tree contains no regular files")
    rows = [
        _stable_file_row(root, relative, f"model file {relative.as_posix()}")
        for relative in sorted(relatives, key=lambda value: value.as_posix())
    ]
    return _manifest_from_rows(MODEL_CONTENT_MANIFEST_SCHEMA, rows)


def _selected_file_manifest(
    root: Path, relative_paths: Sequence[str], *, schema: str, label: str
) -> dict[str, Any]:
    resolved_root = Path(root).expanduser().resolve(strict=True)
    if not resolved_root.is_dir() or resolved_root.is_symlink():
        raise RuntimeCompatibilityError(f"{label} root must be a real directory")
    relatives = [
        _safe_relative_path(value, f"{label} path") for value in relative_paths
    ]
    if not relatives:
        raise RuntimeCompatibilityError(f"{label} must bind at least one source file")
    names = [relative.as_posix() for relative in relatives]
    if len(names) != len(set(names)):
        raise RuntimeCompatibilityError(f"{label} repeats a source file")
    rows = [
        _stable_file_row(
            resolved_root, relative, f"{label} file {relative.as_posix()}"
        )
        for relative in sorted(relatives, key=lambda value: value.as_posix())
    ]
    return _manifest_from_rows(schema, rows)


def _verify_file_manifest(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    schema: str,
    label: str,
    exact_file_set: bool,
) -> dict[str, Any]:
    if not isinstance(manifest, Mapping) or manifest.get("schema") != schema:
        raise RuntimeCompatibilityError(f"{label} schema is unsupported")
    rows = manifest.get("files")
    if not isinstance(rows, list) or not rows:
        raise RuntimeCompatibilityError(f"{label} has no file rows")
    if manifest.get("file_count") != len(rows):
        raise RuntimeCompatibilityError(f"{label} file_count mismatch")
    expected_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping) or set(raw_row) != {
            "path",
            "size_bytes",
            "sha256",
        }:
            raise RuntimeCompatibilityError(f"{label} row {index} is malformed")
        relative = _safe_relative_path(raw_row.get("path"), f"{label} row {index} path")
        relative_text = relative.as_posix()
        if relative_text in seen:
            raise RuntimeCompatibilityError(f"{label} repeats {relative_text}")
        seen.add(relative_text)
        expected_rows.append(
            {
                "path": relative_text,
                "size_bytes": _nonnegative_int(
                    raw_row.get("size_bytes"), f"{label} {relative_text} size_bytes"
                ),
                "sha256": _require_sha256(
                    str(raw_row.get("sha256", "")), f"{label} {relative_text} sha256"
                ),
            }
        )
    if expected_rows != sorted(expected_rows, key=lambda row: row["path"]):
        raise RuntimeCompatibilityError(f"{label} rows must be path-sorted")
    expected_total = sum(row["size_bytes"] for row in expected_rows)
    if manifest.get("total_size_bytes") != expected_total:
        raise RuntimeCompatibilityError(f"{label} total_size_bytes mismatch")
    expected_digest = _sha256_bytes(_canonical_json_bytes(expected_rows))
    if manifest.get("files_sha256") != expected_digest:
        raise RuntimeCompatibilityError(f"{label} rows do not self-hash")

    resolved_root = Path(root).expanduser().resolve(strict=True)
    observed_rows = [
        _stable_file_row(
            resolved_root,
            PurePosixPath(row["path"]),
            f"{label} file {row['path']}",
        )
        for row in expected_rows
    ]
    if observed_rows != expected_rows:
        raise RuntimeCompatibilityError(f"{label} differs from local resolved files")
    if exact_file_set:
        actual_files: set[str] = set()
        for candidate in resolved_root.rglob("*"):
            if candidate.is_symlink():
                raise RuntimeCompatibilityError(
                    f"{label} tree contains a symlink: {candidate}"
                )
            if candidate.is_file():
                actual_files.add(candidate.relative_to(resolved_root).as_posix())
            elif not candidate.is_dir():
                raise RuntimeCompatibilityError(
                    f"{label} tree contains a non-regular entry: {candidate}"
                )
        if actual_files != seen:
            raise RuntimeCompatibilityError(
                f"{label} exact file set mismatch: "
                f"missing={sorted(seen - actual_files)}, "
                f"extra={sorted(actual_files - seen)}"
            )
    return _manifest_from_rows(schema, observed_rows)


def _require_sha256(value: str, label: str) -> str:
    if not isinstance(value, str) or _HEX_SHA256.fullmatch(value) is None:
        raise RuntimeCompatibilityError(f"{label} must be 64 lowercase hex")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RuntimeCompatibilityError(f"{label} must be a positive integer")
    return int(value)


def _optional_positive_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, label)


def _config_integer(
    config: Mapping[str, Any], names: Sequence[str], label: str
) -> int:
    found = [(name, config[name]) for name in names if name in config]
    if not found:
        raise RuntimeCompatibilityError(
            f"model config omits {label}; checked {', '.join(names)}"
        )
    parsed = [_positive_int(value, f"config.{name}") for name, value in found]
    if len(set(parsed)) != 1:
        raise RuntimeCompatibilityError(
            f"model config has conflicting aliases for {label}: {found!r}"
        )
    return parsed[0]


def normalize_dtype(value: str) -> str:
    """Return a stable dtype spelling with an explicit byte width."""

    if not isinstance(value, str) or not value.strip():
        raise RuntimeCompatibilityError("KV dtype must be non-empty text")
    normalized = _DTYPE_ALIASES.get(value.strip().lower())
    if normalized is None:
        raise RuntimeCompatibilityError(f"unsupported KV dtype: {value!r}")
    return normalized


@dataclass(frozen=True)
class ModelLayout:
    """Normalized standard-attention KV geometry for one runtime."""

    model_type: str
    architectures: tuple[str, ...]
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    kv_dtype: str
    bytes_per_element: int
    block_tokens: int
    tensor_parallel_size: int
    kv_heads_per_rank: int
    kv_head_replication_factor: int
    logical_kv_bytes_per_token: int
    physical_kv_bytes_per_token_all_ranks: int
    local_slot_size_bytes: int
    cache_layout: str
    max_position_embeddings: int | None
    sliding_window: int | None
    rope_theta: int | float | None
    rope_scaling: Any
    quantization: Any

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "kv_dtype": self.kv_dtype,
            "bytes_per_element": self.bytes_per_element,
            "block_tokens": self.block_tokens,
            "tensor_parallel_size": self.tensor_parallel_size,
            "kv_heads_per_rank": self.kv_heads_per_rank,
            "kv_head_replication_factor": self.kv_head_replication_factor,
            "logical_kv_bytes_per_token": self.logical_kv_bytes_per_token,
            "physical_kv_bytes_per_token_all_ranks": (
                self.physical_kv_bytes_per_token_all_ranks
            ),
            "local_slot_size_bytes": self.local_slot_size_bytes,
            "cache_layout": self.cache_layout,
            "max_position_embeddings": self.max_position_embeddings,
            "sliding_window": self.sliding_window,
            "rope_theta": self.rope_theta,
            "rope_scaling": self.rope_scaling,
            "quantization": self.quantization,
        }


def derive_model_layout(
    config: Mapping[str, Any],
    *,
    kv_dtype: str | None = None,
    block_tokens: int = 16,
    tensor_parallel_size: int = 1,
    cache_layout: str = "BLNHC",
) -> ModelLayout:
    """Derive vLLM/DaseR standard MHA/GQA geometry from ``config.json``.

    Qwen, Mistral, and Llama all expose the normalized fields below.  MLA and
    other compressed/latent cache layouts are rejected instead of being
    coerced into the Qwen geometry.
    """

    if not isinstance(config, Mapping):
        raise RuntimeCompatibilityError("model config must be a JSON object")
    if any(
        key in config
        for key in ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim")
    ):
        raise RuntimeCompatibilityError(
            "latent/MLA attention needs a separate external-KV layout adapter"
        )

    layers = _config_integer(
        config, ("num_hidden_layers", "n_layer", "num_layers"), "layer count"
    )
    hidden_size = _config_integer(
        config, ("hidden_size", "n_embd", "d_model"), "hidden size"
    )
    attention_heads = _config_integer(
        config, ("num_attention_heads", "n_head"), "attention head count"
    )
    kv_heads_raw = config.get("num_key_value_heads", attention_heads)
    kv_heads = _positive_int(kv_heads_raw, "config.num_key_value_heads")
    if hidden_size % attention_heads != 0:
        raise RuntimeCompatibilityError(
            "hidden_size must be divisible by num_attention_heads"
        )
    inferred_head_dim = hidden_size // attention_heads
    head_dim = _positive_int(config.get("head_dim", inferred_head_dim), "config.head_dim")
    if head_dim * attention_heads != hidden_size:
        raise RuntimeCompatibilityError(
            "head_dim * num_attention_heads differs from hidden_size"
        )
    if attention_heads % kv_heads != 0:
        raise RuntimeCompatibilityError(
            "num_key_value_heads must divide num_attention_heads for MHA/GQA"
        )

    tp = _positive_int(tensor_parallel_size, "tensor_parallel_size")
    if kv_heads % tp == 0:
        kv_heads_per_rank = kv_heads // tp
        replication = 1
    elif tp % kv_heads == 0:
        # vLLM replicates KV heads when tensor parallelism is wider than the
        # checkpoint's KV-head count.
        kv_heads_per_rank = 1
        replication = tp // kv_heads
    else:
        raise RuntimeCompatibilityError(
            "tensor_parallel_size is incompatible with num_key_value_heads"
        )
    if attention_heads % tp != 0:
        raise RuntimeCompatibilityError(
            "tensor_parallel_size must divide num_attention_heads"
        )

    dtype_value = (
        kv_dtype
        if kv_dtype is not None
        else config.get("dtype") or config.get("torch_dtype")
    )
    if dtype_value is None:
        raise RuntimeCompatibilityError(
            "KV dtype is absent; pass the runtime dtype explicitly"
        )
    dtype = normalize_dtype(str(dtype_value))
    element_bytes = _DTYPE_BYTES[dtype]
    block = _positive_int(block_tokens, "block_tokens")
    if not isinstance(cache_layout, str) or not cache_layout:
        raise RuntimeCompatibilityError("cache_layout must be non-empty text")
    if cache_layout != "BLNHC":
        raise RuntimeCompatibilityError(
            f"unsupported external-KV cache layout: {cache_layout!r}"
        )

    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise RuntimeCompatibilityError("config.model_type must be non-empty text")
    raw_architectures = config.get("architectures", [])
    if not isinstance(raw_architectures, list) or not all(
        isinstance(item, str) and item for item in raw_architectures
    ):
        raise RuntimeCompatibilityError("config.architectures must be a string list")

    logical_per_token = layers * 2 * kv_heads * head_dim * element_bytes
    physical_per_token = (
        layers * 2 * kv_heads_per_rank * tp * head_dim * element_bytes
    )
    local_slot = layers * 2 * block * kv_heads_per_rank * head_dim * element_bytes
    rope_theta = config.get("rope_theta")
    if rope_theta is not None and (
        isinstance(rope_theta, bool)
        or not isinstance(rope_theta, (int, float))
        or not math.isfinite(float(rope_theta))
        or float(rope_theta) <= 0
    ):
        raise RuntimeCompatibilityError("config.rope_theta must be finite and positive")

    sliding_window_raw = config.get("sliding_window")
    # Some checkpoints use false to mean disabled; preserve that as no window.
    sliding_window = (
        None
        if sliding_window_raw in (None, False)
        else _positive_int(sliding_window_raw, "config.sliding_window")
    )
    return ModelLayout(
        model_type=model_type,
        architectures=tuple(raw_architectures),
        num_hidden_layers=layers,
        hidden_size=hidden_size,
        num_attention_heads=attention_heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        kv_dtype=dtype,
        bytes_per_element=element_bytes,
        block_tokens=block,
        tensor_parallel_size=tp,
        kv_heads_per_rank=kv_heads_per_rank,
        kv_head_replication_factor=replication,
        logical_kv_bytes_per_token=logical_per_token,
        physical_kv_bytes_per_token_all_ranks=physical_per_token,
        local_slot_size_bytes=local_slot,
        cache_layout=cache_layout,
        max_position_embeddings=_optional_positive_int(
            config.get("max_position_embeddings"), "config.max_position_embeddings"
        ),
        sliding_window=sliding_window,
        rope_theta=rope_theta,
        rope_scaling=config.get("rope_scaling"),
        quantization=config.get("quantization_config", config.get("quantization")),
    )


def load_model_layout(
    model_dir: Path,
    *,
    kv_dtype: str | None = None,
    block_tokens: int = 16,
    tensor_parallel_size: int = 1,
    cache_layout: str = "BLNHC",
) -> tuple[ModelLayout, dict[str, Any]]:
    """Read and bind ``config.json`` while deriving a normalized layout."""

    root = Path(model_dir).expanduser().resolve()
    config_path = root / "config.json"
    if not config_path.is_file():
        raise RuntimeCompatibilityError(f"model config is missing: {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError, OSError) as exc:
        raise RuntimeCompatibilityError("model config is not valid UTF-8 JSON") from exc
    layout = derive_model_layout(
        config,
        kv_dtype=kv_dtype,
        block_tokens=block_tokens,
        tensor_parallel_size=tensor_parallel_size,
        cache_layout=cache_layout,
    )
    return layout, {
        "path": str(config_path),
        "size_bytes": config_path.stat().st_size,
        "sha256": _sha256_file(config_path),
    }


def tokenizer_identity(model_dir: Path) -> dict[str, Any]:
    """Hash every locally present tokenizer/template input by relative name."""

    root = Path(model_dir).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    dynamic_names = {
        path.name
        for path in root.iterdir()
        if path.is_file()
        and (
            path.name in _TOKENIZER_FILES
            or path.name.startswith("tokenizer.")
            or path.name.startswith("vocab.")
            or path.name.startswith("merges.")
            or path.name.startswith("chat_template.")
        )
    }
    for relative in sorted(dynamic_names):
        path = root / relative
        if path.is_file():
            rows.append(
                {
                    "path": relative,
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256_file(path),
                }
            )
    names = {row["path"] for row in rows}
    if "tokenizer_config.json" not in names:
        raise RuntimeCompatibilityError("tokenizer_config.json is required")
    vocabulary_files = {
        name
        for name in names
        if name == "tokenizer.json"
        or name.startswith("tokenizer.model")
        or name in {"spiece.model", "sentencepiece.bpe.model"}
        or name.startswith("vocab.")
    }
    if not vocabulary_files:
        raise RuntimeCompatibilityError("no tokenizer vocabulary/model file was found")
    return {
        "schema": "rockskv.tokenizer-identity.v1",
        "files": rows,
        "sha256": _sha256_bytes(_canonical_json_bytes(rows)),
    }


def chat_template_identity(model_dir: Path) -> dict[str, Any]:
    """Hash the checkpoint's official chat-template value without Qwen assumptions."""

    root = Path(model_dir).expanduser().resolve()
    config_path = root / "tokenizer_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError, OSError) as exc:
        raise RuntimeCompatibilityError(
            "tokenizer_config.json is not valid UTF-8 JSON"
        ) from exc
    value = config.get("chat_template")
    source = "tokenizer_config.json:chat_template"
    if value is None:
        template_path = root / "chat_template.jinja"
        if not template_path.is_file():
            raise RuntimeCompatibilityError("model has no official chat template")
        try:
            value = template_path.read_text(encoding="utf-8")
        except (UnicodeError, OSError) as exc:
            raise RuntimeCompatibilityError(
                "chat_template.jinja is not valid UTF-8 text"
            ) from exc
        source = "chat_template.jinja"
    if not isinstance(value, (str, list, dict)) or value in ("", [], {}):
        raise RuntimeCompatibilityError("official chat template has an invalid value")
    if isinstance(value, str):
        payload = value.encode("utf-8")
        hash_encoding = "UTF8_TEXT"
    else:
        payload = _canonical_json_bytes(value)
        hash_encoding = "CANONICAL_JSON"
    return {
        "schema": "rockskv.chat-template-identity.v1",
        "source": source,
        "value_type": type(value).__name__,
        "hash_encoding": hash_encoding,
        "sha256": _sha256_bytes(payload),
        "size_bytes": len(payload),
    }


def renderer_identity(
    *,
    renderer_version: str,
    prefix_contract: str,
    renderer_content_sha256: str,
) -> dict[str, Any]:
    """Return the exact deterministic renderer contract used for cache content."""

    for label, value in (
        ("renderer_version", renderer_version),
        ("prefix_contract", prefix_contract),
    ):
        if not isinstance(value, str) or not value or "\x00" in value:
            raise RuntimeCompatibilityError(f"{label} must be non-empty NUL-free text")
    return {
        "renderer_version": renderer_version,
        "prefix_contract": prefix_contract,
        "renderer_content_sha256": _require_sha256(
            renderer_content_sha256, "renderer_content_sha256"
        ),
    }


def execution_profile_identity(
    *,
    name: str,
    batch_invariant: bool,
    attention_backend: str,
    enforce_eager: bool,
    engine_version: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Describe execution controls that can change generated KV values."""

    for label, value in (
        ("name", name),
        ("attention_backend", attention_backend),
        ("engine_version", engine_version),
    ):
        if not isinstance(value, str) or not value or "\x00" in value:
            raise RuntimeCompatibilityError(f"profile {label} is invalid")
    if not isinstance(batch_invariant, bool) or not isinstance(enforce_eager, bool):
        raise RuntimeCompatibilityError("profile boolean controls must be bool")
    extra_value = dict(extra or {})
    _canonical_json_bytes(extra_value)
    return {
        "name": name,
        "batch_invariant": batch_invariant,
        "attention_backend": attention_backend,
        "enforce_eager": enforce_eager,
        "engine_version": engine_version,
        "extra": extra_value,
    }


def position_encoding_identity(
    *, max_model_len: int, hf_overrides: Mapping[str, Any]
) -> dict[str, Any]:
    """Normalize the runtime position-encoding controls that affect KV values.

    A larger ``max_model_len`` is not itself evidence that RoPE extrapolation is
    enabled.  Conversely, a YaRN override without the effective model length is
    ambiguous.  Keep both in the cache identity and accept only the explicit
    static-YaRN shape used by current vLLM/Transformers.  Native-context
    profiles should continue to omit this optional identity object.
    """

    maximum = _positive_int(max_model_len, "position max_model_len")
    if not isinstance(hf_overrides, Mapping):
        raise RuntimeCompatibilityError("position hf_overrides must be an object")
    overrides = dict(hf_overrides)
    if set(overrides) != {"max_position_embeddings", "rope_scaling"}:
        raise RuntimeCompatibilityError(
            "position hf_overrides must contain only max_position_embeddings "
            "and rope_scaling"
        )
    effective = _positive_int(
        overrides.get("max_position_embeddings"),
        "position hf_overrides.max_position_embeddings",
    )
    if effective != maximum:
        raise RuntimeCompatibilityError(
            "position max_model_len must equal max_position_embeddings"
        )
    scaling = overrides.get("rope_scaling")
    if not isinstance(scaling, Mapping) or set(scaling) != {
        "rope_type",
        "factor",
        "original_max_position_embeddings",
    }:
        raise RuntimeCompatibilityError("position rope_scaling is malformed")
    rope_type = scaling.get("rope_type")
    factor = scaling.get("factor")
    original = _positive_int(
        scaling.get("original_max_position_embeddings"),
        "position rope_scaling.original_max_position_embeddings",
    )
    if rope_type != "yarn":
        raise RuntimeCompatibilityError("only explicit static YaRN is supported")
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or not math.isfinite(float(factor))
        or float(factor) <= 1.0
    ):
        raise RuntimeCompatibilityError("position YaRN factor must be finite and > 1")
    if not math.isclose(float(factor) * original, effective, rel_tol=0, abs_tol=0):
        raise RuntimeCompatibilityError(
            "position YaRN factor times original context must equal effective context"
        )
    normalized_overrides = {
        "max_position_embeddings": effective,
        "rope_scaling": {
            "factor": float(factor),
            "original_max_position_embeddings": original,
            "rope_type": "yarn",
        },
    }
    return {
        "schema": POSITION_ENCODING_IDENTITY_SCHEMA,
        "method": "STATIC_YARN",
        "max_model_len": maximum,
        "hf_overrides": normalized_overrides,
    }


def build_cache_identity(
    *,
    model_content_sha256: str,
    model_config_identity: Mapping[str, Any],
    tokenizer: Mapping[str, Any],
    chat_template: Mapping[str, Any],
    renderer: Mapping[str, Any],
    execution_profile: Mapping[str, Any],
    layout: ModelLayout,
    storage_format: str = "raw",
    cache_reuse_mode: str = "prefix",
) -> dict[str, Any]:
    """Build the strict owner signature shared only by byte-compatible caches."""

    model_digest = _require_sha256(model_content_sha256, "model_content_sha256")
    config_digest = _require_sha256(
        str(model_config_identity.get("sha256", "")), "model_config_identity.sha256"
    )
    tokenizer_digest = _require_sha256(
        str(tokenizer.get("sha256", "")), "tokenizer.sha256"
    )
    template_digest = _require_sha256(
        str(chat_template.get("sha256", "")), "chat_template.sha256"
    )
    renderer_digest = _require_sha256(
        str(renderer.get("renderer_content_sha256", "")),
        "renderer.renderer_content_sha256",
    )
    renderer_version = renderer.get("renderer_version")
    prefix_contract = renderer.get("prefix_contract")
    for label, value in (
        ("renderer.renderer_version", renderer_version),
        ("renderer.prefix_contract", prefix_contract),
    ):
        if not isinstance(value, str) or not value or "\x00" in value:
            raise RuntimeCompatibilityError(f"{label} must be non-empty NUL-free text")

    required_profile_fields = {
        "name": str,
        "batch_invariant": bool,
        "attention_backend": str,
        "enforce_eager": bool,
        "engine_version": str,
        "extra": Mapping,
    }
    for field, expected_type in required_profile_fields.items():
        value = execution_profile.get(field)
        if not isinstance(value, expected_type) or (
            expected_type is str and (not value or "\x00" in value)
        ):
            raise RuntimeCompatibilityError(
                f"execution_profile.{field} has an invalid value"
            )
    _canonical_json_bytes(dict(execution_profile))
    for label, value in (
        ("storage_format", storage_format),
        ("cache_reuse_mode", cache_reuse_mode),
    ):
        if not isinstance(value, str) or not value or "\x00" in value:
            raise RuntimeCompatibilityError(f"{label} must be non-empty NUL-free text")

    # Retain only explicit identity fields rather than embedding absolute model
    # paths, which are not part of cache compatibility across hosts.
    contract = {
        "schema": "rockskv.external-kv-cache-identity.v1",
        "model_content_sha256": model_digest,
        "model_config_sha256": config_digest,
        "tokenizer_sha256": tokenizer_digest,
        "chat_template_sha256": template_digest,
        "renderer": {
            "renderer_version": renderer_version,
            "prefix_contract": prefix_contract,
            "renderer_content_sha256": renderer_digest,
        },
        "execution_profile": dict(execution_profile),
        "layout": layout.as_dict(),
        "storage_format": storage_format,
        "cache_reuse_mode": cache_reuse_mode,
    }
    payload = _canonical_json_bytes(contract)
    component_sha256 = {
        "model_content": model_digest,
        "model_config": config_digest,
        "tokenizer": tokenizer_digest,
        "chat_template": template_digest,
        "renderer": _sha256_bytes(_canonical_json_bytes(contract["renderer"])),
        "execution_profile": _sha256_bytes(
            _canonical_json_bytes(contract["execution_profile"])
        ),
        "layout": _sha256_bytes(_canonical_json_bytes(contract["layout"])),
    }
    return {
        "signature": "rockskv-cache-v1:" + _sha256_bytes(payload),
        "contract": contract,
        "component_sha256": component_sha256,
    }


def _validated_profile(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RuntimeCompatibilityError("execution_profile must be an object")
    extra = value.get("extra")
    if not isinstance(extra, Mapping):
        raise RuntimeCompatibilityError("execution_profile.extra must be an object")
    normalized = execution_profile_identity(
        name=value.get("name"),
        batch_invariant=value.get("batch_invariant"),
        attention_backend=value.get("attention_backend"),
        enforce_eager=value.get("enforce_eager"),
        engine_version=value.get("engine_version"),
        extra=extra,
    )
    if dict(value) != normalized:
        raise RuntimeCompatibilityError(
            "execution_profile has unsupported or non-canonical fields"
        )
    return normalized


def _runtime_identity_components(
    artifact: Mapping[str, Any], model_dir: Path
) -> dict[str, Any]:
    if artifact.get("schema") != RUNTIME_IDENTITY_ARTIFACT_SCHEMA:
        raise RuntimeCompatibilityError("runtime identity artifact schema mismatch")
    base_fields = {
        "schema",
        "model",
        "renderer",
        "execution_profile",
        "layout_parameters",
    }
    if set(artifact) not in (base_fields, base_fields | {"derived"}):
        raise RuntimeCompatibilityError(
            "runtime identity artifact has unsupported top-level fields"
        )
    model = artifact.get("model")
    if not isinstance(model, Mapping) or set(model) != {
        "resolved_path",
        "content_manifest",
    }:
        raise RuntimeCompatibilityError("runtime identity artifact model is absent")
    resolved_model = Path(model_dir).expanduser().resolve(strict=True)
    if not resolved_model.is_dir():
        raise RuntimeCompatibilityError("runtime model path is not a directory")
    if model.get("resolved_path") != str(resolved_model):
        raise RuntimeCompatibilityError(
            "runtime identity artifact targets a different resolved model path"
        )
    verified_model_manifest = _verify_file_manifest(
        resolved_model,
        model.get("content_manifest"),
        schema=MODEL_CONTENT_MANIFEST_SCHEMA,
        label="model content manifest",
        exact_file_set=True,
    )

    parameters = artifact.get("layout_parameters")
    if not isinstance(parameters, Mapping) or set(parameters) != {
        "kv_dtype",
        "block_tokens",
        "tensor_parallel_size",
        "cache_layout",
    }:
        raise RuntimeCompatibilityError("layout_parameters is malformed")
    layout, config_identity = load_model_layout(
        resolved_model,
        kv_dtype=parameters.get("kv_dtype"),
        block_tokens=parameters.get("block_tokens"),
        tensor_parallel_size=parameters.get("tensor_parallel_size"),
        cache_layout=parameters.get("cache_layout"),
    )
    tokenizer = tokenizer_identity(resolved_model)
    template = chat_template_identity(resolved_model)

    renderer_spec = artifact.get("renderer")
    if not isinstance(renderer_spec, Mapping) or set(renderer_spec) != {
        "renderer_version",
        "prefix_contract",
        "source_root",
        "source_manifest",
    }:
        raise RuntimeCompatibilityError("renderer identity specification is malformed")
    try:
        renderer_root = Path(str(renderer_spec["source_root"])).expanduser().resolve(
            strict=True
        )
    except OSError as exc:
        raise RuntimeCompatibilityError("renderer source root cannot be resolved") from exc
    if renderer_spec.get("source_root") != str(renderer_root):
        raise RuntimeCompatibilityError("renderer source root is not canonical")
    renderer_manifest = _verify_file_manifest(
        renderer_root,
        renderer_spec.get("source_manifest"),
        schema=RENDERER_SOURCE_MANIFEST_SCHEMA,
        label="renderer source manifest",
        exact_file_set=False,
    )
    renderer = renderer_identity(
        renderer_version=renderer_spec.get("renderer_version"),
        prefix_contract=renderer_spec.get("prefix_contract"),
        renderer_content_sha256=renderer_manifest["files_sha256"],
    )
    profile = _validated_profile(artifact.get("execution_profile"))
    cache_identity = build_cache_identity(
        model_content_sha256=verified_model_manifest["files_sha256"],
        model_config_identity=config_identity,
        tokenizer=tokenizer,
        chat_template=template,
        renderer=renderer,
        execution_profile=profile,
        layout=layout,
    )
    return {
        "model_content_manifest": verified_model_manifest,
        "model_config_identity": config_identity,
        "tokenizer_identity": tokenizer,
        "chat_template_identity": template,
        "renderer_source_manifest": renderer_manifest,
        "renderer_identity": renderer,
        "execution_profile": profile,
        "layout": layout.as_dict(),
        "layout_identity_sha256": cache_identity["component_sha256"]["layout"],
        "renderer_identity_sha256": cache_identity["component_sha256"]["renderer"],
        "cache_identity": cache_identity,
    }


def build_runtime_identity_artifact(
    model_dir: Path,
    *,
    renderer_version: str,
    prefix_contract: str,
    renderer_source_root: Path,
    renderer_source_files: Sequence[str],
    execution_profile: Mapping[str, Any],
    kv_dtype: str | None = None,
    block_tokens: int = 16,
    tensor_parallel_size: int = 1,
    cache_layout: str = "BLNHC",
) -> dict[str, Any]:
    """Build a portable-on-disk specification whose values are locally verifiable.

    This function does not write the artifact.  A caller may persist the returned
    canonical JSON once, then every formal supervisor run rehashes the model and
    renderer files and derives the cache signature again before reserving a GPU.
    """

    resolved_model = Path(model_dir).expanduser().resolve(strict=True)
    resolved_renderer_root = Path(renderer_source_root).expanduser().resolve(strict=True)
    profile = _validated_profile(execution_profile)
    normalized_dtype = (
        normalize_dtype(kv_dtype)
        if kv_dtype is not None
        else derive_model_layout(
            json.loads((resolved_model / "config.json").read_text(encoding="utf-8"))
        ).kv_dtype
    )
    artifact: dict[str, Any] = {
        "schema": RUNTIME_IDENTITY_ARTIFACT_SCHEMA,
        "model": {
            "resolved_path": str(resolved_model),
            "content_manifest": model_content_manifest(resolved_model),
        },
        "renderer": {
            "renderer_version": renderer_version,
            "prefix_contract": prefix_contract,
            "source_root": str(resolved_renderer_root),
            "source_manifest": _selected_file_manifest(
                resolved_renderer_root,
                renderer_source_files,
                schema=RENDERER_SOURCE_MANIFEST_SCHEMA,
                label="renderer source",
            ),
        },
        "execution_profile": profile,
        "layout_parameters": {
            "kv_dtype": normalized_dtype,
            "block_tokens": _positive_int(block_tokens, "block_tokens"),
            "tensor_parallel_size": _positive_int(
                tensor_parallel_size, "tensor_parallel_size"
            ),
            "cache_layout": cache_layout,
        },
    }
    artifact["derived"] = _runtime_identity_components(artifact, resolved_model)
    return artifact


def validate_runtime_identity_artifact(
    artifact_path: Path,
    model_dir: Path,
    *,
    expected_execution_profile_name: str,
    expected_batch_invariant: bool,
    expected_kv_dtype: str | None = None,
    expected_block_tokens: int | None = None,
    expected_tensor_parallel_size: int | None = None,
    expected_cache_layout: str = "BLNHC",
) -> dict[str, Any]:
    """Rehash and derive one formal runtime identity from a local artifact.

    The artifact is only an expectation, never an authority: the resolved model
    file set, tokenizer, template, renderer sources, layout, and cache signature
    are reconstructed locally and compared byte-for-byte with its ``derived``
    section.  No CLI-provided digest can replace this proof.
    """

    path = Path(artifact_path).expanduser().absolute()
    if path.is_symlink() or not path.is_file():
        raise RuntimeCompatibilityError(
            "runtime identity artifact must be one non-symlink local file"
        )
    raw = path.read_bytes()
    if not raw or len(raw) > _MAX_IDENTITY_ARTIFACT_BYTES:
        raise RuntimeCompatibilityError("runtime identity artifact size is invalid")
    try:
        artifact = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeCompatibilityError(
            "runtime identity artifact is not strict UTF-8 JSON"
        ) from exc
    if not isinstance(artifact, Mapping):
        raise RuntimeCompatibilityError("runtime identity artifact must be an object")
    components = _runtime_identity_components(artifact, model_dir)
    expected = artifact.get("derived")
    if not isinstance(expected, Mapping) or dict(expected) != components:
        raise RuntimeCompatibilityError(
            "runtime identity artifact derived components do not match local files"
        )

    profile = components["execution_profile"]
    if (
        profile.get("name") != expected_execution_profile_name
        or profile.get("batch_invariant") is not expected_batch_invariant
    ):
        raise RuntimeCompatibilityError(
            "runtime identity execution profile differs from supervisor controls"
        )
    layout = components["layout"]
    if expected_kv_dtype is not None and layout.get("kv_dtype") != normalize_dtype(
        expected_kv_dtype
    ):
        raise RuntimeCompatibilityError(
            "runtime identity KV dtype differs from supervisor launch"
        )
    if (
        expected_block_tokens is not None
        and layout.get("block_tokens") != expected_block_tokens
    ):
        raise RuntimeCompatibilityError(
            "runtime identity block size differs from supervisor launch"
        )
    if (
        expected_tensor_parallel_size is not None
        and layout.get("tensor_parallel_size") != expected_tensor_parallel_size
    ):
        raise RuntimeCompatibilityError(
            "runtime identity tensor parallelism differs from supervisor launch"
        )
    if layout.get("cache_layout") != expected_cache_layout:
        raise RuntimeCompatibilityError(
            "runtime identity cache layout differs from supervisor launch"
        )
    model_manifest = components["model_content_manifest"]
    return {
        "schema": RUNTIME_IDENTITY_PROOF_SCHEMA,
        "status": "PASS",
        "artifact_path": str(path.resolve(strict=True)),
        "artifact_sha256": _sha256_bytes(raw),
        "model_resolved_path": str(Path(model_dir).expanduser().resolve(strict=True)),
        "model_content_sha256": model_manifest["files_sha256"],
        "model_file_count": model_manifest["file_count"],
        "model_total_size_bytes": model_manifest["total_size_bytes"],
        "model_exact_file_set_match": True,
        "model_all_files_rehashed": True,
        "model_config_identity": components["model_config_identity"],
        "tokenizer_identity": components["tokenizer_identity"],
        "chat_template_identity": components["chat_template_identity"],
        "renderer_source_manifest_sha256": components[
            "renderer_source_manifest"
        ]["files_sha256"],
        "renderer_source_file_count": components["renderer_source_manifest"][
            "file_count"
        ],
        "renderer_identity": components["renderer_identity"],
        "renderer_identity_sha256": components["renderer_identity_sha256"],
        "execution_profile": profile,
        "layout": layout,
        "layout_identity_sha256": components["layout_identity_sha256"],
        "cache_identity": components["cache_identity"],
        "cache_signature_derived": True,
    }


def validate_runtime_geometry(
    layout: ModelLayout, observed: Mapping[str, Any]
) -> dict[str, bool]:
    """Compare logged vLLM/DaseR cache registration with the config contract."""

    raw_shape = observed.get("kv_cache_shape")
    shape = (
        [int(value) for value in raw_shape]
        if isinstance(raw_shape, list)
        and len(raw_shape) == 6
        and all(isinstance(value, int) and not isinstance(value, bool) for value in raw_shape)
        else None
    )
    observed_dtype = observed.get("dtype")
    try:
        dtype_matches = normalize_dtype(str(observed_dtype)) == layout.kv_dtype
    except RuntimeCompatibilityError:
        dtype_matches = False
    checks = {
        "cache_layout_matches": observed.get("kv_cache_layout") == layout.cache_layout,
        "layers_matches": observed.get("layers") == layout.num_hidden_layers,
        "dtype_matches": dtype_matches,
        "local_slot_size_matches": (
            observed.get("local_slot_size_bytes") == layout.local_slot_size_bytes
        ),
        "shape_matches_blnhc": (
            shape is not None
            and shape[0] > 0
            and shape[1:]
            == [
                layout.num_hidden_layers,
                2,
                layout.block_tokens,
                layout.kv_heads_per_rank,
                layout.head_dim,
            ]
        ),
    }
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise RuntimeCompatibilityError(
            f"runtime KV geometry differs from cache identity: {failed}"
        )
    return checks


__all__ = [
    "MODEL_CONTENT_MANIFEST_SCHEMA",
    "ModelLayout",
    "RENDERER_SOURCE_MANIFEST_SCHEMA",
    "RUNTIME_IDENTITY_ARTIFACT_SCHEMA",
    "RUNTIME_IDENTITY_PROOF_SCHEMA",
    "RuntimeCompatibilityError",
    "build_cache_identity",
    "build_runtime_identity_artifact",
    "chat_template_identity",
    "derive_model_layout",
    "execution_profile_identity",
    "load_model_layout",
    "model_content_manifest",
    "normalize_dtype",
    "renderer_identity",
    "tokenizer_identity",
    "validate_runtime_identity_artifact",
    "validate_runtime_geometry",
]
