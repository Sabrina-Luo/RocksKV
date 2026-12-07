"""Localhost-only FastAPI adapter for the E1 product service.

The HTTP layer deliberately contains no document, compaction, cache, or
inference policy.  Every operation is delegated to one lifespan-owned
``RevKVService``-like object.  The object is duck typed so storage and backend
work can evolve without coupling their implementation to FastAPI.
"""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import asdict, is_dataclass
from enum import Enum
from functools import partial
import hmac
import inspect
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .backend import BackendError, BackendUnavailable
from .errors import ProductStoreError
from .ownership import PrimaryWriterError
from .trace import span as trace_span
from .trace import trace_enabled


DEFAULT_BIND_HOST = "127.0.0.1"
REQUIRED_WORKER_COUNT = 1
ALLOWED_BIND_HOSTS = frozenset({"127.0.0.1", "localhost"})
ALLOWED_HTTP_HOSTS = ("127.0.0.1", "localhost")
EDITOR_REQUEST_MAX_CHARACTERS = 8 * 1024 * 1024

CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "connect-src 'self'",
        "img-src 'self' data:",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
        "form-action 'self'",
    )
)


class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _DocumentIdentity(_ApiModel):
    tenant_id: str = Field(min_length=1, max_length=256)
    doc_id: str = Field(min_length=1, max_length=256)


class CreateRequest(_DocumentIdentity):
    text: str
    request_id: str = Field(min_length=1, max_length=256)


class GetRequest(_DocumentIdentity):
    revision: int | None = Field(default=None, ge=1)


class HistoryRequest(_DocumentIdentity):
    pass


class DocumentListRequest(_ApiModel):
    tenant_id: str | None = Field(default=None, min_length=1, max_length=256)
    cursor: str | None = Field(default=None, min_length=1, max_length=4096)
    limit: int = Field(default=50, ge=1, le=100)


class PatchRequest(_DocumentIdentity):
    expected_epoch: int = Field(ge=1)
    expected_revision: int = Field(ge=1)
    expected_generation: int | None = Field(default=None, ge=1)
    request_id: str = Field(min_length=1, max_length=256)
    replacement_text: str = ""
    start_byte: int | None = Field(default=None, ge=0)
    end_byte: int | None = Field(default=None, ge=0)
    start_char: int | None = Field(default=None, ge=0)
    end_char: int | None = Field(default=None, ge=0)
    expected_old: str | None = None
    expected_content_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    semantic_risk: Literal["LOW", "HIGH", "UNKNOWN"] = "UNKNOWN"

    @model_validator(mode="after")
    def validate_coordinate_pair(self) -> "PatchRequest":
        byte_complete = self.start_byte is not None and self.end_byte is not None
        char_complete = self.start_char is not None and self.end_char is not None
        if (self.start_byte is None) != (self.end_byte is None):
            raise ValueError("start_byte and end_byte must be supplied together")
        if (self.start_char is None) != (self.end_char is None):
            raise ValueError("start_char and end_char must be supplied together")
        if byte_complete == char_complete:
            raise ValueError("exactly one byte or character coordinate pair is required")
        start = self.start_byte if byte_complete else self.start_char
        end = self.end_byte if byte_complete else self.end_char
        assert start is not None and end is not None
        if start > end:
            raise ValueError("patch start must not exceed patch end")
        return self


class NativeCompoundHunk(_ApiModel):
    start_byte: int = Field(ge=0)
    end_byte: int = Field(ge=0)
    expected_old: str
    replacement: str


class NativeCompoundPatchRequest(_DocumentIdentity):
    expected_epoch: int = Field(ge=1)
    expected_generation: int | None = Field(default=None, ge=1)
    expected_revision: int = Field(ge=1)
    expected_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    result_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_id: str = Field(min_length=1, max_length=256)
    hunks: list[NativeCompoundHunk] = Field(min_length=1, max_length=256)
    edit_plan_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    semantic_risk: Literal["LOW", "HIGH", "UNKNOWN"] = "UNKNOWN"


class EditPreviewRequest(_DocumentIdentity):
    expected_epoch: int = Field(ge=1)
    expected_revision: int = Field(ge=1)
    expected_generation: int | None = Field(default=None, ge=1)
    expected_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    semantic_risk: Literal["LOW", "HIGH", "UNKNOWN"] = "UNKNOWN"
    # The default store also enforces an 8 MiB UTF-8 byte limit.  This
    # transport character bound prevents an unbounded Python string while the
    # service performs the stricter encoded-byte check for non-ASCII input.
    proposed_text: str = Field(max_length=EDITOR_REQUEST_MAX_CHARACTERS)


class SaveDocumentRequest(EditPreviewRequest):
    request_id: str = Field(min_length=1, max_length=256)


class SelectorPreviewRequest(_DocumentIdentity):
    question: str = Field(min_length=1, max_length=8000)
    business_question: str = Field(min_length=1, max_length=8000)
    answer_protocol: str = Field(default="", max_length=8000)
    expected_epoch: int = Field(ge=1)
    expected_revision: int = Field(ge=1)
    expected_generation: int = Field(ge=1)
    expected_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verify_question_contract(self):
        if self.question != self.answer_protocol + self.business_question:
            raise ValueError("question must equal answer_protocol + business_question")
        return self


class DeleteRequest(_DocumentIdentity):
    request_id: str = Field(min_length=1, max_length=256)
    expected_epoch: int = Field(ge=1)
    expected_revision: int = Field(ge=1)
    expected_content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    confirm_doc_id: str

    @model_validator(mode="after")
    def verify_confirmation(self):
        if self.confirm_doc_id != self.doc_id:
            raise ValueError("confirmation must match the exact document ID")
        return self


class AnalyzeRequest(_DocumentIdentity):
    question: str = Field(min_length=1)
    business_question: str | None = Field(default=None, min_length=1)
    answer_protocol: str | None = None
    # The legacy aliases remain transport-compatible.  Native RocksKV exposes
    # request views independently from KEEP/REBASE maintenance.
    mode: Literal[
        "auto",
        "delta",
        "full",
        "ordered",
        "latest_blocks",
        "folded",
        "folded_updates_v2",
        "full_latest",
    ] = "auto"
    compare_full: bool = False
    # ``None`` preserves the historical service call shape.  The native
    # RevKV+DaseR path accepts an explicit false for a same-input, no-load and
    # no-store correctness control.
    use_kv_cache: bool | None = None
    # ``None`` on the transport preserves the exact historical analyze()
    # call shape.  Explicit natural/json_schema choices are forwarded.
    output_mode: Literal["natural", "json_schema"] | None = None
    output_schema: dict[str, Any] | None = None
    max_completion_tokens: int | None = Field(default=None, ge=1)
    apc_cache_salt: str | None = Field(default=None, min_length=1, max_length=128)
    source_locator_mode: Literal["NONE", "STRUCTURAL", "EXACT_EVIDENCE"] | None = None
    diagnostic_views: bool | None = None
    request_metrics: Literal["none", "exclusive_demo"] = "none"
    measurement_id: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_output_contract_pair(self) -> "AnalyzeRequest":
        if self.output_mode == "json_schema" and self.output_schema is None:
            raise ValueError(
                "output_schema is required when output_mode=json_schema"
            )
        if self.output_mode != "json_schema" and self.output_schema is not None:
            raise ValueError(
                "output_schema is only valid when output_mode=json_schema"
            )
        explicit = self.business_question is not None or self.answer_protocol is not None
        if explicit and (
            self.business_question is None
            or self.answer_protocol is None
            or self.question != self.answer_protocol + self.business_question
        ):
            raise ValueError(
                "question must equal answer_protocol + business_question"
            )
        if self.request_metrics == "exclusive_demo" and self.compare_full:
            raise ValueError(
                "exclusive request metrics require exactly one inference execution"
            )
        if (self.request_metrics == "exclusive_demo") != (self.measurement_id is not None):
            raise ValueError(
                "measurement_id is required exactly when request_metrics=exclusive_demo"
            )
        return self


class CompactRequest(_DocumentIdentity):
    request_id: str = Field(min_length=1, max_length=256)
    # Manual compaction is a generation-changing mutation.  Revision alone is
    # not an incarnation fence: delete/recreate can produce the same revision,
    # and another compaction can advance generation without changing it.
    expected_epoch: int = Field(ge=1)
    expected_revision: int = Field(ge=1)
    expected_generation: int = Field(ge=1)


class MaintenanceDecisionRequest(_DocumentIdentity):
    semantic_risk: Literal["LOW", "HIGH", "UNKNOWN"] = "UNKNOWN"
    compaction_opportunity: bool = False


class OpportunityCompactRequest(_DocumentIdentity):
    semantic_risk: Literal["LOW", "HIGH", "UNKNOWN"] = "UNKNOWN"


class CacheStatusRequest(_DocumentIdentity):
    pass


class CachePrepareRequest(_DocumentIdentity):
    force_rebuild: bool = False


class GCRequest(_ApiModel):
    tenant_id: str | None = Field(default=None, min_length=1, max_length=256)
    doc_id: str | None = Field(default=None, min_length=1, max_length=256)
    dry_run: bool = True
    # Omission means "use the service's configured retention contract".  A
    # transport default must never silently weaken a server configured to keep
    # more retired generations.
    retention_generations: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_document_scope(self) -> "GCRequest":
        if (self.tenant_id is None) != (self.doc_id is None):
            raise ValueError("tenant_id and doc_id must be supplied together")
        return self


def _json_safe(value: Any) -> Any:
    """Convert service records to strict JSON without executing custom encoders."""

    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("non-finite floats are not valid API results")
        return value
    if isinstance(value, bytes):
        encoded: dict[str, Any] = {
            "encoding": "base64",
            "data": base64.b64encode(value).decode("ascii"),
            "byte_length": len(value),
        }
        try:
            encoded["utf8"] = value.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            pass
        return encoded
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _json_safe(value.value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        converted = value.to_dict()
        if not isinstance(converted, Mapping):
            raise TypeError("to_dict() must return a mapping")
        return _json_safe(converted)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _json_safe(value.model_dump(mode="python"))
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"unsupported API result type: {type(value).__name__}")


def _success(result: Any, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"ok": True, "result": _json_safe(result)},
    )


def _failure(
    *,
    status_code: int,
    code: str,
    message: str,
    details: Mapping[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "ok": False,
            "error": {
                "code": code,
                "message": message,
                "details": _json_safe(dict(details or {})),
            },
        },
    )


_STATUS_BY_ERROR_CODE = {
    "INVALID_INPUT": 422,
    "CAPACITY_LIMIT": 413,
    "DOCUMENT_NOT_FOUND": 404,
    "REVISION_NOT_FOUND": 404,
    "PREPARED_COMPACTION_NOT_FOUND": 404,
    "LEASE_NOT_FOUND": 404,
    "REVISION_PRUNED": 410,
    "DOCUMENT_EXISTS": 409,
    "REVISION_CONFLICT": 409,
    "IDEMPOTENCY_CONFLICT": 409,
    "CONTENT_HASH_MISMATCH": 409,
    "EXPECTED_OLD_MISMATCH": 409,
    "COMPACTION_CONFLICT": 409,
    "LEASE_CONFLICT": 409,
    "CACHE_STATE_CONFLICT": 409,
    "CACHE_REBUILD_UNSUPPORTED": 409,
    "GC_BLOCKED": 423,
    "PRIMARY_WRITER_ACTIVE": 423,
    "BACKEND_UNAVAILABLE": 503,
    "BACKEND_COMPLETION_UNKNOWN": 503,
    "BACKEND_PROTOCOL_ERROR": 502,
    "BACKEND_ERROR": 502,
    "CONTEXT_TOO_LONG": 413,
    "TOKENIZER_UNAVAILABLE": 503,
    "SERVICE_ERROR": 500,
    "SERVICE_CLOSED": 503,
    "STORE_CLOSED": 503,
    "CORRUPTION": 500,
    "STORE_ERROR": 500,
    "DOCUMENT_ALREADY_EXISTS": 409,
    "PATCH_CONFLICT": 409,
    "ANALYSIS_SNAPSHOT_UNSTABLE": 409,
    "SELECTOR_PREVIEW_FENCE_CONFLICT": 409,
    "SELECTOR_PREVIEW_STALE": 409,
    "REBASE_SOURCE_CONFLICT": 409,
    "DELETE_CONFLICT": 409,
    "DASER_CONFLICT": 409,
    "DASER_UNAVAILABLE": 503,
    "DASER_ERROR": 502,
    "DASER_NOT_CONFIGURED": 503,
    "FORCE_REBUILD_REQUIRES_NEW_GENERATION": 409,
    "OWNER_IDENTITY_TERMINAL": 409,
    "HISTORICAL_READ_UNSUPPORTED": 422,
    "INFERENCE_REQUIRES_UTF8": 422,
    "OUTPUT_CONTRACT_UNSUPPORTED": 422,
    "INVALID_RANGE": 422,
    "INVALID_UTF8": 422,
    "INVALID_BASE64": 422,
    "INVALID_FIELD": 422,
    "MISSING_FIELD": 422,
    "EAGER_QUEUE_FULL": 429,
    "NATIVE_STORE_CLOSED": 503,
}


def _typed_error_response(exc: Exception) -> JSONResponse:
    code = str(getattr(exc, "code", "INTERNAL_ERROR"))
    message = str(getattr(exc, "message", str(exc)))
    details = getattr(exc, "details", {})
    if isinstance(exc, PrimaryWriterError):
        details = {"lock_path": exc.lock_path}
    if not isinstance(details, Mapping):
        details = {"detail_type": type(details).__name__}
    return _failure(
        status_code=_STATUS_BY_ERROR_CODE.get(code, 500),
        code=code,
        message=message,
        details=details,
    )


class _SecurityHeadersMiddleware:
    """Pure ASGI middleware; avoids Starlette's AnyIO BaseHTTP task bridge."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                headers["Cross-Origin-Resource-Policy"] = "same-origin"
                headers["Permissions-Policy"] = (
                    "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
                )
                if str(scope.get("path", "")).startswith("/api/"):
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_headers)


async def _call_service(
    service: Any,
    operation: str,
    arguments: Mapping[str, Any],
    executor: Executor,
) -> Any:
    method = getattr(service, operation, None)
    if method is None or not callable(method):
        raise RuntimeError(f"service does not implement {operation}()")
    if trace_enabled():
        with trace_span(
            "http.service_call",
            attributes={"operation": operation},
        ):
            if inspect.iscoroutinefunction(method):
                return await method(**dict(arguments))
            result = await _call_sync_in_executor(
                executor,
                partial(method, **dict(arguments)),
            )
            if inspect.isawaitable(result):
                return await result
            return result
    if inspect.iscoroutinefunction(method):
        return await method(**dict(arguments))
    result = await _call_sync_in_executor(
        executor,
        partial(method, **dict(arguments)),
    )
    if inspect.isawaitable(result):
        return await result
    return result


async def _call_sync_in_executor(
    executor: Executor,
    call: Callable[[], Any],
) -> Any:
    """Run one call without relying on an executor Future's loop wakeup.

    Some native RocksDB calls return on the worker thread without reliably
    waking the asyncio Future that wraps that worker.  A short event-loop timer
    keeps completion observable while retaining the bounded shared executor.
    """

    context = copy_context()
    future = executor.submit(context.run, call)
    poll_seconds = 0.001
    try:
        while not future.done():
            await asyncio.sleep(poll_seconds)
            poll_seconds = min(poll_seconds * 2, 0.01)
        return future.result()
    except asyncio.CancelledError:
        future.cancel()
        raise


async def _close_service(service: Any) -> Any:
    close = getattr(service, "close", None)
    if close is None or not callable(close):
        raise RuntimeError("service does not implement close()")
    if inspect.iscoroutinefunction(close):
        return await close()
    # Native-backed calls can return on an executor worker without reliably
    # waking an asyncio Future.  Shutdown already runs after request draining,
    # so invoke the synchronous close path directly on the lifespan thread and
    # avoid adding another executor-completion dependency during teardown.
    result = close()
    if inspect.isawaitable(result):
        return await result
    return result


def _model_arguments(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="python", exclude_none=True)


def create_app(
    *,
    service: Any | None = None,
    service_factory: Callable[[], Any] | None = None,
    bind_host: str = DEFAULT_BIND_HOST,
    workers: int = REQUIRED_WORKER_COUNT,
    shutdown_token: str | None = None,
    shutdown_callback: Callable[[], Any] | None = None,
    request_metrics: Any | None = None,
) -> FastAPI:
    """Create one localhost app around one lifespan-owned product service.

    A caller must inject either a concrete service or a zero-argument factory.
    The adapter rejects public bind targets and multi-worker configurations
    before any service or RocksDB handle is constructed.
    """

    if (service is None) == (service_factory is None):
        raise ValueError("exactly one of service or service_factory is required")
    if service_factory is not None and not callable(service_factory):
        raise TypeError("service_factory must be callable")
    if bind_host not in ALLOWED_BIND_HOSTS:
        raise ValueError("E1 HTTP service must bind to localhost")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers != 1:
        raise ValueError("E1 HTTP service requires exactly one worker")
    if (shutdown_token is None) != (shutdown_callback is None):
        raise ValueError("shutdown token and callback must be configured together")
    if shutdown_token is not None and (
        not isinstance(shutdown_token, str)
        or len(shutdown_token) < 32
        or "\x00" in shutdown_token
    ):
        raise ValueError("shutdown token must be at least 32 NUL-free characters")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="revkv-http")
        app.state.revkv_executor = executor
        try:
            instance = service
            if instance is None:
                assert service_factory is not None
                if inspect.iscoroutinefunction(service_factory):
                    instance = await service_factory()
                else:
                    instance = await _call_sync_in_executor(
                        executor, service_factory
                    )
                    if inspect.isawaitable(instance):
                        instance = await instance
            if instance is None:
                raise RuntimeError("service factory returned None")
            app.state.revkv_service = instance
            try:
                if request_metrics is not None and getattr(instance, "internal_request_metrics_available", False):
                    raise ValueError("configured Native service owns request metrics; do not nest collectors")
                yield
            finally:
                try:
                    app.state.revkv_service_closeout = await _close_service(instance)
                finally:
                    app.state.revkv_service = None
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            app.state.revkv_executor = None

    app = FastAPI(
        title="RocksKV Core API",
        version="1",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        strict_content_type=True,
        lifespan=lifespan,
    )
    app.state.http_contract = {
        "bind_host": bind_host,
        "workers": workers,
        "localhost_only": True,
    }
    app.state.revkv_service_closeout = None
    app.state.request_metrics = request_metrics

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {
                "location": [str(item) for item in error.get("loc", ())],
                "type": str(error.get("type", "validation_error")),
                "message": str(error.get("msg", "request validation failed")),
            }
            for error in exc.errors()
        ]
        return _failure(
            status_code=422,
            code="REQUEST_VALIDATION",
            message="request body failed validation",
            details={"errors": errors},
        )

    @app.exception_handler(ProductStoreError)
    async def store_error_handler(_request: Request, exc: ProductStoreError) -> JSONResponse:
        return _typed_error_response(exc)

    @app.exception_handler(BackendError)
    async def backend_error_handler(_request: Request, exc: BackendError) -> JSONResponse:
        return _typed_error_response(exc)

    @app.exception_handler(PrimaryWriterError)
    async def writer_error_handler(_request: Request, exc: PrimaryWriterError) -> JSONResponse:
        return _typed_error_response(exc)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = "HTTP_NOT_FOUND" if exc.status_code == 404 else "HTTP_ERROR"
        message = "endpoint not found" if exc.status_code == 404 else "HTTP request failed"
        return _failure(
            status_code=exc.status_code,
            code=code,
            message=message,
            details={"status_code": exc.status_code},
        )

    @app.exception_handler(Exception)
    async def internal_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        if isinstance(getattr(exc, "code", None), str):
            return _typed_error_response(exc)
        return _failure(
            status_code=500,
            code="INTERNAL_ERROR",
            message="internal service error",
            details={"exception_type": type(exc).__name__},
        )

    def current_service(request: Request) -> Any:
        instance = getattr(request.app.state, "revkv_service", None)
        if instance is None:
            raise RuntimeError("service lifespan is not active")
        return instance

    def current_executor(request: Request) -> Executor:
        executor = getattr(request.app.state, "revkv_executor", None)
        if executor is None:
            raise RuntimeError("service lifespan executor is not active")
        return executor

    @app.get("/api/v1/health")
    async def health(request: Request) -> JSONResponse:
        result = await _call_service(
            current_service(request), "health", {}, current_executor(request)
        )
        safe = _json_safe(result)
        if isinstance(safe, Mapping):
            payload = dict(safe)
            payload["http"] = dict(request.app.state.http_contract)
        else:
            payload = {"service": safe, "http": dict(request.app.state.http_contract)}
        internal_metrics = bool(getattr(current_service(request), "internal_request_metrics_available", False))
        capabilities = payload.get("capabilities")
        if isinstance(capabilities, Mapping):
            payload["capabilities"] = {
                **dict(capabilities),
                "exclusive_demo_request_metrics": request.app.state.request_metrics is not None or internal_metrics,
            }
        payload["request_metrics"] = {
            "availability": (
                "AVAILABLE_DEDICATED_DEMO_ONLY"
                if request.app.state.request_metrics is not None or internal_metrics
                else "NOT_AVAILABLE"
            ),
            "source_type": "LIVE",
            "scope": "EXCLUSIVE_SERIAL_PROCESS_COUNTER_WINDOW",
        }
        return _success(payload)

    @app.post("/api/v1/create")
    async def create(request: Request, body: CreateRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request), "create", _model_arguments(body), current_executor(request)
        )
        return _success(result, status_code=201)

    @app.post("/api/v1/get")
    async def get_document(request: Request, body: GetRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request), "get", _model_arguments(body), current_executor(request)
        )
        return _success(result)

    @app.post("/api/v1/history")
    async def history(request: Request, body: HistoryRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request), "history", _model_arguments(body), current_executor(request)
        )
        return _success(result)

    @app.post("/api/v1/documents")
    async def documents(
        request: Request, body: DocumentListRequest
    ) -> JSONResponse:
        service_instance = current_service(request)
        if not callable(getattr(service_instance, "list_documents", None)):
            return _success(
                {
                    "schema": "rockskv.document-list.v1",
                    "availability": "NOT_AVAILABLE",
                    "source_type": "NOT_OBSERVED",
                    "authority": "SERVICE_CAPABILITY",
                    "scope": (
                        "TENANT" if body.tenant_id is not None else "ALL_TENANTS"
                    ),
                    "documents": [],
                    "observed_count": None,
                    "next_cursor": None,
                    "complete": None,
                    "reason_code": "DOCUMENT_SCAN_NOT_EXPOSED",
                    "reason": (
                        "this service supports exact-key reads but does not "
                        "expose a bounded document-index scan"
                    ),
                }
            )
        result = await _call_service(
            service_instance,
            "list_documents",
            _model_arguments(body),
            current_executor(request),
        )
        return _success(result)

    @app.post("/api/v1/patch")
    async def patch(request: Request, body: PatchRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request), "patch", _model_arguments(body), current_executor(request)
        )
        return _success(result)

    @app.post("/api/v1/patch-multi")
    async def native_compound_patch(request: Request, body: NativeCompoundPatchRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request), "patch_multi", _model_arguments(body), current_executor(request)
        )
        return _success(result)

    @app.post("/api/v1/edit-preview")
    async def edit_preview(
        request: Request, body: EditPreviewRequest
    ) -> JSONResponse:
        result = await _call_service(
            current_service(request),
            "preview_document_edit",
            _model_arguments(body),
            current_executor(request),
        )
        return _success(result)

    @app.post("/api/v1/save-document")
    async def save_document(
        request: Request, body: SaveDocumentRequest
    ) -> JSONResponse:
        result = await _call_service(
            current_service(request),
            "save_document",
            _model_arguments(body),
            current_executor(request),
        )
        return _success(result, status_code=201)

    @app.post("/api/v1/selector-preview")
    async def selector_preview(request: Request, body: SelectorPreviewRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request), "preview_representation_selector",
            _model_arguments(body), current_executor(request),
        )
        return _success(result)

    @app.post("/api/v1/delete")
    async def delete(request: Request, body: DeleteRequest) -> JSONResponse:
        arguments = _model_arguments(body)
        arguments.pop("confirm_doc_id")
        result = await _call_service(
            current_service(request), "delete", arguments, current_executor(request)
        )
        return _success(result)

    @app.post("/api/v1/analyze")
    async def analyze(request: Request, body: AnalyzeRequest) -> JSONResponse:
        arguments = _model_arguments(body)
        metrics_mode = arguments.pop("request_metrics", "none")
        measurement_id = arguments.pop("measurement_id", None)
        collector = request.app.state.request_metrics
        internal_metrics = bool(getattr(current_service(request), "internal_request_metrics_available", False))
        if metrics_mode == "exclusive_demo" and collector is None and not internal_metrics:
            raise BackendUnavailable(
                "qualified request metrics are not enabled for this server",
                capability="exclusive_demo_request_metrics",
            )
        if collector is None:
            if metrics_mode == "exclusive_demo" and internal_metrics:
                arguments["profile_request_id"] = measurement_id
            result = await _call_service(
                current_service(request), "analyze", arguments, current_executor(request)
            )
        else:
            service_instance = current_service(request)
            method = getattr(service_instance, "analyze", None)
            if method is None or not callable(method):
                raise RuntimeError("service does not implement analyze()")
            result = await _call_sync_in_executor(
                current_executor(request),
                lambda: collector.run(
                    lambda: method(**arguments),
                    measure=metrics_mode == "exclusive_demo",
                    measurement_id=measurement_id,
                ),
            )
        return _success(result)

    @app.post("/api/v1/compact")
    async def compact(request: Request, body: CompactRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request), "compact", _model_arguments(body), current_executor(request)
        )
        return _success(result)

    @app.post("/api/v1/maintenance-decision")
    async def maintenance_decision(
        request: Request, body: MaintenanceDecisionRequest
    ) -> JSONResponse:
        result = await _call_service(
            current_service(request),
            "maintenance_decision",
            _model_arguments(body),
            current_executor(request),
        )
        return _success(result)

    @app.post("/api/v1/opportunity-compact")
    async def opportunity_compact(
        request: Request, body: OpportunityCompactRequest
    ) -> JSONResponse:
        result = await _call_service(
            current_service(request),
            "opportunity_compact",
            _model_arguments(body),
            current_executor(request),
        )
        return _success(result)

    @app.post("/api/v1/cache-status")
    async def cache_status(request: Request, body: CacheStatusRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request),
            "cache_status",
            _model_arguments(body),
            current_executor(request),
        )
        return _success(result)

    @app.post("/api/v1/cache-prepare")
    async def cache_prepare(
        request: Request, body: CachePrepareRequest
    ) -> JSONResponse:
        result = await _call_service(
            current_service(request),
            "prepare_cache",
            _model_arguments(body),
            current_executor(request),
        )
        return _success(result)

    @app.post("/api/v1/gc")
    async def gc(request: Request, body: GCRequest) -> JSONResponse:
        result = await _call_service(
            current_service(request), "gc", _model_arguments(body), current_executor(request)
        )
        return _success(result)

    @app.post("/api/v1/stop", include_in_schema=False)
    async def stop_owned_server(request: Request) -> JSONResponse:
        if shutdown_token is None or shutdown_callback is None:
            return _failure(
                status_code=404,
                code="STOP_NOT_CONFIGURED",
                message="this server has no remotely owned stop channel",
            )
        authorization = request.headers.get("authorization", "")
        expected = f"Bearer {shutdown_token}"
        if not hmac.compare_digest(authorization, expected):
            return _failure(
                status_code=403,
                code="STOP_FORBIDDEN",
                message="owned stop token is invalid",
            )
        loop = asyncio.get_running_loop()
        loop.call_soon(shutdown_callback)
        return _success(
            {
                "status": "STOPPING",
                "scope": "THIS_EXACT_LOCAL_SERVER",
            },
            status_code=202,
        )

    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(ALLOWED_HTTP_HOSTS),
        www_redirect=False,
    )
    app.add_middleware(_SecurityHeadersMiddleware)
    return app


__all__ = [
    "ALLOWED_BIND_HOSTS",
    "CONTENT_SECURITY_POLICY",
    "DEFAULT_BIND_HOST",
    "REQUIRED_WORKER_COUNT",
    "create_app",
]
