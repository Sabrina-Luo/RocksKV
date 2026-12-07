"""Thin inference adapters for a long-lived vLLM/LMCache product runtime."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, ContextManager, Mapping, Protocol, Sequence

from revkv.r2.identity import token_ids_sha256

from .trace import trace_function


class BackendError(RuntimeError):
    code = "BACKEND_ERROR"

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": self.message, "details": self.details}


class BackendUnavailable(BackendError):
    code = "BACKEND_UNAVAILABLE"


class BackendProtocolError(BackendError):
    code = "BACKEND_PROTOCOL_ERROR"


class BackendCompletionUnknown(BackendError):
    """The request may still be executing after the client lost its response."""

    code = "BACKEND_COMPLETION_UNKNOWN"


@dataclass(frozen=True)
class BackendCapabilities:
    backend: str
    model: str
    profile: str
    external_lmcache: bool
    native_apc: bool
    per_request_cache_stats: bool
    scoped_reclaim: bool
    coarse_reclaim: bool
    l1: bool
    l2: bool

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class BackendResult:
    answer: str
    backend: str
    model: str
    profile: str
    input_tokens: int
    output_tokens: int
    finish_reason: str | None
    native_cached_tokens: int | None
    external_retrieved_tokens: int | None
    external_extra_cached_tokens: int | None
    l1_hit_tokens: int | None
    l2_read_tokens: int | None
    ttft_seconds: float | None
    e2e_seconds: float
    lifecycle_status: str
    raw_usage: Mapping[str, Any]
    output_token_ids: tuple[int, ...] | None = None
    output_token_ids_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "raw_usage": dict(self.raw_usage),
        }


class InferenceBackend(Protocol):
    def recovery_owner_mode(self) -> str: ...

    def health(self) -> Mapping[str, Any]: ...

    def capabilities(self) -> BackendCapabilities: ...

    def analyze(
        self,
        *,
        token_ids: Sequence[int],
        request_id: str,
        cache_namespace: str,
        max_tokens: int,
    ) -> BackendResult: ...

    def reclaim(self, *, cache_namespace: str) -> Mapping[str, Any]: ...

    def close(self) -> Mapping[str, Any]: ...


class RuntimeController(Protocol):
    def health(self) -> Mapping[str, Any]: ...

    def capabilities(self) -> Mapping[str, Any]: ...

    def request_admission(self) -> ContextManager[None]: ...

    def coarse_reclaim(
        self, *, cache_namespace: str
    ) -> Mapping[str, Any]: ...

    def close(self) -> Mapping[str, Any]: ...

    def resume_admission(self) -> Mapping[str, Any]: ...

    def recovery_binding(
        self, *, require_admission_closed: bool = False
    ) -> Mapping[str, Any]: ...


class UnavailableBackend:
    """Honest storage-only mode; it never emits a synthetic answer."""

    def __init__(self, *, reason: str, profile: str = "storage-only") -> None:
        self.reason = reason
        self.profile = profile

    def recovery_owner_mode(self) -> str:
        """Declare that this adapter owns no inference runtime."""

        return "NO_RUNTIME"

    def health(self) -> Mapping[str, Any]:
        return {"healthy": False, "reason": self.reason, "profile": self.profile}

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend="UNAVAILABLE",
            model="NONE",
            profile=self.profile,
            external_lmcache=False,
            native_apc=False,
            per_request_cache_stats=False,
            scoped_reclaim=False,
            coarse_reclaim=False,
            l1=False,
            l2=False,
        )

    def analyze(self, **_: Any) -> BackendResult:
        raise BackendUnavailable(self.reason, profile=self.profile)

    def reclaim(self, *, cache_namespace: str) -> Mapping[str, Any]:
        return {
            "status": "NOT_AVAILABLE",
            "cache_namespace": cache_namespace,
            "physical_reclaim": False,
            "reason": self.reason,
        }

    def close(self) -> Mapping[str, Any]:
        return {
            "status": "NO_RUNTIME",
            "cleanup_verified": True,
            "service_close_safe": True,
            "physical_processes_started": False,
            "physical_cache_cleared": False,
        }


class VllmHttpBackend:
    """Call an already-owned long-lived OpenAI-compatible vLLM runtime.

    Process launch/ownership belongs to the runtime controller.  This adapter
    sends exact prompt token IDs and a generation namespace through the
    supported ``cache_salt`` request field, then reports direct response stats.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        profile: str,
        external_lmcache: bool,
        native_apc: bool,
        request_timeout_seconds: float = 180.0,
        l1: bool = True,
        l2: bool = False,
        scoped_reclaim: bool = False,
        coarse_reclaim: bool = True,
    ) -> None:
        if not base_url.startswith("http://127.0.0.1:") and not base_url.startswith(
            "http://localhost:"
        ):
            raise ValueError("E1 prototype backend must be localhost")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.profile = profile
        self.external_lmcache = bool(external_lmcache)
        self.native_apc = bool(native_apc)
        self.timeout = float(request_timeout_seconds)
        self.l1 = bool(l1)
        self.l2 = bool(l2)
        self.scoped_reclaim = bool(scoped_reclaim)
        self.coarse_reclaim = bool(coarse_reclaim)

    def recovery_owner_mode(self) -> str:
        """A bare HTTP adapter cannot prove who owns its remote runtime."""

        return "UNMANAGED_RUNTIME"

    @trace_function(
        "backend.http",
        attribute_parameters=("path", "method", "completion_may_be_unknown"),
        attributes={"endpoint_scope": "loopback"},
    )
    def _json_request(
        self,
        path: str,
        *,
        method: str = "GET",
        value: Mapping[str, Any] | None = None,
        completion_may_be_unknown: bool = False,
    ) -> Any:
        data = None
        headers = {"Accept": "application/json"}
        if value is not None:
            data = json.dumps(value, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=self.timeout) as response:
                payload = response.read()
        except urllib.error.HTTPError as exc:
            # The server produced an HTTP response, so this request is no
            # longer in an unknown in-flight state even though it failed.
            raise BackendProtocolError(
                "vLLM rejected the completion request",
                endpoint=self.base_url,
                http_status=exc.code,
            ) from exc
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            error_type = (
                BackendCompletionUnknown
                if completion_may_be_unknown
                else BackendUnavailable
            )
            raise error_type(
                (
                    "vLLM completion may still be executing after transport loss"
                    if completion_may_be_unknown
                    else "long-lived vLLM endpoint is unavailable"
                ),
                endpoint=self.base_url,
                cause=type(exc).__name__,
                completion_confirmed=False if completion_may_be_unknown else True,
            ) from exc
        try:
            return json.loads(payload.decode("utf-8")) if payload else {}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendProtocolError("backend response is not UTF-8 JSON") from exc

    def health(self) -> Mapping[str, Any]:
        try:
            self._json_request("/health")
        except BackendError as exc:
            return {"healthy": False, **exc.to_dict()}
        return {
            "healthy": True,
            "backend": "vLLM+LMCache" if self.external_lmcache else "vLLM_NATIVE",
            "model": self.model,
            "profile": self.profile,
        }

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend="vLLM+LMCache" if self.external_lmcache else "vLLM_NATIVE",
            model=self.model,
            profile=self.profile,
            external_lmcache=self.external_lmcache,
            native_apc=self.native_apc,
            per_request_cache_stats=self.external_lmcache,
            scoped_reclaim=self.scoped_reclaim,
            coarse_reclaim=self.coarse_reclaim,
            l1=self.l1,
            l2=self.l2,
        )

    @trace_function(
        "backend.analyze",
        request_id_parameter="request_id",
        attribute_parameters=("max_tokens",),
    )
    def analyze(
        self,
        *,
        token_ids: Sequence[int],
        request_id: str,
        cache_namespace: str,
        max_tokens: int,
    ) -> BackendResult:
        values = list(token_ids)
        if not values or not all(
            isinstance(token, int) and not isinstance(token, bool) and token >= 0
            for token in values
        ):
            raise BackendProtocolError("prompt token IDs are invalid")
        if not isinstance(request_id, str) or not request_id or "\x00" in request_id:
            raise BackendProtocolError("request_id is invalid")
        if (
            not isinstance(cache_namespace, str)
            or not cache_namespace
            or len(cache_namespace) > 128
            or any(
                character
                not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-"
                for character in cache_namespace
            )
        ):
            raise BackendProtocolError("cache namespace is invalid")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise BackendProtocolError("max_tokens must be a positive integer")
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": values,
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 20261101,
            "stream": False,
            "request_id": request_id,
            "return_token_ids": True,
            "cache_salt": cache_namespace,
        }
        if self.external_lmcache:
            body["kv_transfer_params"] = {"cached_token_stats": True}
        started = time.monotonic()
        response = self._json_request(
            "/v1/completions",
            method="POST",
            value=body,
            completion_may_be_unknown=True,
        )
        elapsed = max(0.0, time.monotonic() - started)
        if not isinstance(response, Mapping):
            raise BackendProtocolError("completion response must be a mapping")
        choices = response.get("choices")
        usage = response.get("usage")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], Mapping)
            or not isinstance(usage, Mapping)
        ):
            raise BackendProtocolError("completion response has invalid choices or usage")
        choice = choices[0]
        answer = choice.get("text")
        if not isinstance(answer, str):
            raise BackendProtocolError("completion text is absent")
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if prompt_tokens != len(values) or isinstance(completion_tokens, bool) or not isinstance(
            completion_tokens, int
        ):
            raise BackendProtocolError("backend token counts do not match the request")
        prompt_details = usage.get("prompt_tokens_details")
        native_cached: int | None = None
        if isinstance(prompt_details, Mapping):
            candidate = prompt_details.get("cached_tokens")
            if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate >= 0:
                native_cached = candidate
        stats: Mapping[str, Any] | None = None
        transfer = response.get("kv_transfer_params")
        if isinstance(transfer, Mapping) and isinstance(
            transfer.get("cached_token_stats"), Mapping
        ):
            stats = transfer["cached_token_stats"]

        def stat(name: str) -> int | None:
            if stats is None:
                return None
            candidate = stats.get(name)
            if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate >= 0:
                return candidate
            return None

        output_ids = choice.get("token_ids")
        if not isinstance(output_ids, list) or not output_ids or not all(
            isinstance(token, int) and not isinstance(token, bool) and token >= 0
            for token in output_ids
        ):
            raise BackendProtocolError("completion output token IDs are invalid")
        output_token_ids = tuple(output_ids)
        completion_tokens = len(output_token_ids)
        connector_native = stat("num_vllm_cached_tokens")
        return BackendResult(
            answer=answer,
            backend="vLLM+LMCache" if self.external_lmcache else "vLLM_NATIVE",
            model=self.model,
            profile=self.profile,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            finish_reason=(
                choice.get("finish_reason")
                if isinstance(choice.get("finish_reason"), str)
                else None
            ),
            native_cached_tokens=(
                connector_native if connector_native is not None else native_cached
            ),
            external_retrieved_tokens=stat("num_lmcache_cached_tokens"),
            external_extra_cached_tokens=stat("num_lmcache_extra_cached_tokens"),
            l1_hit_tokens=None,
            l2_read_tokens=None,
            ttft_seconds=None,
            e2e_seconds=elapsed,
            lifecycle_status="RUNTIME_STILL_OWNED_LONG_LIVED",
            raw_usage=dict(usage),
            output_token_ids=output_token_ids,
            output_token_ids_sha256=token_ids_sha256(output_token_ids),
        )

    def reclaim(self, *, cache_namespace: str) -> Mapping[str, Any]:
        if self.scoped_reclaim:
            return {
                "status": "SCOPED_RECLAIM_REQUIRES_RUNTIME_CONTROLLER",
                "cache_namespace": cache_namespace,
                "physical_reclaim": False,
            }
        return {
            "status": "COARSE_MAINTENANCE_REQUIRED",
            "cache_namespace": cache_namespace,
            "physical_reclaim": False,
            "requires_drain": True,
            "impact": "all cache entries in the dedicated runtime become cold",
        }

    def close(self) -> Mapping[str, Any]:
        return {
            "status": "ADAPTER_CLOSED_RUNTIME_UNCHANGED",
            "cleanup_verified": False,
            "reason": "runtime ownership belongs to the E1 runtime controller",
        }


class ManagedVllmBackend:
    """Bind the HTTP adapter to its exact owned long-lived runtime.

    Admission references cover the complete synchronous vLLM request.  A
    maintenance reclaim therefore cannot stop either process until every
    request has returned or cancellation has been confirmed by that request's
    caller.
    """

    def __init__(
        self, *, controller: RuntimeController, adapter: VllmHttpBackend
    ) -> None:
        self.controller = controller
        self.adapter = adapter

    def recovery_owner_mode(self) -> str:
        return "OWNED_RUNTIME"

    def recovery_binding(
        self, *, require_admission_closed: bool = False
    ) -> Mapping[str, Any]:
        return self.controller.recovery_binding(
            require_admission_closed=require_admission_closed
        )

    def _close_owned_runtime(self) -> dict[str, Any]:
        result = dict(self.controller.close())
        cleanup_verified = result.get("cleanup_verified") is True
        processes_started = result.get("physical_processes_started") is True
        # Service shutdown safety and physical cache deletion are different
        # facts.  A controller closed before launch is safe to discard, but it
        # proves nothing about cache objects from another incarnation.
        result["service_close_safe"] = cleanup_verified
        result["physical_cache_cleared"] = (
            cleanup_verified and processes_started
        )
        return result

    def health(self) -> Mapping[str, Any]:
        runtime = dict(self.controller.health())
        endpoint = dict(self.adapter.health())
        return {
            "healthy": runtime.get("healthy") is True
            and endpoint.get("healthy") is True,
            "runtime": runtime,
            "endpoint": endpoint,
        }

    def capabilities(self) -> BackendCapabilities:
        return self.adapter.capabilities()

    @trace_function(
        "backend.managed_analyze",
        request_id_parameter="request_id",
        attribute_parameters=("max_tokens",),
    )
    def analyze(
        self,
        *,
        token_ids: Sequence[int],
        request_id: str,
        cache_namespace: str,
        max_tokens: int,
    ) -> BackendResult:
        unknown: BackendCompletionUnknown | None = None
        try:
            with self.controller.request_admission():
                return self.adapter.analyze(
                    token_ids=token_ids,
                    request_id=request_id,
                    cache_namespace=cache_namespace,
                    max_tokens=max_tokens,
                )
        except BackendCompletionUnknown as exc:
            unknown = exc
        # The admission reference is now released, but the remote engine may
        # still be running.  Stop the exact owned runtime before telling the
        # service whether its persistent snapshot lease may be released.
        try:
            closeout = self._close_owned_runtime()
        except Exception as close_exc:
            closeout = {
                "status": "OWNED_RUNTIME_CLOSE_FAILED",
                "cleanup_verified": False,
                "error": type(close_exc).__name__,
                "message": str(close_exc),
            }
        cleanup_verified = closeout.get("physical_cache_cleared") is True
        assert unknown is not None
        details = dict(unknown.details)
        details.update(
            owned_runtime_close=closeout,
            completion_confirmed=cleanup_verified,
        )
        raise BackendCompletionUnknown(
            unknown.message,
            **details,
        ) from unknown

    def reclaim(self, *, cache_namespace: str) -> Mapping[str, Any]:
        return self.controller.coarse_reclaim(cache_namespace=cache_namespace)

    def finalize_coarse_reclaim(self) -> Mapping[str, Any]:
        """Reopen admission only after service metadata invalidation commits."""

        return self.controller.resume_admission()

    def close(self) -> Mapping[str, Any]:
        return self._close_owned_runtime()


__all__ = [
    "BackendCapabilities",
    "BackendCompletionUnknown",
    "BackendError",
    "BackendProtocolError",
    "BackendResult",
    "BackendUnavailable",
    "InferenceBackend",
    "ManagedVllmBackend",
    "UnavailableBackend",
    "VllmHttpBackend",
]
