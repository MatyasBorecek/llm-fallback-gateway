"""POST /v1/chat/completions (OpenAI-compatible subset, with SSE streaming)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llm_gateway import metrics
from llm_gateway.api.deps import GatewayDep, TokenDep
from llm_gateway.config import Settings
from llm_gateway.errors import GatewayError, error_event_payload, request_id_of
from llm_gateway.providers.base import ErrorClass, UpstreamError
from llm_gateway.router import (
    STREAM_MAX_OUTCOME,
    Route,
    Router,
    StreamHandle,
    Target,
    count_tokens,
    tried_count,
)
from llm_gateway.schemas import Attempt, ChatChunk, ChatRequest, ChatResponse, ErrorBody
from llm_gateway.sse import DONE, format_data, format_event, with_heartbeat
from llm_gateway.state import Gateway

log = logging.getLogger("llm_gateway.api")

router = APIRouter(tags=["chat"])

_ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorBody, "description": desc}
    for code, desc in {
        400: "The selected upstream rejected the request (`upstream_bad_request`).",
        401: "Missing or invalid token.",
        403: "Token may not use this profile or direct targets.",
        404: "Unknown profile or target.",
        413: "Request body larger than 256 KB.",
        422: "Request body failed validation.",
        429: "Rate limit of the token exceeded; see `Retry-After`.",
        502: "Every tried target failed.",
        503: "No target of the chain is available.",
        504: "No answer within the profile deadline.",
    }.items()
}

_STREAM_DOC: dict[int | str, dict[str, Any]] = {
    200: {
        "description": "JSON completion, or an SSE stream of `chat.completion.chunk` objects "
        "ended by `data: [DONE]` when `stream` is true. A failure inside the stream is sent as "
        "`event: error` (types `midstream_error` and `stream_max_duration`) before `[DONE]`. "
        "With `GATEWAY_STREAM_EARLY_HEADERS` the response starts before any target answered, "
        "without `X-Gateway-*` headers, and chain failures (`all_targets_failed`, "
        "`no_provider_available`, `deadline_exceeded`, `upstream_bad_request`) arrive the same "
        "way, with their HTTP code in `status`.",
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
    }
}


def _headers(target: Target, attempts: list[Attempt]) -> dict[str, str]:
    return {
        "X-Gateway-Provider": target.provider,
        "X-Gateway-Model": target.model,
        "X-Gateway-Attempts": str(tried_count(attempts)),
    }


def _chunk_json(chunk: ChatChunk, target: Target, first: ChatChunk) -> dict[str, Any]:
    """All chunks of one stream share the first chunk's `id` and `created`, as in OpenAI's API."""
    chunk.model = target.name
    chunk.id = first.id
    chunk.created = first.created
    return chunk.model_dump(exclude_none=True)


@router.post(
    "/v1/chat/completions",
    response_model=ChatResponse,
    responses={**_STREAM_DOC, **_ERRORS},
    summary="Create a chat completion",
)
async def chat_completions(
    body: ChatRequest, request: Request, token: TokenDep, gw: GatewayDep
) -> Any:
    """Answer a conversation with the first working target of the chosen profile.

    `model` is `profile:<name>` (chain with fallback) or `<provider>/<model>` (one target,
    needs a token with `*`). Response headers `X-Gateway-Provider`, `X-Gateway-Model` and
    `X-Gateway-Attempts` tell which target answered.
    """
    route = gw.router.resolve(body.model, token)
    start = time.perf_counter()
    request_id = request_id_of(request)
    if body.stream and gw.settings.stream_early_headers:
        return _stream_response(_sse(gw, body, route, start, request_id), gw.settings)
    metrics.INFLIGHT.inc()
    if not body.stream:
        try:
            result = await gw.router.complete(body, route)
        finally:
            metrics.INFLIGHT.dec()
        metrics.OVERHEAD.labels("false").observe(
            max(0.0, time.perf_counter() - start - result.upstream_s)
        )
        log.info(
            "chat_completion",
            extra={
                "request_id": request_id,
                "token": token.name,
                "profile": route.label,
                "target": result.target.name,
                "attempts": tried_count(result.attempts),
            },
        )
        return JSONResponse(
            result.response.model_dump(), headers=_headers(result.target, result.attempts)
        )

    try:
        handle = await gw.router.open_stream(body, route)
    except BaseException:
        metrics.INFLIGHT.dec()
        raise
    return _stream_response(
        _sse(gw, body, route, start, request_id, handle),
        gw.settings,
        _headers(handle.target, handle.attempts),
    )


def _stream_response(
    events: AsyncIterator[str], settings: Settings, headers: dict[str, str] | None = None
) -> StreamingResponse:
    return StreamingResponse(
        with_heartbeat(events, settings.stream_ping_s),
        media_type="text/event-stream",
        headers={**(headers or {}), "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _remaining(start: float, max_s: float) -> float:
    return max_s - (time.perf_counter() - start)


def _cap_event(max_s: float, request_id: str | None) -> str:
    return format_event(
        "error",
        {
            "error": {
                "type": STREAM_MAX_OUTCOME,
                "message": f"stream exceeded the maximum duration of {max_s:g}s",
                "request_id": request_id,
            }
        },
    )


async def _sse(
    gw: Gateway,
    body: ChatRequest,
    route: Route,
    start: float,
    request_id: str | None,
    handle: StreamHandle | None = None,
) -> AsyncIterator[str]:
    """Events of one stream. Owns the INFLIGHT slot taken for it, so it is released exactly once.

    Without `handle` (early headers) the response is already open: the slot is taken here and the
    chain is walked inside the generator, with failures reported as an `event: error`.
    Otherwise `handle` came from `open_stream` and the caller took the slot before.
    """
    max_s = gw.settings.stream_max_s
    if handle is None:
        metrics.INFLIGHT.inc()
    try:
        if handle is None:
            try:
                async with asyncio.timeout(_remaining(start, max_s)) as limit:
                    handle = await gw.router.open_stream(body, route)
            except GatewayError as exc:
                yield format_event("error", error_event_payload(exc, request_id))
                yield DONE
                return
            except TimeoutError:
                if not limit.expired():
                    raise
                log.warning("stream_max_duration", extra={"phase": "before_first_chunk"})
                yield _cap_event(max_s, request_id)
                yield DONE
                return
            except Exception:  # headers are out already: end with a terminal event, not a cut
                log.exception("stream_open_failed", extra={"request_id": request_id})
                yield format_event(
                    "error",
                    {
                        "error": {
                            "type": "internal_error",
                            "message": "internal error",
                            "request_id": request_id,
                            "status": 500,
                        }
                    },
                )
                yield DONE
                return
        async with contextlib.aclosing(
            _relay(handle, gw.router, start, request_id, max_s)
        ) as events:
            async for event in events:
                yield event
    finally:
        metrics.INFLIGHT.dec()


async def _relay(
    handle: StreamHandle, router_: Router, start: float, request_id: str | None, max_s: float
) -> AsyncGenerator[str]:
    target = handle.target
    upstream_wait = handle.upstream_s
    try:
        for lead in handle.leading:
            yield format_data(_chunk_json(lead, target, handle.first))
            _count(lead, target)
        metrics.STREAM_TTFB.labels(handle.route.label).observe(time.perf_counter() - start)
        while True:
            remaining = _remaining(start, max_s)
            if remaining <= 0:
                router_.stream_capped(handle)
                yield _cap_event(max_s, request_id)
                yield DONE
                return
            limit = asyncio.timeout(remaining)
            t0 = time.perf_counter()
            try:
                async with limit:
                    chunk = await anext(handle.rest)
            except StopAsyncIteration:
                break
            except TimeoutError:
                if not limit.expired():
                    raise
                router_.stream_capped(handle)
                yield _cap_event(max_s, request_id)
                yield DONE
                return
            finally:
                upstream_wait += time.perf_counter() - t0
            _count(chunk, target)
            yield format_data(_chunk_json(chunk, target, handle.first))
        yield DONE
    except Exception as exc:  # never let a bug end the stream without a terminal event
        err = (
            exc
            if isinstance(exc, UpstreamError)
            else UpstreamError(
                ErrorClass.PROTOCOL,
                f"unexpected {type(exc).__name__}: {exc}",
                provider=target.provider,
                model=target.model,
            )
        )
        router_.stream_failed(handle, err)
        yield format_event(
            "error",
            {
                "error": {
                    "type": "midstream_error",
                    "message": f"{target.name}: {err.error_class.value}",
                    "request_id": request_id,
                }
            },
        )
        yield DONE
    finally:
        aclose = getattr(handle.rest, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):  # best effort cleanup of the upstream stream
                await aclose()
        metrics.OVERHEAD.labels("true").observe(
            max(0.0, time.perf_counter() - start - upstream_wait)
        )


def _count(chunk: ChatChunk, target: Target) -> None:
    if chunk.usage is not None:
        count_tokens(target.provider, chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
