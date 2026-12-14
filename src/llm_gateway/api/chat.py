"""POST /v1/chat/completions (OpenAI-compatible subset, with SSE streaming)."""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llm_gateway import metrics
from llm_gateway.api.deps import GatewayDep, TokenDep
from llm_gateway.errors import request_id_of
from llm_gateway.providers.base import ErrorClass, UpstreamError
from llm_gateway.router import Router, StreamHandle, Target, count_tokens, tried_count
from llm_gateway.schemas import Attempt, ChatChunk, ChatRequest, ChatResponse, ErrorBody
from llm_gateway.sse import DONE, format_data, format_event, with_heartbeat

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
        "ended by `data: [DONE]` when `stream` is true.",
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
                "request_id": request_id_of(request),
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
    stream = _sse(handle, gw.router, start, request_id_of(request))
    return StreamingResponse(
        with_heartbeat(stream, gw.settings.stream_ping_s),
        media_type="text/event-stream",
        headers={
            **_headers(handle.target, handle.attempts),
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _sse(
    handle: StreamHandle, router_: Router, start: float, request_id: str | None
) -> AsyncIterator[str]:
    target = handle.target
    upstream_wait = handle.upstream_s
    try:
        for lead in handle.leading:
            yield format_data(_chunk_json(lead, target, handle.first))
            _count(lead, target)
        metrics.STREAM_TTFB.labels(handle.route.label).observe(time.perf_counter() - start)
        while True:
            t0 = time.perf_counter()
            try:
                chunk = await anext(handle.rest)
            except StopAsyncIteration:
                break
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
        metrics.INFLIGHT.dec()
        metrics.OVERHEAD.labels("true").observe(
            max(0.0, time.perf_counter() - start - upstream_wait)
        )


def _count(chunk: ChatChunk, target: Target) -> None:
    if chunk.usage is not None:
        count_tokens(target.provider, chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
