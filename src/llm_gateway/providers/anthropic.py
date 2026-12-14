"""Adapter for the Anthropic Messages API (native format, not OpenAI-compatible)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llm_gateway.config import AnthropicProviderConfig
from llm_gateway.providers.base import (
    ErrorClass,
    Timeouts,
    UpstreamError,
    classify_exception,
    classify_status,
    short_body,
)
from llm_gateway.schemas import (
    AssistantMessage,
    ChatChunk,
    ChatRequest,
    ChatResponse,
    Choice,
    ChunkChoice,
    ChunkDelta,
    Usage,
)
from llm_gateway.sse import parse_sse

_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
}

_STREAM_ERROR_CLASSES = {
    "overloaded_error": ErrorClass.SERVER_ERROR,
    "api_error": ErrorClass.SERVER_ERROR,
    "rate_limit_error": ErrorClass.RATE_LIMITED,
    "authentication_error": ErrorClass.AUTH,
    "permission_error": ErrorClass.AUTH,
    "invalid_request_error": ErrorClass.BAD_REQUEST,
    "not_found_error": ErrorClass.NOT_FOUND,
    "request_too_large": ErrorClass.TOO_LARGE,
}


def to_anthropic_messages(req: ChatRequest) -> tuple[str | None, list[dict[str, str]]]:
    """Split system messages out and merge consecutive messages of the same role."""
    system_parts: list[str] = []
    messages: list[dict[str, str]] = []
    for m in req.messages:
        if m.role == "system":
            system_parts.append(m.content)
        elif messages and messages[-1]["role"] == m.role:
            messages[-1]["content"] += "\n\n" + m.content
        else:
            messages.append({"role": m.role, "content": m.content})
    system = "\n\n".join(system_parts) if system_parts else None
    return system, messages


class AnthropicProvider:
    type = "anthropic"

    def __init__(
        self,
        name: str,
        cfg: AnthropicProviderConfig,
        client: httpx.AsyncClient,
        api_key: str,
    ) -> None:
        self.name = name
        self.cfg = cfg
        self._client = client
        self._api_key = api_key
        self._url = cfg.base_url.rstrip("/") + "/v1/messages"

    async def list_models(self) -> list[str]:
        return list(self.cfg.models)

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": self.cfg.api_version,
            "content-type": "application/json",
        }

    def _body(self, req: ChatRequest, model: str, stream: bool) -> dict[str, Any]:
        system, messages = to_anthropic_messages(req)
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": req.max_tokens or self.cfg.default_max_tokens,
            "messages": messages,
        }
        if system:
            body["system"] = system
        if req.temperature is not None:
            # The Messages API accepts 0..1; the OpenAI-style range is 0..2.
            body["temperature"] = min(req.temperature, 1.0)
        if stream:
            body["stream"] = True
        return body

    def _error(
        self, cls: ErrorClass, msg: str, model: str, status: int | None = None
    ) -> UpstreamError:
        return UpstreamError(cls, msg, provider=self.name, model=model, status=status)

    def _status_error(self, status: int, body: bytes, model: str) -> UpstreamError:
        return self._error(
            classify_status(status), f"upstream HTTP {status}: {short_body(body)}", model, status
        )

    async def complete(self, req: ChatRequest, model: str, timeout: Timeouts) -> ChatResponse:
        try:
            resp = await self._client.post(
                self._url,
                json=self._body(req, model, stream=False),
                headers=self._headers(),
                timeout=timeout.to_httpx(),
            )
        except httpx.HTTPError as exc:
            raise self._error(
                classify_exception(exc), f"{type(exc).__name__}: {exc}", model
            ) from exc
        if resp.status_code >= 400:
            raise self._status_error(resp.status_code, resp.content, model)
        try:
            data = resp.json()
            text = "".join(
                block["text"] for block in data["content"] if block.get("type") == "text"
            )
            finish = _STOP_REASONS.get(data.get("stop_reason") or "end_turn", "stop")
            usage_raw = data.get("usage") or {}
            usage = Usage.of(
                int(usage_raw.get("input_tokens") or 0), int(usage_raw.get("output_tokens") or 0)
            )
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise self._error(ErrorClass.PROTOCOL, f"unreadable response: {exc}", model) from exc
        return ChatResponse(
            model=model,
            choices=[Choice(message=AssistantMessage(content=text), finish_reason=finish)],
            usage=usage,
        )

    async def stream(
        self, req: ChatRequest, model: str, timeout: Timeouts
    ) -> AsyncIterator[ChatChunk]:
        try:
            async with self._client.stream(
                "POST",
                self._url,
                json=self._body(req, model, stream=True),
                headers=self._headers() | {"accept": "text/event-stream"},
                timeout=timeout.to_httpx(),
            ) as resp:
                if resp.status_code >= 400:
                    raise self._status_error(resp.status_code, await resp.aread(), model)
                input_tokens = 0
                finish: str | None = None
                stopped = False
                first = True
                async for ev in parse_sse(resp.aiter_lines()):
                    obj = self._load(ev.data, model)
                    try:
                        kind = ev.event if ev.event != "message" else str(obj.get("type", ""))
                        if kind == "message_start":
                            usage_raw = _obj(_obj(obj.get("message")).get("usage"))
                            input_tokens = int(usage_raw.get("input_tokens") or 0)
                        elif kind == "content_block_delta":
                            delta = _obj(obj.get("delta"))
                            if delta.get("type") == "text_delta":
                                text = delta.get("text")
                                if not isinstance(text, str):
                                    raise self._error(
                                        ErrorClass.PROTOCOL, "text_delta without text", model
                                    )
                                role = "assistant" if first else None
                                first = False
                                yield ChatChunk(
                                    model=model,
                                    choices=[
                                        ChunkChoice(delta=ChunkDelta(role=role, content=text))
                                    ],
                                )
                        elif kind == "message_delta":
                            reason = _obj(obj.get("delta")).get("stop_reason")
                            finish = _STOP_REASONS.get(reason or "end_turn", "stop")
                            output_tokens = int(_obj(obj.get("usage")).get("output_tokens") or 0)
                            yield ChatChunk.text(
                                model, None, finish, Usage.of(input_tokens, output_tokens)
                            )
                        elif kind == "message_stop":
                            stopped = True
                            break
                        elif kind == "error":
                            err = _obj(obj.get("error"))
                            cls = _STREAM_ERROR_CLASSES.get(
                                str(err.get("type", "")), ErrorClass.SERVER_ERROR
                            )
                            raise self._error(
                                cls, f"error event: {short_body(json.dumps(err))}", model
                            )
                        # ping, content_block_start/stop and unknown events are ignored.
                    except (ValueError, TypeError, AttributeError) as exc:
                        raise self._error(
                            ErrorClass.PROTOCOL, f"unreadable stream event: {exc}", model
                        ) from exc
                if not stopped:
                    raise self._error(
                        ErrorClass.PROTOCOL, "stream ended without message_stop", model
                    )
        except httpx.HTTPError as exc:
            raise self._error(
                classify_exception(exc), f"{type(exc).__name__}: {exc}", model
            ) from exc

    def _load(self, data: str, model: str) -> dict[str, Any]:
        try:
            obj = json.loads(data)
        except ValueError as exc:
            raise self._error(
                ErrorClass.PROTOCOL, f"unreadable stream event: {exc}", model
            ) from exc
        if not isinstance(obj, dict):
            raise self._error(ErrorClass.PROTOCOL, "stream event is not an object", model)
        return obj


def _obj(value: Any) -> dict[str, Any]:
    """An event field that must be an object (or absent); anything else is a protocol error."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"expected an object, got {type(value).__name__}")
    return value
