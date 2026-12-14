"""Adapter for OpenAI-compatible chat completion servers (e.g. Mistral AI, Ollama, vLLM)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from llm_gateway.config import OpenAICompatProviderConfig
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


def _usage(raw: Any) -> Usage | None:
    if not isinstance(raw, dict):
        return None
    prompt = int(raw.get("prompt_tokens") or 0)
    completion = int(raw.get("completion_tokens") or 0)
    return Usage.of(prompt, completion)


class OpenAICompatProvider:
    type = "openai_compat"

    def __init__(
        self,
        name: str,
        cfg: OpenAICompatProviderConfig,
        client: httpx.AsyncClient,
        api_key: str | None,
    ) -> None:
        self.name = name
        self.cfg = cfg
        self._client = client
        self._api_key = api_key
        self._url = cfg.base_url.rstrip("/") + "/chat/completions"

    async def list_models(self) -> list[str]:
        return list(self.cfg.models)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _body(self, req: ChatRequest, model: str, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump() for m in req.messages],
            "stream": stream,
        }
        if req.temperature is not None:
            body["temperature"] = req.temperature
        if req.max_tokens is not None:
            body["max_tokens"] = req.max_tokens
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
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            if not isinstance(content, str):
                raise TypeError("content is not a string")
            finish = choice.get("finish_reason") or "stop"
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise self._error(ErrorClass.PROTOCOL, f"unreadable response: {exc}", model) from exc
        return ChatResponse(
            model=model,
            choices=[Choice(message=AssistantMessage(content=content), finish_reason=finish)],
            usage=_usage(data.get("usage")) or Usage(),
        )

    async def stream(
        self, req: ChatRequest, model: str, timeout: Timeouts
    ) -> AsyncIterator[ChatChunk]:
        try:
            async with self._client.stream(
                "POST",
                self._url,
                json=self._body(req, model, stream=True),
                headers=self._headers() | {"Accept": "text/event-stream"},
                timeout=timeout.to_httpx(),
            ) as resp:
                if resp.status_code >= 400:
                    raise self._status_error(resp.status_code, await resp.aread(), model)
                done = False
                async for ev in parse_sse(resp.aiter_lines()):
                    if ev.data.strip() == "[DONE]":
                        done = True
                        break
                    yield self._parse_chunk(ev.data, model)
                if not done:
                    raise self._error(ErrorClass.PROTOCOL, "stream ended without [DONE]", model)
        except httpx.HTTPError as exc:
            raise self._error(
                classify_exception(exc), f"{type(exc).__name__}: {exc}", model
            ) from exc

    def _parse_chunk(self, data: str, model: str) -> ChatChunk:
        try:
            obj = json.loads(data)
            if "error" in obj:
                raise self._error(
                    ErrorClass.SERVER_ERROR, f"error event: {short_body(json.dumps(obj))}", model
                )
            choices = obj.get("choices") or []
            usage = _usage(obj.get("usage"))
            if not choices:
                return ChatChunk(
                    model=model, choices=[ChunkChoice(delta=ChunkDelta())], usage=usage
                )
            choice = choices[0]
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if content is not None and not isinstance(content, str):
                raise TypeError("delta content is not a string")
            role = "assistant" if delta.get("role") == "assistant" else None
            return ChatChunk(
                model=model,
                choices=[
                    ChunkChoice(
                        delta=ChunkDelta(role=role, content=content),
                        finish_reason=choice.get("finish_reason"),
                    )
                ],
                usage=usage,
            )
        except UpstreamError:
            raise
        except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
            raise self._error(
                ErrorClass.PROTOCOL, f"unreadable stream chunk: {exc}", model
            ) from exc
