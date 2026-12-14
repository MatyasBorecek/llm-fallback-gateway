"""Deterministic mock provider for tests, load tests and demos without API keys."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator

from llm_gateway.config import MockProviderConfig
from llm_gateway.providers.base import ErrorClass, Timeouts, UpstreamError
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

_REPLY = (
    "This is a simulated reply from the mock provider of the gateway, "
    "useful for tests and measurements without a real model."
)
_WORDS = _REPLY.split(" ")


def _word(i: int) -> str:
    word = _WORDS[i % len(_WORDS)]
    return word if i == 0 else " " + word


def _prompt_tokens(req: ChatRequest) -> int:
    return sum(len(m.content.split()) for m in req.messages)


class MockProvider:
    type = "mock"

    def __init__(self, name: str, cfg: MockProviderConfig) -> None:
        self.name = name
        self.cfg = cfg
        self._rng = random.Random(cfg.seed)

    async def list_models(self) -> list[str]:
        return list(self.cfg.models)

    def _check_model(self, model: str) -> None:
        if model not in self.cfg.models:
            raise UpstreamError(
                ErrorClass.BAD_REQUEST,
                f"model {model!r} not found",
                provider=self.name,
                model=model,
                status=404,
            )

    def _first_delay(self) -> float:
        jitter = (
            self._rng.uniform(-self.cfg.jitter_ms, self.cfg.jitter_ms) if self.cfg.jitter_ms else 0
        )
        return max(0.0, self.cfg.first_token_ms + jitter) / 1000

    def _completion_tokens(self, req: ChatRequest) -> int:
        if req.max_tokens is not None:
            return min(self.cfg.tokens, req.max_tokens)
        return self.cfg.tokens

    async def _maybe_fail(self, model: str, timeout: Timeouts) -> None:
        if self.cfg.error_rate <= 0 or self._rng.random() >= self.cfg.error_rate:
            return
        kind = ErrorClass(self.cfg.error_kind)
        if kind is ErrorClass.TIMEOUT:
            await asyncio.sleep(timeout.read)
        status = {
            ErrorClass.SERVER_ERROR: 500,
            ErrorClass.RATE_LIMITED: 429,
            ErrorClass.AUTH: 401,
            ErrorClass.BAD_REQUEST: 400,
        }.get(kind)
        raise UpstreamError(
            kind, f"simulated {kind.value}", provider=self.name, model=model, status=status
        )

    async def _sleep_within(self, seconds: float, model: str, timeout: Timeouts) -> None:
        if seconds > timeout.read:
            await asyncio.sleep(timeout.read)
            raise UpstreamError(
                ErrorClass.TIMEOUT, "simulated read timeout", provider=self.name, model=model
            )
        await asyncio.sleep(seconds)

    async def complete(self, req: ChatRequest, model: str, timeout: Timeouts) -> ChatResponse:
        self._check_model(model)
        await self._maybe_fail(model, timeout)
        n = self._completion_tokens(req)
        total = self._first_delay() + max(0, n - 1) * self.cfg.inter_token_ms / 1000
        await self._sleep_within(total, model, timeout)
        text = "".join(_word(i) for i in range(n))
        return ChatResponse(
            model=model,
            choices=[Choice(message=AssistantMessage(content=text), finish_reason="stop")],
            usage=Usage.of(_prompt_tokens(req), n),
        )

    async def stream(
        self, req: ChatRequest, model: str, timeout: Timeouts
    ) -> AsyncIterator[ChatChunk]:
        self._check_model(model)
        await self._maybe_fail(model, timeout)
        n = self._completion_tokens(req)
        await self._sleep_within(self._first_delay(), model, timeout)
        for i in range(n):
            if i > 0:
                await asyncio.sleep(self.cfg.inter_token_ms / 1000)
            if self.cfg.fail_after_tokens is not None and i >= self.cfg.fail_after_tokens:
                raise UpstreamError(
                    ErrorClass.SERVER_ERROR,
                    "simulated failure during the stream",
                    provider=self.name,
                    model=model,
                )
            delta = ChunkDelta(role="assistant" if i == 0 else None, content=_word(i))
            yield ChatChunk(model=model, choices=[ChunkChoice(delta=delta)])
        yield ChatChunk.text(model, None, "stop", Usage.of(_prompt_tokens(req), n))
