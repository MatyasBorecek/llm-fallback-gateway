"""Provider interface and the shared upstream error classification."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import httpx

from llm_gateway.schemas import ChatChunk, ChatRequest, ChatResponse


class ErrorClass(StrEnum):
    TIMEOUT = "timeout"
    CONNECT = "connect"
    RATE_LIMITED = "rate_limited"
    SERVER_ERROR = "server_error"
    AUTH = "auth"
    BAD_REQUEST = "bad_request"
    NOT_FOUND = "not_found"
    TOO_LARGE = "too_large"
    LOCAL_OVERLOAD = "local_overload"
    PROTOCOL = "protocol"


# Error classes after which the next target in the chain is tried. `not_found` and `too_large`
# are specific to one target (model missing, context window too small), `local_overload` is the
# gateway's own connection pool running dry; none of them says the target is unhealthy.
FALLBACK_CLASSES = frozenset(ErrorClass) - {ErrorClass.BAD_REQUEST}
# Error classes that count as a failure for the target's circuit breaker.
CIRCUIT_CLASSES = frozenset(
    {
        ErrorClass.TIMEOUT,
        ErrorClass.CONNECT,
        ErrorClass.SERVER_ERROR,
        ErrorClass.AUTH,
        ErrorClass.PROTOCOL,
    }
)


class UpstreamError(Exception):
    def __init__(
        self,
        error_class: ErrorClass,
        message: str,
        *,
        provider: str,
        model: str,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.status = status
        self.provider = provider
        self.model = model

    @property
    def message(self) -> str:
        return str(self)


@dataclass(frozen=True, slots=True)
class Timeouts:
    connect: float
    read: float

    def to_httpx(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect, read=self.read, write=self.read, pool=self.connect
        )


class Provider(Protocol):
    name: str
    type: str

    async def complete(self, req: ChatRequest, model: str, timeout: Timeouts) -> ChatResponse: ...

    def stream(
        self, req: ChatRequest, model: str, timeout: Timeouts
    ) -> AsyncIterator[ChatChunk]: ...

    async def list_models(self) -> list[str]: ...


def classify_status(status: int) -> ErrorClass:
    """Map an upstream HTTP status (>= 400) to an error class."""
    if status == 429:
        return ErrorClass.RATE_LIMITED
    if status in (401, 402, 403):
        return ErrorClass.AUTH
    if status == 408:
        return ErrorClass.TIMEOUT
    if status == 404:
        return ErrorClass.NOT_FOUND
    if status == 413:
        return ErrorClass.TOO_LARGE
    if status in (400, 422):
        return ErrorClass.BAD_REQUEST
    if status >= 500:
        return ErrorClass.SERVER_ERROR
    return ErrorClass.PROTOCOL


def classify_exception(exc: Exception) -> ErrorClass:
    """Map an httpx transport exception to an error class."""
    if isinstance(exc, httpx.PoolTimeout):
        return ErrorClass.LOCAL_OVERLOAD
    if isinstance(exc, httpx.TimeoutException):
        return ErrorClass.TIMEOUT
    if isinstance(exc, httpx.ConnectError):
        return ErrorClass.CONNECT
    return ErrorClass.PROTOCOL


def short_body(body: bytes | str, limit: int = 200) -> str:
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else body
    text = " ".join(text.split())
    return text[:limit]
