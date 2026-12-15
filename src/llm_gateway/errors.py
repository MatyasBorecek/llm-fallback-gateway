"""Gateway errors and the single error response shape used by every endpoint."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from llm_gateway.schemas import Attempt, ErrorBody, ErrorDetail

log = logging.getLogger("llm_gateway")


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        type_: str,
        message: str,
        *,
        attempts: list[Attempt] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.type = type_
        self.message = message
        self.attempts = attempts or []
        self.headers = headers or {}


def request_id_of(request: Request) -> str | None:
    rid = getattr(request.state, "request_id", None)
    return rid if isinstance(rid, str) else None


def error_response(
    request: Request,
    status: int,
    type_: str,
    message: str,
    attempts: list[Attempt] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    rid = request_id_of(request)
    body = ErrorBody(
        error=ErrorDetail(type=type_, message=message, request_id=rid, attempts=attempts or [])
    )
    hdrs = dict(headers or {})
    if rid:
        hdrs["X-Request-ID"] = rid
    return JSONResponse(body.model_dump(), status_code=status, headers=hdrs)


def error_event_payload(exc: GatewayError, request_id: str | None) -> dict[str, Any]:
    """The JSON error body of `exc` plus its HTTP `status`, for an in-stream `event: error`."""
    detail = ErrorDetail(
        type=exc.type, message=exc.message, request_id=request_id, attempts=exc.attempts
    )
    return {"error": {**detail.model_dump(), "status": exc.status}}


_HTTP_TYPES = {404: "not_found", 405: "method_not_allowed"}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def _gateway(request: Request, exc: GatewayError) -> JSONResponse:
        return error_response(request, exc.status, exc.type, exc.message, exc.attempts, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        parts = []
        for err in exc.errors()[:5]:
            loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
            parts.append(f"{loc}: {err.get('msg', 'invalid')}" if loc else str(err.get("msg")))
        return error_response(request, 422, "validation_error", "; ".join(parts) or "invalid")

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code >= 500:
            type_ = "internal_error"
        else:
            type_ = _HTTP_TYPES.get(exc.status_code, "invalid_request")
        return error_response(
            request, exc.status_code, type_, str(exc.detail), headers=dict(exc.headers or {})
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", extra={"request_id": request_id_of(request)})
        return error_response(request, 500, "internal_error", "internal error")
