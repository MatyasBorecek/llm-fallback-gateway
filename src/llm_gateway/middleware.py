"""ASGI middleware: request ID and request body size limit."""

from __future__ import annotations

import re
import uuid

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llm_gateway.schemas import MAX_BODY_BYTES

_SANE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def pick_request_id(incoming: str | None) -> str:
    if incoming and _SANE_ID.match(incoming):
        return incoming
    return uuid.uuid4().hex


class RequestContextMiddleware:
    """Sets `request.state.request_id`, echoes it as `X-Request-ID` and limits the body size.

    Too large bodies raise HTTPException(413) while the endpoint reads the body, so the error
    goes through the normal exception handlers and keeps the common error shape.
    """

    def __init__(self, app: ASGIApp, max_body: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        raw_id = headers.get(b"x-request-id")
        rid = pick_request_id(raw_id.decode("latin-1") if raw_id else None)
        scope.setdefault("state", {})["request_id"] = rid

        declared: int | None = None
        raw_len = headers.get(b"content-length")
        if raw_len is not None:
            try:
                declared = int(raw_len)
            except ValueError:
                declared = None
        received = 0
        limit = self.max_body

        async def limited_receive() -> Message:
            nonlocal received
            if declared is not None and declared > limit:
                raise HTTPException(413, f"request body larger than {limit} bytes")
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(413, f"request body larger than {limit} bytes")
            return message

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                hdrs = [
                    (k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"
                ]
                hdrs.append((b"x-request-id", rid.encode("latin-1")))
                message = {**message, "headers": hdrs}
            await send(message)

        await self.app(scope, limited_receive, send_with_id)
