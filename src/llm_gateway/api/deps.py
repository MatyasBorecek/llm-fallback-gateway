"""Request dependencies: bearer token authentication and rate limiting."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from llm_gateway import metrics
from llm_gateway.auth import TokenEntry
from llm_gateway.errors import GatewayError
from llm_gateway.ratelimit import retry_after_header
from llm_gateway.state import Gateway, get_gateway

bearer_scheme = HTTPBearer(auto_error=False, description="Gateway API token.")

_CHALLENGE = {"WWW-Authenticate": "Bearer"}


async def require_token(
    request: Request,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    gw: Annotated[Gateway, Depends(get_gateway)],
) -> TokenEntry:
    if creds is None or not creds.credentials:
        raise GatewayError(401, "unauthorized", "missing bearer token", headers=_CHALLENGE)
    entry = gw.auth.lookup(creds.credentials)
    if entry is None:
        raise GatewayError(401, "unauthorized", "invalid token", headers=_CHALLENGE)
    request.state.token_name = entry.name
    limit = gw.config.rate_limits[entry.rate_limit]
    wait = await gw.limiter.acquire(entry.name, limit)
    if wait is not None:
        metrics.RATE_LIMITED.labels(entry.name).inc()
        raise GatewayError(
            429,
            "rate_limited",
            "rate limit exceeded",
            headers={"Retry-After": retry_after_header(wait)},
        )
    return entry


TokenDep = Annotated[TokenEntry, Depends(require_token)]
GatewayDep = Annotated[Gateway, Depends(get_gateway)]
