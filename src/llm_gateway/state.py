"""Objects shared by all requests, created in the application lifespan."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from fastapi import Request

from llm_gateway.auth import Authenticator
from llm_gateway.circuit import CircuitRegistry
from llm_gateway.config import GatewayConfig, Settings
from llm_gateway.errors import GatewayError
from llm_gateway.providers.registry import ProviderRegistry
from llm_gateway.ratelimit import TokenBucketLimiter
from llm_gateway.router import Router


@dataclass(slots=True)
class Gateway:
    settings: Settings
    config: GatewayConfig
    client: httpx.AsyncClient
    registry: ProviderRegistry
    circuits: CircuitRegistry
    router: Router
    auth: Authenticator
    limiter: TokenBucketLimiter


def get_gateway(request: Request) -> Gateway:
    gw = getattr(request.app.state, "gateway", None)
    if not isinstance(gw, Gateway):
        raise GatewayError(503, "not_ready", "gateway is not initialised")
    return gw
