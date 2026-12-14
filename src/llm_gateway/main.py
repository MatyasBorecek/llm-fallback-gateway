"""Application factory. `llm_gateway.main:app` is the ASGI entry point."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from llm_gateway import __version__
from llm_gateway.api import chat, health, models
from llm_gateway.auth import Authenticator, parse_api_keys
from llm_gateway.circuit import CircuitRegistry
from llm_gateway.config import ConfigError, GatewayConfig, Settings, load_config
from llm_gateway.errors import install_error_handlers
from llm_gateway.logging_setup import configure_logging
from llm_gateway.metrics import HTTPMetricsMiddleware
from llm_gateway.middleware import RequestContextMiddleware
from llm_gateway.providers.registry import ProviderRegistry
from llm_gateway.ratelimit import TokenBucketLimiter
from llm_gateway.router import Router
from llm_gateway.state import Gateway

log = logging.getLogger("llm_gateway")

DESCRIPTION = """\
OpenAI-compatible chat completion endpoint in front of several LLM providers.

* `model: "profile:<name>"` runs the profile's chain of targets and falls back to the next
  target on timeouts, connection errors, HTTP 429/5xx, auth errors and broken responses.
* `model: "<provider>/<model>"` calls one target directly (token needs `*`).
* `stream: true` returns server-sent events; fallback only happens before the first chunk.
"""


def create_app(
    settings: Settings | None = None,
    config: GatewayConfig | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> FastAPI:
    """Build the app. Config, keys and the HTTP client are created on startup, not on import."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        s = settings or Settings()
        configure_logging(s.log_level)
        cfg = config or load_config(s.config)
        tokens = parse_api_keys(s.api_keys)
        for t in tokens:
            unknown = sorted(p for p in t.profiles if p != "*" and p not in cfg.profiles)
            if unknown:
                raise ConfigError(f"token {t.name!r}: unknown profile(s) {unknown}")
            if t.rate_limit not in cfg.rate_limits:
                raise ConfigError(f"token {t.name!r}: unknown rate limit {t.rate_limit!r}")
        if not tokens:
            log.warning("no_api_keys", extra={"hint": "set GATEWAY_API_KEYS; all calls get 401"})
        async with httpx.AsyncClient(
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
            follow_redirects=False,
        ) as client:
            registry = ProviderRegistry.from_config(cfg, client, env)
            circuits = CircuitRegistry(cfg.circuit)
            app.state.gateway = Gateway(
                settings=s,
                config=cfg,
                client=client,
                registry=registry,
                circuits=circuits,
                router=Router(cfg, registry, circuits),
                auth=Authenticator(tokens),
                limiter=TokenBucketLimiter(),
            )
            log.info(
                "started",
                extra={
                    "version": __version__,
                    "providers": [e.name for e in registry.entries() if e.enabled],
                    "profiles": list(cfg.profiles),
                    "tokens": len(tokens),
                },
            )
            try:
                yield
            finally:
                app.state.gateway = None

    app = FastAPI(
        title="LLM Fallback Gateway",
        version=__version__,
        description=DESCRIPTION,
        license_info={"name": "MIT", "identifier": "MIT"},
        lifespan=lifespan,
    )
    app.state.gateway = None
    install_error_handlers(app)
    app.include_router(chat.router)
    app.include_router(models.router)
    app.include_router(health.router)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(HTTPMetricsMiddleware)
    return app


app = create_app()
