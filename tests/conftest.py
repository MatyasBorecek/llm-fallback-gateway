"""Shared helpers: config builders, tokens and an in-process client with lifespan."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from llm_gateway.auth import hash_token
from llm_gateway.config import Settings, parse_config
from llm_gateway.main import create_app

ADMIN_TOKEN = "test-admin-token"
LIMITED_TOKEN = "test-limited-token"
TINY_TOKEN = "test-tiny-token"


def api_keys() -> str:
    return ";".join(
        [
            f"admin:{hash_token(ADMIN_TOKEN)}:default:*",
            f"limited:{hash_token(LIMITED_TOKEN)}:default:fast",
            f"tiny:{hash_token(TINY_TOKEN)}:tiny:*",
        ]
    )


def admin_keys() -> str:
    """Only the `*` token, for tests whose config replaces the default profiles."""
    return f"admin:{hash_token(ADMIN_TOKEN)}:default:*"


def mock(**kw: Any) -> dict[str, Any]:
    """A fast mock provider; keyword arguments override the defaults."""
    base: dict[str, Any] = {
        "type": "mock",
        "models": ["m1"],
        "first_token_ms": 0,
        "inter_token_ms": 0,
        "tokens": 5,
        "seed": 1,
    }
    return base | kw


def base_config(**overrides: Any) -> dict[str, Any]:
    """Test config; `providers` are merged into the defaults, other keys replace them."""
    cfg: dict[str, Any] = {
        "providers": {
            "good": mock(),
            "bad": mock(error_rate=1.0, error_kind="server_error"),
        },
        "profiles": {
            "fast": {"deadline_s": 5, "chain": [{"target": "good/m1", "timeout_s": 2}]},
            "fallback": {
                "deadline_s": 5,
                "chain": [
                    {"target": "bad/m1", "timeout_s": 2},
                    {"target": "good/m1", "timeout_s": 2},
                ],
            },
        },
        "rate_limits": {
            "default": {"requests_per_minute": 6000, "burst": 1000},
            "tiny": {"requests_per_minute": 1, "burst": 1},
        },
    }
    providers = overrides.pop("providers", {})
    cfg["providers"] = cfg["providers"] | providers
    cfg.update(overrides)
    return cfg


def auth(token: str = ADMIN_TOKEN) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def chat_body(model: str = "profile:fast", **kw: Any) -> dict[str, Any]:
    return {"model": model, "messages": [{"role": "user", "content": "Hello there"}]} | kw


def sse_events(text: str) -> list[tuple[str, str]]:
    """Split an SSE body into (event, data) pairs; comments are skipped."""
    out: list[tuple[str, str]] = []
    for block in text.split("\n\n"):
        event, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data.append(line[6:])
        if data:
            out.append((event, "\n".join(data)))
    return out


def chunk_payloads(text: str) -> list[dict[str, Any]]:
    return [json.loads(d) for e, d in sse_events(text) if e == "message" and d.strip() != "[DONE]"]


ClientFactory = Callable[..., Any]
AppFactory = Callable[..., Any]


@asynccontextmanager
async def _running_app(
    config: dict[str, Any] | None,
    env: dict[str, str] | None,
    keys: str | None,
    **settings: Any,
) -> AsyncIterator[FastAPI]:
    cfg_settings = Settings(
        api_keys=api_keys() if keys is None else keys, log_level="WARNING", **settings
    )
    app = create_app(cfg_settings, parse_config(config or base_config()), env=env or {})
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
def make_app() -> AppFactory:
    """Like `make_client`, but yields the app itself, for tests that drive raw ASGI."""

    @asynccontextmanager
    async def factory(
        config: dict[str, Any] | None = None,
        *,
        env: dict[str, str] | None = None,
        keys: str | None = None,
        **settings: Any,
    ) -> AsyncIterator[FastAPI]:
        async with _running_app(config, env, keys, **settings) as app:
            yield app

    return factory


@pytest.fixture
def make_client() -> ClientFactory:
    @asynccontextmanager
    async def factory(
        config: dict[str, Any] | None = None,
        *,
        env: dict[str, str] | None = None,
        keys: str | None = None,
        stream_ping_s: float = 15.0,
        stream_early_headers: bool = False,
        stream_max_s: float = 600.0,
    ) -> AsyncIterator[httpx.AsyncClient]:
        async with _running_app(
            config,
            env,
            keys,
            stream_ping_s=stream_ping_s,
            stream_early_headers=stream_early_headers,
            stream_max_s=stream_max_s,
        ) as app:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
                yield client

    return factory
