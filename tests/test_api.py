"""HTTP API tests through the ASGI app with the mock provider; no network access."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from llm_gateway.config import ConfigError
from llm_gateway.main import create_app
from tests.conftest import (
    LIMITED_TOKEN,
    TINY_TOKEN,
    ClientFactory,
    admin_keys,
    auth,
    base_config,
    chat_body,
    chunk_payloads,
    mock,
    sse_events,
)

CHAT = "/v1/chat/completions"


def error_of(resp: Any) -> dict[str, Any]:
    body: dict[str, Any] = resp.json()["error"]
    return body


# -- auth and rate limit -----------------------------------------------------------------


async def test_missing_and_invalid_token(make_client: ClientFactory) -> None:
    async with make_client() as c:
        for headers in ({}, auth("wrong"), {"Authorization": "Basic abc"}):
            r = await c.post(CHAT, json=chat_body(), headers=headers)
            assert r.status_code == 401
            assert r.headers["WWW-Authenticate"] == "Bearer"
            assert error_of(r)["type"] == "unauthorized"


async def test_token_permissions(make_client: ClientFactory) -> None:
    async with make_client() as c:
        ok = await c.post(CHAT, json=chat_body("profile:fast"), headers=auth(LIMITED_TOKEN))
        assert ok.status_code == 200
        for model in ("profile:fallback", "good/m1"):
            r = await c.post(CHAT, json=chat_body(model), headers=auth(LIMITED_TOKEN))
            assert r.status_code == 403, model
            assert error_of(r)["type"] == "forbidden"


@pytest.mark.parametrize("model", ["profile:nope", "nope/m1", "good/zzz", "no-slash"])
async def test_unknown_model(make_client: ClientFactory, model: str) -> None:
    async with make_client() as c:
        r = await c.post(CHAT, json=chat_body(model), headers=auth())
        assert r.status_code == 404
        assert error_of(r)["type"] == "unknown_model"


async def test_rate_limit(make_client: ClientFactory) -> None:
    async with make_client() as c:
        first = await c.post(CHAT, json=chat_body(), headers=auth(TINY_TOKEN))
        assert first.status_code == 200
        second = await c.post(CHAT, json=chat_body(), headers=auth(TINY_TOKEN))
        assert second.status_code == 429
        assert int(second.headers["Retry-After"]) >= 1
        assert error_of(second)["type"] == "rate_limited"


async def test_unknown_rate_limit_fails_startup() -> None:
    from llm_gateway.auth import hash_token
    from llm_gateway.config import Settings, parse_config

    settings = Settings(api_keys=f"x:{hash_token('t')}:missing:*", log_level="WARNING")
    app = create_app(settings, parse_config(base_config()), env={})
    with pytest.raises(ConfigError, match="unknown rate limit"):
        async with app.router.lifespan_context(app):
            pass


# -- chat completions --------------------------------------------------------------------


async def test_completion_ok(make_client: ClientFactory) -> None:
    async with make_client() as c:
        r = await c.post(CHAT, json=chat_body(max_tokens=3), headers=auth())
    assert r.status_code == 200
    assert r.headers["X-Gateway-Provider"] == "good"
    assert r.headers["X-Gateway-Model"] == "m1"
    assert r.headers["X-Gateway-Attempts"] == "1"
    assert len(r.headers["X-Request-ID"]) == 32
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "good/m1"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "This is a"}
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    assert body["gateway"]["profile"] == "fast"
    assert body["gateway"]["attempts"][0]["outcome"] == "ok"


async def test_direct_target(make_client: ClientFactory) -> None:
    async with make_client() as c:
        r = await c.post(CHAT, json=chat_body("good/m1"), headers=auth())
    assert r.status_code == 200
    assert r.json()["gateway"]["profile"] is None


async def test_request_id_is_echoed_or_replaced(make_client: ClientFactory) -> None:
    async with make_client() as c:
        r = await c.post(CHAT, json=chat_body(), headers=auth() | {"X-Request-ID": "abc-1.2_3"})
        assert r.headers["X-Request-ID"] == "abc-1.2_3"
        r = await c.post(CHAT, json=chat_body(), headers=auth() | {"X-Request-ID": "bad id!"})
        assert r.headers["X-Request-ID"] != "bad id!"
        e = await c.post(CHAT, json=chat_body("profile:nope"), headers=auth())
        assert error_of(e)["request_id"] == e.headers["X-Request-ID"]


async def test_fallback_to_second_target(make_client: ClientFactory) -> None:
    async with make_client() as c:
        r = await c.post(CHAT, json=chat_body("profile:fallback"), headers=auth())
    assert r.status_code == 200
    assert r.headers["X-Gateway-Provider"] == "good"
    assert r.headers["X-Gateway-Attempts"] == "2"
    outcomes = [a["outcome"] for a in r.json()["gateway"]["attempts"]]
    assert outcomes == ["server_error", "ok"]


async def test_all_targets_failed(make_client: ClientFactory) -> None:
    cfg = base_config(
        profiles={"p": {"chain": [{"target": "bad/m1", "timeout_s": 1}]}},
    )
    async with make_client(cfg, keys=admin_keys()) as c:
        r = await c.post(CHAT, json=chat_body("profile:p"), headers=auth())
    assert r.status_code == 502
    err = error_of(r)
    assert err["type"] == "all_targets_failed"
    assert [a["outcome"] for a in err["attempts"]] == ["server_error"]


async def test_disabled_provider_gives_503(make_client: ClientFactory) -> None:
    cfg = base_config(
        providers={
            "good": mock(),
            "remote": {
                "type": "openai_compat",
                "base_url": "https://example.invalid/v1",
                "api_key_env": "REMOTE_KEY",
                "models": ["r1"],
            },
        },
        profiles={"p": {"chain": [{"target": "remote/r1", "timeout_s": 1}]}},
    )
    async with make_client(cfg, keys=admin_keys()) as c:
        r = await c.post(CHAT, json=chat_body("profile:p"), headers=auth())
        assert r.status_code == 503
        assert error_of(r)["type"] == "no_provider_available"
        assert error_of(r)["attempts"] == [
            {"target": "remote/r1", "outcome": "disabled", "ms": None}
        ]
        models = (await c.get("/v1/models", headers=auth())).json()
        remote = next(p for p in models["providers"] if p["name"] == "remote")
        assert remote["enabled"] is False


async def test_deadline_exceeded(make_client: ClientFactory) -> None:
    cfg = base_config(
        providers={"slow": mock(first_token_ms=2000)},
        profiles={"p": {"deadline_s": 0.2, "chain": [{"target": "slow/m1", "timeout_s": 5}]}},
    )
    async with make_client(cfg, keys=admin_keys()) as c:
        r = await c.post(CHAT, json=chat_body("profile:p"), headers=auth())
    assert r.status_code == 504
    assert error_of(r)["type"] == "deadline_exceeded"


async def test_upstream_bad_request_is_not_retried(make_client: ClientFactory) -> None:
    cfg = base_config(
        providers={"picky": mock(error_rate=1.0, error_kind="bad_request"), "good": mock()},
        profiles={
            "p": {
                "chain": [
                    {"target": "picky/m1", "timeout_s": 1},
                    {"target": "good/m1", "timeout_s": 1},
                ]
            }
        },
    )
    async with make_client(cfg, keys=admin_keys()) as c:
        r = await c.post(CHAT, json=chat_body("profile:p"), headers=auth())
    assert r.status_code == 400
    err = error_of(r)
    assert err["type"] == "upstream_bad_request"
    assert len(err["attempts"]) == 1


async def test_circuit_opens_and_is_skipped(make_client: ClientFactory) -> None:
    cfg = base_config(circuit={"failure_threshold": 1, "open_seconds": 60})
    async with make_client(cfg) as c:
        first = await c.post(CHAT, json=chat_body("profile:fallback"), headers=auth())
        assert [a["outcome"] for a in first.json()["gateway"]["attempts"]] == [
            "server_error",
            "ok",
        ]
        second = await c.post(CHAT, json=chat_body("profile:fallback"), headers=auth())
        assert second.status_code == 200
        assert [a["outcome"] for a in second.json()["gateway"]["attempts"]] == [
            "circuit_open",
            "ok",
        ]
        assert second.headers["X-Gateway-Attempts"] == "1"
        models = (await c.get("/v1/models", headers=auth())).json()
        assert {"target": "bad/m1", "circuit": "open"} in models["circuits"]


# -- streaming ---------------------------------------------------------------------------


async def test_stream_ok(make_client: ClientFactory) -> None:
    async with make_client() as c:
        r = await c.post(CHAT, json=chat_body(stream=True), headers=auth())
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["Cache-Control"] == "no-cache"
    assert r.headers["X-Gateway-Provider"] == "good"
    events = sse_events(r.text)
    assert events[-1] == ("message", "[DONE]")
    chunks = chunk_payloads(r.text)
    assert all(ch["model"] == "good/m1" for ch in chunks)
    assert all(ch["object"] == "chat.completion.chunk" for ch in chunks)
    assert len({ch["id"] for ch in chunks}) == 1
    assert len({ch["created"] for ch in chunks}) == 1
    text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
    assert text == "This is a simulated reply"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["completion_tokens"] == 5


async def test_stream_falls_back_before_first_chunk(make_client: ClientFactory) -> None:
    async with make_client() as c:
        r = await c.post(CHAT, json=chat_body("profile:fallback", stream=True), headers=auth())
    assert r.status_code == 200
    assert r.headers["X-Gateway-Provider"] == "good"
    assert r.headers["X-Gateway-Attempts"] == "2"
    assert sse_events(r.text)[-1] == ("message", "[DONE]")


async def test_stream_error_before_first_chunk_is_json(make_client: ClientFactory) -> None:
    cfg = base_config(profiles={"p": {"chain": [{"target": "bad/m1", "timeout_s": 1}]}})
    async with make_client(cfg, keys=admin_keys()) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
    assert r.status_code == 502
    assert error_of(r)["type"] == "all_targets_failed"


async def test_stream_midstream_error(make_client: ClientFactory) -> None:
    cfg = base_config(providers={"good": mock(fail_after_tokens=2)})
    async with make_client(cfg) as c:
        r = await c.post(CHAT, json=chat_body(stream=True), headers=auth())
    assert r.status_code == 200
    events = sse_events(r.text)
    assert len(chunk_payloads(r.text)) == 2
    name, data = events[-2]
    assert name == "error"
    err = json.loads(data)["error"]
    assert err["type"] == "midstream_error"
    assert err["message"] == "good/m1: server_error"
    assert err["request_id"] == r.headers["X-Request-ID"]
    assert events[-1] == ("message", "[DONE]")


async def test_stream_heartbeat(make_client: ClientFactory) -> None:
    cfg = base_config(providers={"good": mock(inter_token_ms=60, tokens=3)})
    async with make_client(cfg, stream_ping_s=0.02) as c:
        r = await c.post(CHAT, json=chat_body(stream=True), headers=auth())
    assert ": ping" in r.text
    assert sse_events(r.text)[-1] == ("message", "[DONE]")


# -- request validation and plain HTTP errors -------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {"model": "profile:fast"},
        {"model": "profile:fast", "messages": []},
        {"model": "profile:fast", "messages": [{"role": "robot", "content": "x"}]},
        chat_body(temperature=3),
        chat_body(max_tokens=0),
    ],
)
async def test_validation_errors(make_client: ClientFactory, body: dict[str, Any]) -> None:
    async with make_client() as c:
        r = await c.post(CHAT, json=body, headers=auth())
    assert r.status_code == 422
    assert error_of(r)["type"] == "validation_error"


async def test_body_too_large(make_client: ClientFactory) -> None:
    big = chat_body(messages=[{"role": "user", "content": "x" * 300_000}])
    async with make_client() as c:
        r = await c.post(CHAT, json=big, headers=auth())
        assert r.status_code == 413
        assert error_of(r)["type"] == "invalid_request"

        async def chunks() -> Any:
            yield b'{"model":"profile:fast","messages":[{"role":"user","content":"'
            for _ in range(300):
                yield b"x" * 1024
            yield b'"}]}'

        r = await c.post(
            CHAT, content=chunks(), headers=auth() | {"content-type": "application/json"}
        )
        assert r.status_code == 413


async def test_not_found_and_method_not_allowed(make_client: ClientFactory) -> None:
    async with make_client() as c:
        r = await c.get("/nope")
        assert r.status_code == 404
        assert error_of(r)["type"] == "not_found"
        r = await c.get(CHAT, headers=auth())
        assert r.status_code == 405
        assert error_of(r)["type"] == "method_not_allowed"


# -- models, health, metrics ------------------------------------------------------------


async def test_models_listing_depends_on_token(make_client: ClientFactory) -> None:
    async with make_client() as c:
        admin = (await c.get("/v1/models", headers=auth())).json()
        limited = (await c.get("/v1/models", headers=auth(LIMITED_TOKEN))).json()
        anon = await c.get("/v1/models")
    assert anon.status_code == 401
    assert [m["id"] for m in admin["data"]] == [
        "profile:fast",
        "profile:fallback",
        "good/m1",
        "bad/m1",
    ]
    assert [m["id"] for m in limited["data"]] == ["profile:fast"]
    assert [p["name"] for p in limited["profiles"]] == ["fast"]
    assert admin["profiles"][1]["chain"] == ["bad/m1", "good/m1"]


async def test_health_ready_metrics(make_client: ClientFactory) -> None:
    async with make_client() as c:
        assert (await c.get("/healthz")).json() == {"status": "ok"}
        ready = await c.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["providers"] == ["good", "bad"]
        await c.post(CHAT, json=chat_body("profile:fallback"), headers=auth())
        text = (await c.get("/metrics")).text
    assert "gateway_requests_total" in text or "gateway_http_requests_total" in text
    assert "gateway_fallbacks_total" in text
    assert "gateway_circuit_state" in text


async def test_not_ready_without_enabled_provider(make_client: ClientFactory) -> None:
    cfg = {
        "providers": {"remote": {"type": "anthropic", "models": ["c"], "api_key_env": "NO_KEY"}},
        "profiles": {"p": {"chain": [{"target": "remote/c", "timeout_s": 1}]}},
        "rate_limits": base_config()["rate_limits"],
    }
    async with make_client(cfg, keys=admin_keys()) as c:
        r = await c.get("/readyz")
    assert r.status_code == 503
    assert r.json() == {"status": "not_ready"}


# -- OpenAPI snapshot --------------------------------------------------------------------

SNAPSHOT = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"


async def test_openapi_snapshot(make_client: ClientFactory) -> None:
    async with make_client() as c:
        spec = (await c.get("/openapi.json")).json()
    rendered = json.dumps(spec, indent=2, sort_keys=True) + "\n"
    if os.environ.get("UPDATE_OPENAPI_SNAPSHOT") == "1":
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(rendered, encoding="utf-8")
    assert SNAPSHOT.exists(), "run with UPDATE_OPENAPI_SNAPSHOT=1 to create docs/openapi.json"
    assert SNAPSHOT.read_text(encoding="utf-8") == rendered, (
        "OpenAPI changed; run with UPDATE_OPENAPI_SNAPSHOT=1 and commit docs/openapi.json"
    )
    assert spec["info"]["license"]["name"] == "MIT"
    assert "/v1/chat/completions" in spec["paths"]
