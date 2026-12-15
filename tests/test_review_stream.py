"""R9: early response headers with heartbeats during the fallback walk, and a stream time cap."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

import pytest
from fastapi import FastAPI
from prometheus_client import REGISTRY
from pydantic import ValidationError
from starlette.types import Message

from llm_gateway.config import Settings
from llm_gateway.router import Router
from tests.conftest import (
    ADMIN_TOKEN,
    AppFactory,
    ClientFactory,
    auth,
    base_config,
    chat_body,
    chunk_payloads,
    mock,
    sse_events,
)

CHAT = "/v1/chat/completions"
PING = ": ping\n\n"


def inflight() -> float:
    return REGISTRY.get_sample_value("gateway_inflight_requests") or 0.0


def upstream_count(provider: str, model: str, outcome: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "gateway_upstream_requests_total",
            {"provider": provider, "model": model, "outcome": outcome},
        )
        or 0.0
    )


def profile(*targets: tuple[str, float], deadline_s: float = 5) -> dict[str, Any]:
    return {
        "deadline_s": deadline_s,
        "chain": [{"target": name, "timeout_s": timeout} for name, timeout in targets],
    }


def stream_config(**kw: Any) -> dict[str, Any]:
    """Config with the `fast` profile the default tokens need, plus the given profiles."""
    profiles = {"fast": profile(("good/m1", 2))} | kw.pop("profiles")
    return base_config(profiles=profiles, **kw)


def error_event(text: str) -> dict[str, Any]:
    events = sse_events(text)
    assert [name for name, _ in events if name == "error"] == ["error"]
    assert events[-1] == ("message", "[DONE]")
    payload: dict[str, Any] = json.loads(next(d for n, d in events if n == "error"))["error"]
    return payload


@dataclass
class Captured:
    start: float = 0.0
    status: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    parts: list[tuple[float, str]] = field(default_factory=list)  # (seconds since start, text)

    @property
    def text(self) -> str:
        return "".join(t for _, t in self.parts)


async def drive(
    app: FastAPI,
    body: dict[str, Any],
    *,
    disconnect_after: float | None = None,
) -> Captured:
    """Call the ASGI app directly to see when headers and body parts arrive.

    httpx's ASGI transport only returns once the app is done, so it cannot show timing.
    `disconnect_after` sends `http.disconnect` that many seconds after the response started.
    """
    cap = Captured(start=time.perf_counter())
    payload = json.dumps(body).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": CHAT,
        "raw_path": CHAT.encode(),
        "query_string": b"",
        "headers": [
            (b"host", b"gw"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(payload)).encode()),
            (b"authorization", f"Bearer {ADMIN_TOKEN}".encode()),
        ],
        "client": ("127.0.0.1", 1),
        "server": ("gw", 80),
    }
    gone = asyncio.Event()
    sent_body = False

    async def receive() -> Message:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        now = time.perf_counter() - cap.start
        if message["type"] == "http.response.start":
            cap.status = message["status"]
            cap.headers = {k.decode().lower(): v.decode() for k, v in message["headers"]}
            if disconnect_after is not None:
                asyncio.get_running_loop().call_later(disconnect_after, gone.set)
        elif message["type"] == "http.response.body" and message.get("body"):
            cap.parts.append((now, message["body"].decode()))

    await app(scope, receive, send)
    return cap


async def settle_inflight(expected: float) -> None:
    """Wait for background cleanup, then check the gauge holds (no second decrement)."""
    for _ in range(100):
        if inflight() == expected:
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    assert inflight() == expected


# -- default mode: nothing changes ---------------------------------------------------------


async def test_default_mode_all_failing_stream_is_http_502(make_client: ClientFactory) -> None:
    cfg = stream_config(
        providers={"bad2": mock(error_rate=1.0)},
        profiles={"p": profile(("bad/m1", 2), ("bad2/m1", 2))},
    )
    before = inflight()
    async with make_client(cfg) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
    assert r.status_code == 502
    assert r.headers["content-type"].startswith("application/json")
    assert r.json()["error"]["type"] == "all_targets_failed"
    assert inflight() == before


# -- early headers -------------------------------------------------------------------------


async def test_early_headers_and_pings_arrive_while_the_chain_is_walked(
    make_app: AppFactory,
) -> None:
    slow = mock(error_rate=1.0, error_kind="timeout")
    cfg = stream_config(
        providers={"slow": slow},
        profiles={"p": profile(("slow/m1", 0.5), ("good/m1", 2))},
    )
    before = inflight()
    async with make_app(cfg, stream_early_headers=True, stream_ping_s=0.1) as app:
        cap = await drive(app, chat_body("profile:p", stream=True))
    assert cap.status == 200
    assert cap.headers["content-type"].startswith("text/event-stream")
    assert cap.headers["cache-control"] == "no-cache"
    assert cap.headers["x-accel-buffering"] == "no"
    assert "x-gateway-provider" not in cap.headers
    assert "x-gateway-attempts" not in cap.headers
    pings = [t for t, text in cap.parts if text == PING]
    first_data = next(t for t, text in cap.parts if text.startswith("data: "))
    assert len(pings) >= 2
    assert all(t < first_data for t in pings)
    assert chunk_payloads(cap.text)[0]["model"] == "good/m1"
    assert cap.text.endswith("data: [DONE]\n\n")
    assert inflight() == before


@pytest.mark.parametrize(
    ("providers", "targets", "status", "type_", "outcomes"),
    [
        (
            {"bad2": mock(error_rate=1.0)},
            [("bad/m1", 2), ("bad2/m1", 2)],
            502,
            "all_targets_failed",
            ["server_error", "server_error"],
        ),
        (
            {
                "off": {
                    "type": "openai_compat",
                    "base_url": "https://off.test/v1",
                    "api_key_env": "OFF_KEY",
                    "models": ["o1"],
                }
            },
            [("off/o1", 2)],
            503,
            "no_provider_available",
            ["disabled"],
        ),
        (
            {"strict": mock(error_rate=1.0, error_kind="bad_request")},
            [("bad/m1", 2), ("strict/m1", 2)],
            400,
            "upstream_bad_request",
            ["server_error", "bad_request"],
        ),
        (
            {"slow": mock(error_rate=1.0, error_kind="timeout")},
            [("slow/m1", 2)],
            504,
            "deadline_exceeded",
            ["deadline"],
        ),
    ],
    ids=["all_failed", "none_available", "bad_request", "deadline"],
)
async def test_early_headers_gateway_error_becomes_error_event(
    make_client: ClientFactory,
    providers: dict[str, Any],
    targets: list[tuple[str, float]],
    status: int,
    type_: str,
    outcomes: list[str],
) -> None:
    deadline = 0.2 if type_ == "deadline_exceeded" else 5
    cfg = stream_config(providers=providers, profiles={"p": profile(*targets, deadline_s=deadline)})
    before = inflight()
    async with make_client(cfg, stream_early_headers=True) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "x-gateway-provider" not in r.headers
    err = error_event(r.text)
    assert err["type"] == type_
    assert err["status"] == status
    assert err["message"]
    assert err["request_id"] == r.headers["x-request-id"]
    assert [a["outcome"] for a in err["attempts"]] == outcomes
    assert chunk_payloads(r.text) == []
    assert inflight() == before


async def test_early_headers_fallback_streams_from_second_target(
    make_client: ClientFactory,
) -> None:
    before = inflight()
    async with make_client(base_config(), stream_early_headers=True) as c:
        r = await c.post(CHAT, json=chat_body("profile:fallback", stream=True), headers=auth())
    assert r.status_code == 200
    assert "x-gateway-provider" not in r.headers
    chunks = chunk_payloads(r.text)
    assert {ch["model"] for ch in chunks} == {"good/m1"}
    assert len({ch["id"] for ch in chunks}) == 1
    assert "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunks) == (
        "This is a simulated reply"
    )
    assert all(name != "error" for name, _ in sse_events(r.text))
    assert r.text.endswith("data: [DONE]\n\n")
    assert inflight() == before


@pytest.mark.parametrize("early", [False, True])
async def test_route_errors_keep_their_http_status(make_client: ClientFactory, early: bool) -> None:
    async with make_client(base_config(), stream_early_headers=early) as c:
        unknown = await c.post(CHAT, json=chat_body("profile:nope", stream=True), headers=auth())
        anonymous = await c.post(CHAT, json=chat_body(stream=True))
        invalid = await c.post(CHAT, json={"model": "profile:fast", "stream": True}, headers=auth())
    assert (unknown.status_code, anonymous.status_code, invalid.status_code) == (404, 401, 422)


async def test_early_headers_disconnect_during_the_walk_releases_everything(
    make_app: AppFactory,
) -> None:
    cfg = stream_config(
        providers={"slow": mock(first_token_ms=3000)},
        profiles={"p": profile(("slow/m1", 5), deadline_s=10)},
    )
    cfg["circuit"] = {"failure_threshold": 1, "open_seconds": 0.05}
    before = inflight()
    async with make_app(cfg, stream_early_headers=True, stream_ping_s=0.05) as app:
        breaker = app.state.gateway.circuits.get("slow", "m1")
        breaker.record_failure(breaker.allow_request())
        await asyncio.sleep(0.06)  # half-open: the next request is the single probe
        t0 = time.perf_counter()
        cap = await drive(app, chat_body("profile:p", stream=True), disconnect_after=0.2)
        assert time.perf_counter() - t0 < 1.5
        assert cap.status == 200
        assert not any(text.startswith("data: ") for _, text in cap.parts)
        await settle_inflight(before)
        assert breaker.allow_request() is not None  # the probe ticket was released


# -- stream_max_s --------------------------------------------------------------------------


@pytest.mark.parametrize("early", [False, True], ids=["default", "early_headers"])
async def test_stream_max_duration_ends_the_stream_without_charging_the_circuit(
    make_client: ClientFactory, early: bool
) -> None:
    cfg = stream_config(
        providers={"drip": mock(tokens=100, inter_token_ms=100)},
        profiles={"p": profile(("drip/m1", 2))},
    )
    cfg["circuit"] = {"failure_threshold": 1, "open_seconds": 30}
    before_inflight = inflight()
    before_cap = upstream_count("drip", "m1", "stream_max_duration")
    before_mid = upstream_count("drip", "m1", "midstream_error")
    t0 = time.perf_counter()
    async with make_client(cfg, stream_early_headers=early, stream_max_s=0.3) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
        elapsed = time.perf_counter() - t0
        models = await c.get("/v1/models", headers=auth())
    assert r.status_code == 200
    assert elapsed < 1.5
    err = error_event(r.text)
    assert err["type"] == "stream_max_duration"
    assert err["request_id"] == r.headers["x-request-id"]
    assert "status" not in err
    content = chunk_payloads(r.text)
    assert 1 <= len(content) < 10  # some tokens went out, the stream was cut well before the end
    states = {s["target"]: s["circuit"] for s in models.json()["circuits"]}
    assert states["drip/m1"] == "closed"
    assert upstream_count("drip", "m1", "stream_max_duration") == before_cap + 1
    assert upstream_count("drip", "m1", "midstream_error") == before_mid
    await settle_inflight(before_inflight)


async def test_stream_max_duration_also_covers_the_wait_for_the_first_chunk(
    make_client: ClientFactory,
) -> None:
    cfg = stream_config(
        providers={"slow": mock(first_token_ms=2000)},
        profiles={"p": profile(("slow/m1", 5), deadline_s=10)},
    )
    before = inflight()
    t0 = time.perf_counter()
    async with make_client(cfg, stream_early_headers=True, stream_max_s=0.3) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
        models = await c.get("/v1/models", headers=auth())
    assert time.perf_counter() - t0 < 1.5
    assert r.status_code == 200
    assert error_event(r.text)["type"] == "stream_max_duration"
    assert chunk_payloads(r.text) == []
    assert {s["target"]: s["circuit"] for s in models.json()["circuits"]}["slow/m1"] == "closed"
    await settle_inflight(before)


# -- disconnects and unexpected errors on the other paths ----------------------------------


@pytest.mark.parametrize("early", [False, True], ids=["default", "early_headers"])
async def test_disconnect_mid_stream_releases_the_slot_and_spares_the_circuit(
    make_app: AppFactory, early: bool
) -> None:
    cfg = stream_config(
        providers={"drip": mock(tokens=100, inter_token_ms=50)},
        profiles={"p": profile(("drip/m1", 2))},
    )
    cfg["circuit"] = {"failure_threshold": 1, "open_seconds": 30}
    before = inflight()
    async with make_app(cfg, stream_early_headers=early) as app:
        t0 = time.perf_counter()
        cap = await drive(app, chat_body("profile:p", stream=True), disconnect_after=0.2)
        assert time.perf_counter() - t0 < 1.5
        assert cap.status == 200
        assert chunk_payloads(cap.text)
        assert "data: [DONE]" not in cap.text
        await settle_inflight(before)
        assert app.state.gateway.circuits.get("drip", "m1").allow_request() is not None


async def test_early_headers_unexpected_open_error_ends_with_an_error_event(
    make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(Router, "open_stream", broken)
    before = inflight()
    async with make_client(base_config(), stream_early_headers=True) as c:
        r = await c.post(CHAT, json=chat_body("profile:fast", stream=True), headers=auth())
    assert r.status_code == 200
    err = error_event(r.text)
    assert (err["type"], err["status"], err["message"]) == ("internal_error", 500, "internal error")
    assert inflight() == before


def test_stream_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (Settings().stream_early_headers, Settings().stream_max_s) == (False, 600.0)
    monkeypatch.setenv("GATEWAY_STREAM_EARLY_HEADERS", "true")
    monkeypatch.setenv("GATEWAY_STREAM_MAX_S", "90")
    s = Settings()
    assert (s.stream_early_headers, s.stream_max_s) == (True, 90.0)
    monkeypatch.setenv("GATEWAY_STREAM_MAX_S", "0")
    with pytest.raises(ValidationError):
        Settings()
