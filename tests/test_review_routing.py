"""Regression tests for routing, streaming fallback, circuit tickets and error classes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx
from prometheus_client import REGISTRY

from llm_gateway.circuit import CircuitBreaker, CircuitState
from llm_gateway.config import OpenAICompatProviderConfig
from llm_gateway.providers.base import ErrorClass, Timeouts, UpstreamError, classify_exception
from llm_gateway.providers.mock import MockProvider
from llm_gateway.providers.openai_compat import OpenAICompatProvider
from llm_gateway.schemas import ChatChunk, ChatRequest
from tests.conftest import (
    ClientFactory,
    auth,
    base_config,
    chat_body,
    chunk_payloads,
    mock,
    sse_events,
)

CHAT = "/v1/chat/completions"
OAI_URL = "https://up.test/v1/chat/completions"
ANT_URL = "https://ant.test/v1/messages"

UP = {"type": "openai_compat", "base_url": "https://up.test/v1", "models": ["u1"]}
ANT = {
    "type": "anthropic",
    "base_url": "https://ant.test",
    "api_key_env": "ANT_KEY",
    "models": ["c1"],
}
ANT_ENV = {"ANT_KEY": "k"}

ROLE_ONLY = 'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n\n'
IN_BAND_ERROR = 'data: {"error":{"message":"overloaded"}}\n\n'


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def counter(name: str, labels: dict[str, str]) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def upstream_count(provider: str, model: str, outcome: str) -> float:
    return counter(
        "gateway_upstream_requests_total",
        {"provider": provider, "model": model, "outcome": outcome},
    )


def chain(*targets: tuple[str, float], deadline_s: float = 5) -> dict[str, Any]:
    return {
        "deadline_s": deadline_s,
        "chain": [{"target": name, "timeout_s": timeout} for name, timeout in targets],
    }


def routing_config(**kw: Any) -> dict[str, Any]:
    """Test config whose profiles are `p` and friends plus the `fast` profile the tokens need."""
    profiles = {"fast": chain(("good/m1", 2))} | kw.pop("profiles")
    return base_config(profiles=profiles, **kw)


def req() -> ChatRequest:
    return ChatRequest.model_validate(
        {"model": "x", "messages": [{"role": "user", "content": "Hi"}]}
    )


def error_of(resp: Any) -> dict[str, Any]:
    body: dict[str, Any] = resp.json()["error"]
    return body


def content_of(text: str) -> str:
    return "".join(ch["choices"][0]["delta"].get("content") or "" for ch in chunk_payloads(text))


# -- R1: the stream is committed only by the first real content ---------------------------


@respx.mock
async def test_stream_in_band_error_after_role_chunk_falls_back(
    make_client: ClientFactory,
) -> None:
    respx.post(OAI_URL).respond(200, content=(ROLE_ONLY + IN_BAND_ERROR).encode())
    cfg = routing_config(
        providers={"up": UP},
        profiles={"p": chain(("up/u1", 2), ("good/m1", 2))},
    )
    before = upstream_count("up", "u1", "server_error")
    async with make_client(cfg) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
    assert r.status_code == 200
    assert r.headers["X-Gateway-Provider"] == "good"
    assert r.headers["X-Gateway-Attempts"] == "2"
    assert all(name != "error" for name, _ in sse_events(r.text))
    assert content_of(r.text) == "This is a simulated reply"
    assert upstream_count("up", "u1", "server_error") == before + 1
    assert upstream_count("up", "u1", "midstream_error") == 0


@respx.mock
async def test_stream_stall_after_role_chunk_falls_back(make_client: ClientFactory) -> None:
    async def stalled() -> AsyncIterator[bytes]:
        yield ROLE_ONLY.encode()
        await asyncio.sleep(10)
        yield b"data: [DONE]\n\n"

    respx.post(OAI_URL).mock(return_value=httpx.Response(200, content=stalled()))
    cfg = routing_config(
        providers={"up": UP},
        profiles={"p": chain(("up/u1", 0.3), ("good/m1", 2))},
    )
    before = upstream_count("up", "u1", "timeout")
    async with make_client(cfg) as c:
        r = await asyncio.wait_for(
            c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth()), 5
        )
    assert r.status_code == 200
    assert r.headers["X-Gateway-Provider"] == "good"
    assert r.headers["X-Gateway-Attempts"] == "2"
    assert all(name != "error" for name, _ in sse_events(r.text))
    assert content_of(r.text) == "This is a simulated reply"
    assert upstream_count("up", "u1", "timeout") == before + 1


@respx.mock
async def test_stream_ending_after_role_chunk_is_an_empty_stream(
    make_client: ClientFactory,
) -> None:
    respx.post(OAI_URL).respond(200, content=(ROLE_ONLY + "data: [DONE]\n\n").encode())
    cfg = routing_config(
        providers={"up": UP},
        profiles={"p": chain(("up/u1", 2), ("good/m1", 2))},
    )
    before = upstream_count("up", "u1", "protocol")
    async with make_client(cfg) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
    assert r.headers["X-Gateway-Provider"] == "good"
    assert r.headers["X-Gateway-Attempts"] == "2"
    assert upstream_count("up", "u1", "protocol") == before + 1


@respx.mock
async def test_stream_replays_leading_chunks_in_order(make_client: ClientFactory) -> None:
    body = (
        ROLE_ONLY
        + 'data: {"choices":[{"index":0,"delta":{"content":"Hel"}}]}\n\n'
        + 'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
        + 'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}\n\n'
        + "data: [DONE]\n\n"
    )
    respx.post(OAI_URL).respond(200, content=body.encode())
    cfg = routing_config(providers={"up": UP}, profiles={"p": chain(("up/u1", 2))})
    async with make_client(cfg) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
    assert r.headers["X-Gateway-Provider"] == "up"
    chunks = chunk_payloads(r.text)
    assert [ch["choices"][0]["delta"].get("content") for ch in chunks] == ["", "Hel", "lo", None]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert len({ch["id"] for ch in chunks}) == 1
    assert sse_events(r.text)[-1] == ("message", "[DONE]")


# -- R2: a budget cut short by the profile deadline is not the target's fault --------------


async def test_deadline_limited_timeout_does_not_trip_the_circuit(
    make_client: ClientFactory,
) -> None:
    cfg = routing_config(
        providers={"s1": mock(first_token_ms=3000), "s2": mock(first_token_ms=700)},
        profiles={
            "p": chain(("s1/m1", 0.6), ("s2/m1", 5), deadline_s=1.0),
            "only2": chain(("s2/m1", 5)),
        },
        circuit={"failure_threshold": 1, "open_seconds": 60},
    )
    async with make_client(cfg) as c:
        first = await c.post(CHAT, json=chat_body("profile:p"), headers=auth())
        assert first.status_code == 504
        err = error_of(first)
        assert err["type"] == "deadline_exceeded"
        assert [a["outcome"] for a in err["attempts"]] == ["timeout", "deadline"]
        second = await c.post(CHAT, json=chat_body("profile:only2"), headers=auth())
    assert second.status_code == 200
    assert second.headers["X-Gateway-Provider"] == "s2"


# -- R3: malformed upstream stream events end the stream cleanly ---------------------------


def _anthropic_stream(last: str) -> bytes:
    return (
        'event: message_start\ndata: {"type":"message_start","message":{"usage":'
        '{"input_tokens":3}}}\n\n'
        'event: content_block_delta\ndata: {"type":"content_block_delta","delta":'
        '{"type":"text_delta","text":"Hi"}}\n\n'
        f"event: message_delta\ndata: {last}\n\n"
        'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    ).encode()


@pytest.mark.parametrize(
    "last",
    [
        '{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":"x"}}',
        '{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":[]}',
        '{"type":"message_delta","delta":"x","usage":{"output_tokens":2}}',
    ],
)
@respx.mock
async def test_anthropic_malformed_stream_event_ends_with_error_event(
    make_client: ClientFactory, last: str
) -> None:
    respx.post(ANT_URL).respond(200, content=_anthropic_stream(last))
    cfg = routing_config(providers={"ant": ANT}, profiles={"p": chain(("ant/c1", 2))})
    before = upstream_count("ant", "c1", "midstream_error")
    async with make_client(cfg, env=ANT_ENV) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
    assert r.status_code == 200
    events = sse_events(r.text)
    name, data = events[-2]
    assert name == "error"
    err = json.loads(data)["error"]
    assert err["type"] == "midstream_error"
    assert "protocol" in err["message"]
    assert events[-1] == ("message", "[DONE]")
    assert upstream_count("ant", "c1", "midstream_error") == before + 1


async def test_unexpected_exception_midstream_is_reported_as_protocol_error(
    make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(
        self: MockProvider, req: ChatRequest, model: str, timeout: Timeouts
    ) -> AsyncIterator[ChatChunk]:
        yield ChatChunk.text(model, "Hi")
        raise RuntimeError("boom")

    monkeypatch.setattr(MockProvider, "stream", broken)
    cfg = routing_config(providers={"crash": mock()}, profiles={"p": chain(("crash/m1", 2))})
    before = upstream_count("crash", "m1", "midstream_error")
    async with make_client(cfg) as c:
        r = await c.post(CHAT, json=chat_body("profile:p", stream=True), headers=auth())
    events = sse_events(r.text)
    name, data = events[-2]
    assert name == "error"
    assert json.loads(data)["error"]["message"] == "crash/m1: protocol"
    assert events[-1] == ("message", "[DONE]")
    assert upstream_count("crash", "m1", "midstream_error") == before + 1


@respx.mock
async def test_openai_stream_chunk_with_unexpected_shape_is_protocol_error() -> None:
    respx.post(OAI_URL).respond(200, content=b'data: {"choices":{"a":1}}\n\ndata: [DONE]\n\n')
    async with httpx.AsyncClient() as client:
        cfg = OpenAICompatProviderConfig.model_validate(UP)
        provider = OpenAICompatProvider("up", cfg, client, None)
        with pytest.raises(UpstreamError) as exc:
            _ = [c async for c in provider.stream(req(), "u1", Timeouts(connect=1, read=2))]
    assert exc.value.error_class is ErrorClass.PROTOCOL


# -- R4: circuit breaker outcomes are tied to the admission that produced them -------------


def _half_open_with_probe() -> tuple[CircuitBreaker, FakeClock, Any, Any]:
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=1, open_seconds=10, clock=clock)
    early = b.allow_request()  # admitted while closed, still running
    assert early
    tripper = b.allow_request()
    assert tripper
    b.record_failure(tripper)
    assert b.state is CircuitState.OPEN
    clock.now += 10
    probe = b.allow_request()
    assert probe
    return b, clock, early, probe


def test_stale_release_does_not_admit_a_second_probe() -> None:
    b, _, early, _probe = _half_open_with_probe()
    b.release(early)
    assert not b.allow_request()
    assert b.state is CircuitState.HALF_OPEN


def test_stale_success_does_not_close_the_circuit() -> None:
    b, _, early, _probe = _half_open_with_probe()
    b.record_success(early)
    assert b.state is CircuitState.HALF_OPEN
    assert not b.allow_request()


def test_stale_failure_does_not_reopen_the_circuit() -> None:
    b, _, early, probe = _half_open_with_probe()
    b.record_failure(early)
    assert b.state is CircuitState.HALF_OPEN
    b.record_success(probe)
    assert b.state is CircuitState.CLOSED


def test_probe_ticket_still_controls_the_probe() -> None:
    b, _, _early, probe = _half_open_with_probe()
    b.release(probe)
    assert b.allow_request()
    b2, _, _, probe2 = _half_open_with_probe()
    b2.record_failure(probe2)
    assert b2.state is CircuitState.OPEN


# -- R5: 404 and 413 are target-specific, not a reason to abort the chain -------------------


@respx.mock
@pytest.mark.parametrize(("status", "outcome"), [(404, "not_found"), (413, "too_large")])
async def test_target_specific_status_falls_back_without_touching_the_circuit(
    make_client: ClientFactory, status: int, outcome: str
) -> None:
    respx.post(OAI_URL).respond(status, text="nope")
    cfg = routing_config(
        providers={"up": UP},
        profiles={"p": chain(("up/u1", 2), ("good/m1", 2))},
        circuit={"failure_threshold": 1, "open_seconds": 60},
    )
    async with make_client(cfg) as c:
        for _ in range(2):
            r = await c.post(CHAT, json=chat_body("profile:p"), headers=auth())
            assert r.status_code == 200
            assert r.headers["X-Gateway-Provider"] == "good"
            assert [a["outcome"] for a in r.json()["gateway"]["attempts"]] == [outcome, "ok"]


@respx.mock
@pytest.mark.parametrize("status", [400, 422])
async def test_bad_request_statuses_still_abort_the_chain(
    make_client: ClientFactory, status: int
) -> None:
    respx.post(OAI_URL).respond(status, text="nope")
    cfg = routing_config(providers={"up": UP}, profiles={"p": chain(("up/u1", 2), ("good/m1", 2))})
    async with make_client(cfg) as c:
        r = await c.post(CHAT, json=chat_body("profile:p"), headers=auth())
    assert r.status_code == 400
    assert error_of(r)["type"] == "upstream_bad_request"


# -- R6: pool saturation is the gateway's own problem ------------------------------------


def test_pool_timeout_is_local_overload() -> None:
    request = httpx.Request("POST", OAI_URL)
    assert classify_exception(httpx.PoolTimeout("pool", request=request)) is (
        ErrorClass.LOCAL_OVERLOAD
    )
    assert classify_exception(httpx.ReadTimeout("t", request=request)) is ErrorClass.TIMEOUT


@respx.mock
async def test_pool_timeout_falls_back_without_touching_the_circuit(
    make_client: ClientFactory,
) -> None:
    respx.post(OAI_URL).mock(side_effect=httpx.PoolTimeout("pool exhausted"))
    cfg = routing_config(
        providers={"up": UP},
        profiles={"p": chain(("up/u1", 2), ("good/m1", 2))},
        circuit={"failure_threshold": 1, "open_seconds": 60},
    )
    async with make_client(cfg) as c:
        for _ in range(2):
            r = await c.post(CHAT, json=chat_body("profile:p"), headers=auth())
            assert r.status_code == 200
            assert [a["outcome"] for a in r.json()["gateway"]["attempts"]] == [
                "local_overload",
                "ok",
            ]


# -- R10: fallback metric and 504 wording --------------------------------------------------


def fallbacks(profile: str, src: str, dst: str) -> float:
    return counter(
        "gateway_fallbacks_total",
        {"profile": profile, "from_provider": src, "to_provider": dst},
    )


async def test_fallback_is_counted_only_when_the_next_attempt_starts(
    make_client: ClientFactory,
) -> None:
    cfg = routing_config(
        providers={
            "fbbad": mock(error_rate=1.0, error_kind="server_error"),
            "fbbad2": mock(error_rate=1.0, error_kind="server_error"),
            "fbbad3": mock(error_rate=1.0, error_kind="server_error"),
            "fbgood": mock(),
        },
        profiles={
            "trip": chain(("fbbad2/m1", 2)),
            "skipped": chain(("fbbad/m1", 2), ("fbbad2/m1", 2)),
            "real": chain(("fbbad3/m1", 2), ("fbgood/m1", 2)),
        },
        circuit={"failure_threshold": 1, "open_seconds": 60},
    )
    async with make_client(cfg) as c:
        tripped = await c.post(CHAT, json=chat_body("profile:trip"), headers=auth())
        assert tripped.status_code == 502
        assert fallbacks("trip", "fbbad2", "none") == 0
        skipped = await c.post(CHAT, json=chat_body("profile:skipped"), headers=auth())
        assert skipped.status_code == 502
        assert [a["outcome"] for a in error_of(skipped)["attempts"]] == [
            "server_error",
            "circuit_open",
        ]
        real = await c.post(CHAT, json=chat_body("profile:real"), headers=auth())
        assert real.status_code == 200
    assert fallbacks("skipped", "fbbad", "fbbad2") == 0
    assert fallbacks("skipped", "fbbad", "none") == 0
    assert fallbacks("real", "fbbad3", "fbgood") == 1


async def test_504_message_tells_own_timeouts_from_the_deadline(
    make_client: ClientFactory,
) -> None:
    cfg = routing_config(
        providers={"slow": mock(first_token_ms=3000)},
        profiles={
            "own": chain(("slow/m1", 0.1), ("slow/m1", 0.1), deadline_s=5),
            "deadline": chain(("slow/m1", 5), deadline_s=0.2),
        },
    )
    async with make_client(cfg) as c:
        own = await c.post(CHAT, json=chat_body("profile:own"), headers=auth())
        late = await c.post(CHAT, json=chat_body("profile:deadline"), headers=auth())
    assert own.status_code == late.status_code == 504
    assert "deadline" not in error_of(own)["message"]
    assert "timed out" in error_of(own)["message"]
    assert error_of(late)["message"] == "no answer within the deadline of 0.2s"
    assert [a["outcome"] for a in error_of(late)["attempts"]] == ["deadline"]
    assert [a["outcome"] for a in error_of(own)["attempts"]] == ["timeout", "timeout"]
