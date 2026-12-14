"""Unit tests: circuit breaker, rate limiter, error classes, config, auth, SSE helpers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from llm_gateway.auth import AuthConfigError, Authenticator, hash_token, parse_api_keys
from llm_gateway.circuit import Admission, CircuitBreaker, CircuitRegistry, CircuitState
from llm_gateway.config import (
    CircuitConfig,
    ConfigError,
    RateLimitConfig,
    load_config,
    parse_config,
    split_target,
)
from llm_gateway.middleware import pick_request_id
from llm_gateway.providers.base import (
    ErrorClass,
    Timeouts,
    classify_exception,
    classify_status,
    short_body,
)
from llm_gateway.ratelimit import TokenBucketLimiter, retry_after_header
from llm_gateway.sse import DONE, PING, format_data, format_event, parse_sse, with_heartbeat
from tests.conftest import base_config


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# -- circuit breaker ----------------------------------------------------------------------


def test_breaker_opens_after_threshold_and_probes() -> None:
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=3, open_seconds=10, clock=clock)
    for _ in range(2):
        ticket = b.allow_request()
        assert ticket is not None
        b.record_failure(ticket)
    assert b.state is CircuitState.CLOSED
    ticket = b.allow_request()
    assert ticket is not None
    b.record_failure(ticket)
    assert b.state is CircuitState.OPEN
    assert b.allow_request() is None

    clock.now += 10
    assert b.state is CircuitState.HALF_OPEN
    probe = b.allow_request()
    assert probe is not None and probe.probe
    assert b.allow_request() is None  # only one probe at a time
    b.record_success(probe)
    assert b.state is CircuitState.CLOSED
    assert b.allow_request() is not None


def test_breaker_failed_probe_reopens() -> None:
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=1, open_seconds=5, clock=clock)
    ticket = b.allow_request()
    assert ticket is not None
    b.record_failure(ticket)
    clock.now += 5
    probe = b.allow_request()
    assert probe is not None
    b.record_failure(probe)
    assert b.state is CircuitState.OPEN
    clock.now += 4.9
    assert b.allow_request() is None


def test_breaker_success_resets_count_and_release_frees_probe() -> None:
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=2, open_seconds=5, clock=clock)

    def admit() -> Admission:
        ticket = b.allow_request()
        assert ticket is not None
        return ticket

    b.record_failure(admit())
    b.record_success(admit())
    b.record_failure(admit())
    assert b.state is CircuitState.CLOSED
    b.record_failure(admit())
    clock.now += 5
    b.release(admit())  # a neutral outcome, e.g. 429
    assert b.allow_request() is not None


def test_circuit_registry_keys_by_target() -> None:
    reg = CircuitRegistry(CircuitConfig(failure_threshold=1, open_seconds=1))
    assert reg.get("a", "m") is reg.get("a", "m")
    assert reg.get("a", "m") is not reg.get("a", "n")
    breaker = reg.get("a", "m")
    ticket = breaker.allow_request()
    assert ticket is not None
    breaker.record_failure(ticket)
    assert reg.states()[("a", "m")] is CircuitState.OPEN


# -- rate limiter -------------------------------------------------------------------------


async def test_token_bucket_burst_and_refill() -> None:
    clock = FakeClock()
    limiter = TokenBucketLimiter(clock=clock)
    limit = RateLimitConfig(requests_per_minute=60, burst=2)
    assert await limiter.acquire("t", limit) is None
    assert await limiter.acquire("t", limit) is None
    wait = await limiter.acquire("t", limit)
    assert wait == pytest.approx(1.0)
    assert await limiter.acquire("other", limit) is None
    clock.now += 1.0
    assert await limiter.acquire("t", limit) is None


def test_retry_after_header_rounds_up() -> None:
    assert retry_after_header(0.2) == "1"
    assert retry_after_header(2.1) == "3"


# -- error classification ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (429, ErrorClass.RATE_LIMITED),
        (401, ErrorClass.AUTH),
        (402, ErrorClass.AUTH),
        (403, ErrorClass.AUTH),
        (408, ErrorClass.TIMEOUT),
        (400, ErrorClass.BAD_REQUEST),
        (404, ErrorClass.NOT_FOUND),
        (413, ErrorClass.TOO_LARGE),
        (422, ErrorClass.BAD_REQUEST),
        (500, ErrorClass.SERVER_ERROR),
        (529, ErrorClass.SERVER_ERROR),
        (409, ErrorClass.PROTOCOL),
    ],
)
def test_classify_status(status: int, expected: ErrorClass) -> None:
    assert classify_status(status) is expected


def test_classify_exception() -> None:
    req = httpx.Request("POST", "http://x")
    assert classify_exception(httpx.ReadTimeout("t", request=req)) is ErrorClass.TIMEOUT
    assert classify_exception(httpx.ConnectError("c", request=req)) is ErrorClass.CONNECT
    assert classify_exception(httpx.RemoteProtocolError("p", request=req)) is ErrorClass.PROTOCOL


def test_short_body_and_timeouts() -> None:
    assert short_body(b"a\n  b" + b"x" * 300, limit=5) == "a bxx"
    t = Timeouts(connect=1, read=3).to_httpx()
    assert t.connect == 1 and t.read == 3


# -- config ------------------------------------------------------------------------------


def test_parse_config_defaults() -> None:
    cfg = parse_config(base_config())
    assert cfg.circuit.failure_threshold == 5
    assert cfg.profiles["fallback"].chain[0].target == "bad/m1"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c["profiles"]["fast"]["chain"][0].update(target="nope/m1"), "unknown provider"),
        (lambda c: c["profiles"]["fast"]["chain"][0].update(target="good/zzz"), "not listed"),
        (lambda c: c["profiles"]["fast"]["chain"][0].update(target="good"), "provider>/<model"),
        (lambda c: c["providers"].update({"a:b": {"type": "mock"}}), "must not contain"),
        (lambda c: c.update(extra_key=1), "Extra inputs"),
        (lambda c: c["providers"].update(x={"type": "unknown"}), "invalid config"),
    ],
)
def test_parse_config_errors(mutate: object, match: str) -> None:
    cfg = base_config()
    mutate(cfg)  # type: ignore[operator]
    with pytest.raises(ConfigError, match=match):
        parse_config(cfg)


def test_parse_config_root_must_be_mapping() -> None:
    with pytest.raises(ConfigError, match="mapping"):
        parse_config([1, 2])


def test_load_config(tmp_path: Path) -> None:
    good = tmp_path / "g.yaml"
    good.write_text("providers:\n  m:\n    type: mock\n", encoding="utf-8")
    assert load_config(good).providers["m"].models == ["mock-1"]
    bad = tmp_path / "b.yaml"
    bad.write_text("providers: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(bad)
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")


def test_split_target_keeps_slashes_in_model() -> None:
    assert split_target("ollama/qwen2.5:0.5b") == ("ollama", "qwen2.5:0.5b")
    assert split_target("p/org/model") == ("p", "org/model")


def test_example_configs_are_valid() -> None:
    root = Path(__file__).resolve().parent.parent / "config"
    files = sorted(root.glob("*.yaml"))
    assert files, "example configs are missing"
    for f in files:
        load_config(f)


# -- auth --------------------------------------------------------------------------------


def test_parse_api_keys_and_lookup() -> None:
    raw = f" a:{hash_token('one')}:default:p1|p2 ; b:{hash_token('two').upper()}:default:* ;"
    entries = parse_api_keys(raw)
    assert [e.name for e in entries] == ["a", "b"]
    auth = Authenticator(entries)
    assert auth.configured
    a = auth.lookup("one")
    assert a is not None and a.allows_profile("p2") and not a.allows_profile("p3")
    assert not a.allows_direct
    b = auth.lookup("two")
    assert b is not None and b.allows_direct and b.allows_profile("anything")
    assert auth.lookup("three") is None
    assert not Authenticator([]).configured


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("a:b:c", "fields"),
        (f"a:{'0' * 64}:d:p;a:{'1' * 64}:d:p", "duplicated"),
        ("a:xyz:d:p", "64 hex"),
        (f"a:{'0' * 64}::p", "must not be empty"),
        (f"a:{'0' * 64}:d:|", "must not be empty"),
    ],
)
def test_parse_api_keys_errors(raw: str, match: str) -> None:
    with pytest.raises(AuthConfigError, match=match):
        parse_api_keys(raw)


def test_pick_request_id() -> None:
    assert pick_request_id("abc-123") == "abc-123"
    generated = pick_request_id("bad id with spaces")
    assert len(generated) == 32
    assert pick_request_id(None) != pick_request_id(None)


# -- SSE ---------------------------------------------------------------------------------


async def _lines(*items: str) -> AsyncIterator[str]:
    for item in items:
        yield item


async def test_parse_sse() -> None:
    events = [
        e
        async for e in parse_sse(
            _lines(": comment", "event: a", "data: 1", "data: 2", "", "data:x\r", "", "data: tail")
        )
    ]
    assert [(e.event, e.data) for e in events] == [
        ("a", "1\n2"),
        ("message", "x"),
        ("message", "tail"),
    ]


def test_format_helpers() -> None:
    assert format_data({"a": 1}) == 'data: {"a":1}\n\n'
    assert format_data("[DONE]") == DONE
    assert format_event("error", {"x": 1}) == 'event: error\ndata: {"x":1}\n\n'


async def test_heartbeat_emits_ping_while_waiting() -> None:
    async def slow() -> AsyncIterator[str]:
        yield "a"
        await asyncio.sleep(0.12)
        yield "b"

    out = [x async for x in with_heartbeat(slow(), interval_s=0.05)]
    assert out[0] == "a" and out[-1] == "b"
    assert PING in out


async def test_heartbeat_closes_source_on_early_exit() -> None:
    closed = asyncio.Event()

    async def endless() -> AsyncIterator[str]:
        try:
            while True:
                yield "x"
                await asyncio.sleep(0)
        finally:
            closed.set()

    gen = with_heartbeat(endless(), interval_s=1)
    assert await anext(gen) == "x"
    await gen.aclose()  # type: ignore[attr-defined]
    assert closed.is_set()
