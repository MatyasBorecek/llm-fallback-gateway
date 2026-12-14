"""Provider adapters against simulated upstreams (respx); no real provider is called."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from llm_gateway.config import (
    AnthropicProviderConfig,
    MockProviderConfig,
    OpenAICompatProviderConfig,
    parse_config,
)
from llm_gateway.providers.anthropic import AnthropicProvider, to_anthropic_messages
from llm_gateway.providers.base import ErrorClass, Timeouts, UpstreamError
from llm_gateway.providers.mock import MockProvider
from llm_gateway.providers.openai_compat import OpenAICompatProvider
from llm_gateway.providers.registry import ProviderRegistry
from llm_gateway.schemas import ChatChunk, ChatRequest

T = Timeouts(connect=1, read=2)
OAI_URL = "https://oai.test/v1/chat/completions"
ANT_URL = "https://ant.test/v1/messages"


def req(**kw: Any) -> ChatRequest:
    data: dict[str, Any] = {
        "model": "x",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ],
    }
    return ChatRequest.model_validate(data | kw)


def sse(*events: str) -> bytes:
    return "".join(events).encode()


async def collect(it: AsyncIterator[ChatChunk]) -> list[ChatChunk]:
    return [c async for c in it]


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as c:
        yield c


# -- mock --------------------------------------------------------------------------------


def _mock(**kw: Any) -> MockProvider:
    cfg = {"type": "mock", "first_token_ms": 0, "inter_token_ms": 0, "tokens": 4, "seed": 3}
    return MockProvider("mock", MockProviderConfig.model_validate(cfg | kw))


async def test_mock_complete_and_stream() -> None:
    p = _mock()
    assert await p.list_models() == ["mock-1"]
    resp = await p.complete(req(max_tokens=3), "mock-1", T)
    assert resp.content == "This is a"
    assert resp.usage.completion_tokens == 3
    chunks = await collect(p.stream(req(), "mock-1", T))
    assert chunks[0].choices[0].delta.role == "assistant"
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == "This is a simulated"
    assert chunks[-1].choices[0].finish_reason == "stop"
    assert chunks[-1].usage is not None and chunks[-1].usage.completion_tokens == 4


@pytest.mark.parametrize(
    ("kind", "status"),
    [("server_error", 500), ("rate_limited", 429), ("auth", 401), ("bad_request", 400)],
)
async def test_mock_simulated_errors(kind: str, status: int) -> None:
    p = _mock(error_rate=1.0, error_kind=kind)
    with pytest.raises(UpstreamError) as exc:
        await p.complete(req(), "mock-1", T)
    assert exc.value.error_class.value == kind
    assert exc.value.status == status


async def test_mock_unknown_model_and_timeouts() -> None:
    with pytest.raises(UpstreamError) as exc:
        await _mock().complete(req(), "other", T)
    assert exc.value.error_class is ErrorClass.BAD_REQUEST
    slow = _mock(first_token_ms=500)
    with pytest.raises(UpstreamError) as exc:
        await slow.complete(req(), "mock-1", Timeouts(connect=0.01, read=0.01))
    assert exc.value.error_class is ErrorClass.TIMEOUT
    timeout_kind = _mock(error_rate=1.0, error_kind="timeout")
    with pytest.raises(UpstreamError) as exc:
        await timeout_kind.complete(req(), "mock-1", Timeouts(connect=0.01, read=0.01))
    assert exc.value.error_class is ErrorClass.TIMEOUT


async def test_mock_fails_mid_stream() -> None:
    p = _mock(fail_after_tokens=2)
    got: list[ChatChunk] = []
    with pytest.raises(UpstreamError) as exc:
        async for c in p.stream(req(), "mock-1", T):
            got.append(c)
    assert len(got) == 2
    assert exc.value.error_class is ErrorClass.SERVER_ERROR


# -- registry ----------------------------------------------------------------------------


async def test_registry_disables_providers_without_keys(client: httpx.AsyncClient) -> None:
    cfg = parse_config(
        {
            "providers": {
                "m": {"type": "mock"},
                "keyed": {
                    "type": "openai_compat",
                    "base_url": "https://oai.test/v1",
                    "api_key_env": "OAI_KEY",
                    "models": ["a"],
                },
                "local": {"type": "openai_compat", "base_url": "http://local/v1", "models": ["b"]},
                "ant": {"type": "anthropic", "models": ["c"]},
            }
        }
    )
    reg = ProviderRegistry.from_config(cfg, client, env={})
    enabled = {e.name: e.enabled for e in reg.entries()}
    assert enabled == {"m": True, "keyed": False, "local": True, "ant": False}
    keyed = reg.get("keyed")
    assert keyed is not None and "OAI_KEY" in (keyed.disabled_reason or "")
    reg2 = ProviderRegistry.from_config(cfg, client, env={"OAI_KEY": "k", "ANTHROPIC_API_KEY": "k"})
    assert all(e.enabled for e in reg2.entries())
    assert reg2.any_enabled() and reg2.get("missing") is None


# -- openai_compat -----------------------------------------------------------------------


def _oai(client: httpx.AsyncClient, key: str | None = "sk-test") -> OpenAICompatProvider:
    cfg = OpenAICompatProviderConfig(
        type="openai_compat", base_url="https://oai.test/v1/", models=["m"]
    )
    return OpenAICompatProvider("oai", cfg, client, key)


@respx.mock
async def test_openai_complete_ok(client: httpx.AsyncClient) -> None:
    route = respx.post(OAI_URL).respond(
        200,
        json={
            "choices": [{"message": {"content": "Hello"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        },
    )
    resp = await _oai(client).complete(req(temperature=0.5, max_tokens=7), "m", T)
    assert resp.content == "Hello"
    assert resp.choices[0].finish_reason == "length"
    assert resp.usage.total_tokens == 4
    sent = route.calls.last.request
    assert sent.headers["Authorization"] == "Bearer sk-test"
    body = json.loads(sent.content)
    assert body == {
        "model": "m",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ],
        "stream": False,
        "temperature": 0.5,
        "max_tokens": 7,
    }


@respx.mock
async def test_openai_without_key_sends_no_auth_header(client: httpx.AsyncClient) -> None:
    route = respx.post(OAI_URL).respond(200, json={"choices": [{"message": {"content": "x"}}]})
    resp = await _oai(client, key=None).complete(req(), "m", T)
    assert resp.usage.total_tokens == 0
    assert "Authorization" not in route.calls.last.request.headers


@pytest.mark.parametrize(
    ("status", "cls"),
    [
        (429, ErrorClass.RATE_LIMITED),
        (500, ErrorClass.SERVER_ERROR),
        (503, ErrorClass.SERVER_ERROR),
        (401, ErrorClass.AUTH),
        (400, ErrorClass.BAD_REQUEST),
    ],
)
@respx.mock
async def test_openai_status_errors(
    client: httpx.AsyncClient, status: int, cls: ErrorClass
) -> None:
    respx.post(OAI_URL).respond(status, text="nope")
    with pytest.raises(UpstreamError) as exc:
        await _oai(client).complete(req(), "m", T)
    assert exc.value.error_class is cls
    assert exc.value.status == status
    with pytest.raises(UpstreamError) as exc:
        await collect(_oai(client).stream(req(), "m", T))
    assert exc.value.error_class is cls


@pytest.mark.parametrize(
    ("side_effect", "cls"),
    [
        (httpx.ReadTimeout("slow"), ErrorClass.TIMEOUT),
        (httpx.ConnectError("refused"), ErrorClass.CONNECT),
    ],
)
@respx.mock
async def test_openai_transport_errors(
    client: httpx.AsyncClient, side_effect: Exception, cls: ErrorClass
) -> None:
    respx.post(OAI_URL).mock(side_effect=side_effect)
    with pytest.raises(UpstreamError) as exc:
        await _oai(client).complete(req(), "m", T)
    assert exc.value.error_class is cls
    with pytest.raises(UpstreamError) as exc:
        await collect(_oai(client).stream(req(), "m", T))
    assert exc.value.error_class is cls


@pytest.mark.parametrize("payload", [{"choices": []}, {"choices": [{"message": {"content": 5}}]}])
@respx.mock
async def test_openai_unreadable_response(client: httpx.AsyncClient, payload: object) -> None:
    respx.post(OAI_URL).respond(200, json=payload)
    with pytest.raises(UpstreamError) as exc:
        await _oai(client).complete(req(), "m", T)
    assert exc.value.error_class is ErrorClass.PROTOCOL


@respx.mock
async def test_openai_stream_ok(client: httpx.AsyncClient) -> None:
    respx.post(OAI_URL).respond(
        200,
        content=sse(
            ": keep-alive\n\n",
            'data: {"choices":[{"delta":{"role":"assistant","content":"He"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"llo"},"finish_reason":"stop"}]}\n\n',
            'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}\n\n',
            "data: [DONE]\n\n",
        ),
        headers={"content-type": "text/event-stream"},
    )
    chunks = await collect(_oai(client).stream(req(), "m", T))
    assert chunks[0].choices[0].delta.role == "assistant"
    assert [c.choices[0].delta.content for c in chunks[:2]] == ["He", "llo"]
    assert chunks[1].choices[0].finish_reason == "stop"
    assert chunks[2].usage is not None and chunks[2].usage.total_tokens == 4


@pytest.mark.parametrize(
    "body",
    [
        'data: {"choices":[{"delta":{"content":"a"}}]}\n\n',  # no [DONE]
        "data: {broken\n\n",
        'data: {"choices":[{"delta":{"content":1}}]}\n\ndata: [DONE]\n\n',
    ],
)
@respx.mock
async def test_openai_stream_protocol_errors(client: httpx.AsyncClient, body: str) -> None:
    respx.post(OAI_URL).respond(200, content=body.encode())
    with pytest.raises(UpstreamError) as exc:
        await collect(_oai(client).stream(req(), "m", T))
    assert exc.value.error_class is ErrorClass.PROTOCOL


@respx.mock
async def test_openai_stream_error_event(client: httpx.AsyncClient) -> None:
    respx.post(OAI_URL).respond(200, content=b'data: {"error":{"message":"overloaded"}}\n\n')
    with pytest.raises(UpstreamError) as exc:
        await collect(_oai(client).stream(req(), "m", T))
    assert exc.value.error_class is ErrorClass.SERVER_ERROR


# -- anthropic ---------------------------------------------------------------------------


def _ant(client: httpx.AsyncClient) -> AnthropicProvider:
    cfg = AnthropicProviderConfig(
        type="anthropic", base_url="https://ant.test", models=["c"], default_max_tokens=99
    )
    return AnthropicProvider("ant", cfg, client, "ant-test-key")


def test_to_anthropic_messages_merges_roles() -> None:
    r = ChatRequest.model_validate(
        {
            "model": "x",
            "messages": [
                {"role": "system", "content": "S1"},
                {"role": "user", "content": "a"},
                {"role": "user", "content": "b"},
                {"role": "system", "content": "S2"},
                {"role": "assistant", "content": "c"},
            ],
        }
    )
    system, messages = to_anthropic_messages(r)
    assert system == "S1\n\nS2"
    assert messages == [
        {"role": "user", "content": "a\n\nb"},
        {"role": "assistant", "content": "c"},
    ]


@respx.mock
async def test_anthropic_complete_ok(client: httpx.AsyncClient) -> None:
    route = respx.post(ANT_URL).respond(
        200,
        json={
            "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}],
            "stop_reason": "max_tokens",
            "usage": {"input_tokens": 5, "output_tokens": 2},
        },
    )
    resp = await _ant(client).complete(req(temperature=1.7), "c", T)
    assert resp.content == "Hi there"
    assert resp.choices[0].finish_reason == "length"
    assert resp.usage.total_tokens == 7
    sent = route.calls.last.request
    assert sent.headers["x-api-key"] == "ant-test-key"
    assert sent.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(sent.content)
    assert body["system"] == "Be brief."
    assert body["max_tokens"] == 99
    assert body["temperature"] == 1.0
    assert body["messages"] == [{"role": "user", "content": "Hi"}]
    assert "stream" not in body


@pytest.mark.parametrize(
    ("status", "cls"),
    [
        (429, ErrorClass.RATE_LIMITED),
        (529, ErrorClass.SERVER_ERROR),
        (401, ErrorClass.AUTH),
        (400, ErrorClass.BAD_REQUEST),
    ],
)
@respx.mock
async def test_anthropic_status_errors(
    client: httpx.AsyncClient, status: int, cls: ErrorClass
) -> None:
    respx.post(ANT_URL).respond(status, json={"type": "error"})
    with pytest.raises(UpstreamError) as exc:
        await _ant(client).complete(req(), "c", T)
    assert exc.value.error_class is cls
    with pytest.raises(UpstreamError) as exc:
        await collect(_ant(client).stream(req(), "c", T))
    assert exc.value.error_class is cls


@respx.mock
async def test_anthropic_transport_and_protocol_errors(client: httpx.AsyncClient) -> None:
    respx.post(ANT_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(UpstreamError) as exc:
        await _ant(client).complete(req(), "c", T)
    assert exc.value.error_class is ErrorClass.TIMEOUT
    respx.post(ANT_URL).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(UpstreamError) as exc:
        await collect(_ant(client).stream(req(), "c", T))
    assert exc.value.error_class is ErrorClass.CONNECT
    respx.post(ANT_URL).mock(return_value=httpx.Response(200, json={"content": "oops"}))
    with pytest.raises(UpstreamError) as exc:
        await _ant(client).complete(req(), "c", T)
    assert exc.value.error_class is ErrorClass.PROTOCOL


_ANT_STREAM = (
    'event: message_start\ndata: {"type":"message_start",'
    '"message":{"usage":{"input_tokens":4}}}\n\n',
    'event: content_block_start\ndata: {"type":"content_block_start","index":0}\n\n',
    "event: ping\ndata: {}\n\n",
    'event: content_block_delta\ndata: {"type":"content_block_delta",'
    '"delta":{"type":"text_delta","text":"Hel"}}\n\n',
    'event: content_block_delta\ndata: {"type":"content_block_delta",'
    '"delta":{"type":"text_delta","text":"lo"}}\n\n',
    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
    '"usage":{"output_tokens":2}}\n\n',
)


@respx.mock
async def test_anthropic_stream_ok(client: httpx.AsyncClient) -> None:
    route = respx.post(ANT_URL).respond(
        200, content=sse(*_ANT_STREAM, 'event: message_stop\ndata: {"type":"message_stop"}\n\n')
    )
    chunks = await collect(_ant(client).stream(req(), "c", T))
    assert json.loads(route.calls.last.request.content)["stream"] is True
    assert [c.choices[0].delta.content for c in chunks] == ["Hel", "lo", None]
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[1].choices[0].delta.role is None
    last = chunks[-1]
    assert last.choices[0].finish_reason == "stop"
    assert last.usage is not None and (last.usage.prompt_tokens, last.usage.completion_tokens) == (
        4,
        2,
    )


@pytest.mark.parametrize(
    ("tail", "cls"),
    [
        ("", ErrorClass.PROTOCOL),  # no message_stop
        ("data: not-json\n\n", ErrorClass.PROTOCOL),
        ("data: [1]\n\n", ErrorClass.PROTOCOL),
        (
            'event: content_block_delta\ndata: {"delta":{"type":"text_delta","text":3}}\n\n',
            ErrorClass.PROTOCOL,
        ),
        (
            'event: error\ndata: {"type":"error","error":{"type":"overloaded_error"}}\n\n',
            ErrorClass.SERVER_ERROR,
        ),
        (
            'event: error\ndata: {"type":"error","error":{"type":"rate_limit_error"}}\n\n',
            ErrorClass.RATE_LIMITED,
        ),
    ],
)
@respx.mock
async def test_anthropic_stream_failures(
    client: httpx.AsyncClient, tail: str, cls: ErrorClass
) -> None:
    respx.post(ANT_URL).respond(200, content=sse(*_ANT_STREAM, tail))
    with pytest.raises(UpstreamError) as exc:
        await collect(_ant(client).stream(req(), "c", T))
    assert exc.value.error_class is cls
