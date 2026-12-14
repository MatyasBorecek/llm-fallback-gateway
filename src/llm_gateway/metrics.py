"""Prometheus metrics and a small ASGI middleware for HTTP request metrics."""

from __future__ import annotations

import time

from prometheus_client import Counter, Gauge, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
_OVERHEAD_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25)

HTTP_REQUESTS = Counter(
    "gateway_http_requests_total", "HTTP requests handled by the gateway.", ["route", "status"]
)
HTTP_DURATION = Histogram(
    "gateway_http_request_duration_seconds",
    "Time from request start to the last response byte.",
    ["route", "stream"],
    buckets=_LATENCY_BUCKETS,
)
STREAM_TTFB = Histogram(
    "gateway_stream_ttfb_seconds",
    "Streaming: time from request start to the first content chunk sent to the client.",
    ["profile"],
    buckets=_LATENCY_BUCKETS,
)
OVERHEAD = Histogram(
    "gateway_overhead_seconds",
    "Time spent in the gateway itself (request time minus time waiting for upstreams).",
    ["stream"],
    buckets=_OVERHEAD_BUCKETS,
)
UPSTREAM_REQUESTS = Counter(
    "gateway_upstream_requests_total",
    "Attempts against upstream targets by outcome.",
    ["provider", "model", "outcome"],
)
UPSTREAM_DURATION = Histogram(
    "gateway_upstream_duration_seconds",
    "Duration of upstream attempts (non-streaming: whole call; streaming: until first chunk).",
    ["provider"],
    buckets=_LATENCY_BUCKETS,
)
FALLBACKS = Counter(
    "gateway_fallbacks_total",
    "Moves from one target of a chain to the next one.",
    ["profile", "from_provider", "to_provider"],
)
CIRCUIT_STATE = Gauge(
    "gateway_circuit_state",
    "Circuit state per target: 0 closed, 1 half-open, 2 open.",
    ["provider", "model"],
)
RATE_LIMITED = Counter(
    "gateway_rate_limited_total", "Requests refused by the rate limiter.", ["token_name"]
)
INFLIGHT = Gauge("gateway_inflight_requests", "Chat requests currently being handled.")
LLM_TOKENS = Counter(
    "gateway_llm_tokens_total",
    "Tokens reported by upstreams.",
    ["provider", "direction"],
)

KNOWN_ROUTES = frozenset(
    {
        "/v1/chat/completions",
        "/v1/models",
        "/healthz",
        "/readyz",
        "/metrics",
        "/openapi.json",
        "/docs",
    }
)


def route_label(path: str) -> str:
    return path if path in KNOWN_ROUTES else "other"


class HTTPMetricsMiddleware:
    """Counts requests and measures time to the last body byte (also for streams)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        route = route_label(scope.get("path", ""))
        start = time.perf_counter()
        status = 500
        stream = "false"
        finished = False

        async def wrapped_send(message: Message) -> None:
            nonlocal status, stream, finished
            if message["type"] == "http.response.start":
                status = int(message["status"])
                for key, value in message.get("headers", []):
                    if key.lower() == b"content-type" and value.startswith(b"text/event-stream"):
                        stream = "true"
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = True
                HTTP_DURATION.labels(route, stream).observe(time.perf_counter() - start)
                HTTP_REQUESTS.labels(route, str(status)).inc()

        try:
            await self.app(scope, receive, wrapped_send)
        finally:
            if not finished:
                # Client went away or the app failed before the last body message.
                HTTP_DURATION.labels(route, stream).observe(time.perf_counter() - start)
                HTTP_REQUESTS.labels(route, str(status)).inc()
