"""Resolves the requested model to a chain of targets and runs it with fallback."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from llm_gateway import metrics
from llm_gateway.auth import TokenEntry
from llm_gateway.circuit import STATE_GAUGE, Admission, CircuitBreaker, CircuitRegistry
from llm_gateway.config import GatewayConfig, split_target
from llm_gateway.errors import GatewayError
from llm_gateway.providers.base import (
    CIRCUIT_CLASSES,
    ErrorClass,
    Provider,
    Timeouts,
    UpstreamError,
)
from llm_gateway.providers.registry import ProviderRegistry
from llm_gateway.schemas import Attempt, ChatChunk, ChatRequest, ChatResponse, GatewayInfo

log = logging.getLogger("llm_gateway.router")

T = TypeVar("T")

PROFILE_PREFIX = "profile:"
SKIPPED_OUTCOMES = frozenset({"disabled", "circuit_open"})
DEADLINE_OUTCOME = "deadline"
STREAM_MAX_OUTCOME = "stream_max_duration"
# A timer can fire a few ms early or late (about 15 ms on Windows); this much counts as "on time".
TIMER_SLACK_S = 0.05


@dataclass(frozen=True, slots=True)
class Target:
    provider: str
    model: str
    timeout_s: float

    @property
    def name(self) -> str:
        return f"{self.provider}/{self.model}"


@dataclass(frozen=True, slots=True)
class Route:
    profile: str | None
    deadline_s: float
    targets: tuple[Target, ...]

    @property
    def label(self) -> str:
        return self.profile or "direct"


@dataclass(slots=True)
class CompletionResult:
    response: ChatResponse
    target: Target
    attempts: list[Attempt]
    upstream_s: float


@dataclass(slots=True)
class StreamHandle:
    route: Route
    target: Target
    attempts: list[Attempt]
    leading: list[ChatChunk]
    rest: AsyncIterator[ChatChunk]
    breaker: CircuitBreaker
    ticket: Admission
    upstream_s: float

    @property
    def first(self) -> ChatChunk:
        """The chunk whose id and creation time the whole stream shares."""
        return self.leading[0]


def tried_count(attempts: list[Attempt]) -> int:
    return sum(1 for a in attempts if a.outcome not in SKIPPED_OUTCOMES)


class Router:
    def __init__(
        self, config: GatewayConfig, registry: ProviderRegistry, circuits: CircuitRegistry
    ) -> None:
        self.config = config
        self.registry = registry
        self.circuits = circuits

    # -- resolution -------------------------------------------------------------------------

    def resolve(self, model: str, token: TokenEntry) -> Route:
        if model.startswith(PROFILE_PREFIX):
            name = model.removeprefix(PROFILE_PREFIX)
            if not token.allows_profile(name):
                raise GatewayError(403, "forbidden", f"token may not use profile {name!r}")
            profile = self.config.profiles.get(name)
            if profile is None:
                raise GatewayError(404, "unknown_model", f"unknown profile {name!r}")
            targets = tuple(
                Target(*split_target(e.target), timeout_s=e.timeout_s) for e in profile.chain
            )
            return Route(name, profile.deadline_s, targets)
        try:
            provider, model_id = split_target(model)
        except ValueError:
            raise GatewayError(
                404, "unknown_model", "model must be 'profile:<name>' or '<provider>/<model>'"
            ) from None
        if not token.allows_direct:
            raise GatewayError(403, "forbidden", "token may not call provider models directly")
        entry = self.registry.get(provider)
        if entry is None or model_id not in entry.models:
            raise GatewayError(404, "unknown_model", f"unknown model {model!r}")
        deadline = self.config.direct_deadline_s
        return Route(None, deadline, (Target(provider, model_id, deadline),))

    # -- execution --------------------------------------------------------------------------

    async def complete(self, req: ChatRequest, route: Route) -> CompletionResult:
        async def call(p: Provider, t: Target, timeouts: Timeouts) -> ChatResponse:
            return await p.complete(req, t.model, timeouts)

        response, target, attempts, upstream_s, breaker, ticket = await self._run(route, call)
        breaker.record_success(ticket)
        self._publish_state(target, breaker)
        response.model = target.name
        response.gateway = GatewayInfo(
            profile=route.profile, provider=target.provider, attempts=attempts
        )
        count_tokens(
            target.provider, response.usage.prompt_tokens, response.usage.completion_tokens
        )
        return CompletionResult(response, target, attempts, upstream_s)

    async def open_stream(self, req: ChatRequest, route: Route) -> StreamHandle:
        """Run the chain until a target delivers its first content; fallback ends there.

        Role-only chunks do not count as content. They are buffered, with a stall or error before
        the first real chunk still falling back, and replayed to the client in order.
        """

        async def call(
            p: Provider, t: Target, timeouts: Timeouts
        ) -> tuple[list[ChatChunk], AsyncIterator[ChatChunk]]:
            gen = p.stream(req, t.model, timeouts)
            leading: list[ChatChunk] = []
            try:
                while True:
                    try:
                        chunk = await anext(gen)
                    except StopAsyncIteration:
                        raise UpstreamError(
                            ErrorClass.PROTOCOL, "empty stream", provider=t.provider, model=t.model
                        ) from None
                    leading.append(chunk)
                    if _has_payload(chunk):
                        return leading, gen
            except BaseException:
                await _aclose(gen)
                raise

        (leading, gen), target, attempts, upstream_s, breaker, ticket = await self._run(route, call)
        breaker.record_success(ticket)
        self._publish_state(target, breaker)
        return StreamHandle(route, target, attempts, leading, gen, breaker, ticket, upstream_s)

    def stream_failed(self, handle: StreamHandle, err: UpstreamError) -> None:
        """Record an error that happened after the first chunk was already sent."""
        t = handle.target
        metrics.UPSTREAM_REQUESTS.labels(t.provider, t.model, "midstream_error").inc()
        if err.error_class in CIRCUIT_CLASSES:
            handle.breaker.record_failure(handle.ticket)
            self._publish_state(t, handle.breaker)
        log.warning(
            "midstream_error",
            extra={"target": t.name, "error_class": err.error_class.value, "detail": err.message},
        )

    def stream_capped(self, handle: StreamHandle) -> None:
        """Record a stream cut at the gateway's maximum duration.

        The circuit is left alone: running long says nothing about the target's health.
        """
        t = handle.target
        metrics.UPSTREAM_REQUESTS.labels(t.provider, t.model, STREAM_MAX_OUTCOME).inc()
        log.warning("stream_max_duration", extra={"target": t.name})

    async def _run(
        self,
        route: Route,
        call: Callable[[Provider, Target, Timeouts], Awaitable[T]],
    ) -> tuple[T, Target, list[Attempt], float, CircuitBreaker, Admission]:
        attempts: list[Attempt] = []
        upstream_s = 0.0
        deadline_hit = False
        last_failed: Target | None = None
        start = time.perf_counter()
        for target in route.targets:
            entry = self.registry.get(target.provider)
            if entry is None or entry.provider is None:
                attempts.append(Attempt(target=target.name, outcome="disabled"))
                metrics.UPSTREAM_REQUESTS.labels(target.provider, target.model, "disabled").inc()
                continue
            breaker = self.circuits.get(target.provider, target.model)
            ticket = breaker.allow_request()
            if ticket is None:
                attempts.append(Attempt(target=target.name, outcome="circuit_open"))
                metrics.UPSTREAM_REQUESTS.labels(
                    target.provider, target.model, "circuit_open"
                ).inc()
                self._publish_state(target, breaker)
                continue
            remaining = route.deadline_s - (time.perf_counter() - start)
            if remaining <= 0:
                breaker.release(ticket)
                deadline_hit = True
                break
            budget = min(target.timeout_s, remaining)
            timeouts = Timeouts(connect=min(2.0, budget), read=budget)
            if last_failed is not None:
                metrics.FALLBACKS.labels(route.label, last_failed.provider, target.provider).inc()
            t0 = time.perf_counter()
            try:
                try:
                    async with asyncio.timeout(budget):
                        result = await call(entry.provider, target, timeouts)
                except TimeoutError:
                    raise UpstreamError(
                        ErrorClass.TIMEOUT,
                        f"no answer within {budget:.2f}s",
                        provider=target.provider,
                        model=target.model,
                    ) from None
                except UpstreamError:
                    raise
                except Exception as exc:
                    raise UpstreamError(
                        ErrorClass.PROTOCOL,
                        f"unexpected {type(exc).__name__}: {exc}",
                        provider=target.provider,
                        model=target.model,
                    ) from exc
            except UpstreamError as err:
                elapsed = time.perf_counter() - t0
                upstream_s += elapsed
                out_of_time = (
                    err.error_class is ErrorClass.TIMEOUT
                    and budget < target.timeout_s
                    and elapsed >= budget - TIMER_SLACK_S
                )
                self._record_failure(target, breaker, ticket, err, elapsed, attempts, out_of_time)
                if out_of_time:
                    deadline_hit = True
                    break
                if err.error_class is ErrorClass.BAD_REQUEST:
                    raise GatewayError(
                        400, "upstream_bad_request", err.message, attempts=attempts
                    ) from None
                last_failed = target
                continue
            except BaseException:
                breaker.release(ticket)
                raise
            elapsed = time.perf_counter() - t0
            upstream_s += elapsed
            attempts.append(Attempt(target=target.name, outcome="ok", ms=_ms(elapsed)))
            metrics.UPSTREAM_REQUESTS.labels(target.provider, target.model, "ok").inc()
            metrics.UPSTREAM_DURATION.labels(target.provider).observe(elapsed)
            return result, target, attempts, upstream_s, breaker, ticket
        raise self._exhausted(route, attempts, deadline_hit)

    def _record_failure(
        self,
        target: Target,
        breaker: CircuitBreaker,
        ticket: Admission,
        err: UpstreamError,
        elapsed: float,
        attempts: list[Attempt],
        out_of_time: bool,
    ) -> None:
        """Log one failed attempt.

        A timeout that only happened because the profile deadline cut the budget short is the
        deadline's doing, not the target's: it is reported as `deadline` and spares the circuit.
        """
        outcome = DEADLINE_OUTCOME if out_of_time else err.error_class.value
        attempts.append(Attempt(target=target.name, outcome=outcome, ms=_ms(elapsed)))
        metrics.UPSTREAM_REQUESTS.labels(target.provider, target.model, outcome).inc()
        metrics.UPSTREAM_DURATION.labels(target.provider).observe(elapsed)
        if err.error_class in CIRCUIT_CLASSES and not out_of_time:
            breaker.record_failure(ticket)
        else:
            breaker.release(ticket)
        self._publish_state(target, breaker)
        log.warning(
            "upstream_failed",
            extra={
                "target": target.name,
                "error_class": outcome,
                "status": err.status,
                "detail": err.message,
            },
        )

    @staticmethod
    def _exhausted(route: Route, attempts: list[Attempt], deadline_hit: bool) -> GatewayError:
        tried = [a for a in attempts if a.outcome not in SKIPPED_OUTCOMES]
        if not tried and not deadline_hit:
            return GatewayError(
                503,
                "no_provider_available",
                "no target of the chain is available (disabled or circuit open)",
                attempts=attempts,
            )
        if deadline_hit:
            return GatewayError(
                504,
                "deadline_exceeded",
                f"no answer within the deadline of {route.deadline_s:g}s",
                attempts=attempts,
            )
        if all(a.outcome == ErrorClass.TIMEOUT.value for a in tried):
            return GatewayError(
                504,
                "deadline_exceeded",
                "every tried target timed out within its own time limit",
                attempts=attempts,
            )
        return GatewayError(
            502, "all_targets_failed", "all targets of the chain failed", attempts=attempts
        )

    @staticmethod
    def _publish_state(target: Target, breaker: CircuitBreaker) -> None:
        metrics.CIRCUIT_STATE.labels(target.provider, target.model).set(STATE_GAUGE[breaker.state])

    def publish_all_states(self) -> None:
        for (provider, model), state in self.circuits.states().items():
            metrics.CIRCUIT_STATE.labels(provider, model).set(STATE_GAUGE[state])


def count_tokens(provider: str, prompt: int, completion: int) -> None:
    if prompt:
        metrics.LLM_TOKENS.labels(provider, "prompt").inc(prompt)
    if completion:
        metrics.LLM_TOKENS.labels(provider, "completion").inc(completion)


def _has_payload(chunk: ChatChunk) -> bool:
    """True once a chunk carries content, a finish reason or usage (not just the role)."""
    return chunk.usage is not None or any(
        c.delta.content or c.finish_reason is not None for c in chunk.choices
    )


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


async def _aclose(gen: AsyncIterator[ChatChunk]) -> None:
    aclose = getattr(gen, "aclose", None)
    if aclose is not None:
        with contextlib.suppress(Exception):  # closing a failed upstream stream is best effort
            await aclose()
