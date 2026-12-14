"""Circuit breaker per upstream target (provider + model)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from llm_gateway.config import CircuitConfig

Clock = Callable[[], float]


class CircuitState(StrEnum):
    CLOSED = "closed"
    HALF_OPEN = "half_open"
    OPEN = "open"


# Values exported by the gateway_circuit_state gauge.
STATE_GAUGE = {CircuitState.CLOSED: 0, CircuitState.HALF_OPEN: 1, CircuitState.OPEN: 2}


@dataclass(frozen=True, slots=True)
class Admission:
    """Proof that `allow_request` let a request through.

    It remembers the breaker generation (bumped on every state change) and whether the request is
    the half-open probe. Outcomes reported with a ticket of an older generation are ignored, so a
    request admitted before the circuit opened cannot free the probe or close the circuit.
    """

    generation: int
    probe: bool


class CircuitBreaker:
    """Opens after `failure_threshold` consecutive failures and stays open for `open_seconds`.

    After that one probe request is let through (half-open). Its success closes the circuit,
    its failure opens it again. While the probe runs, other requests are refused.
    """

    def __init__(self, failure_threshold: int, open_seconds: float, clock: Clock = time.monotonic):
        self.failure_threshold = failure_threshold
        self.open_seconds = open_seconds
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False
        self._generation = 0

    @property
    def state(self) -> CircuitState:
        if (
            self._state is CircuitState.OPEN
            and self._clock() - self._opened_at >= self.open_seconds
        ):
            return CircuitState.HALF_OPEN
        return self._state

    def allow_request(self) -> Admission | None:
        """Admit a request, or return None when the circuit refuses it."""
        state = self.state
        if state is CircuitState.CLOSED:
            return Admission(self._generation, probe=False)
        if state is CircuitState.HALF_OPEN and not self._probe_in_flight:
            self._state = CircuitState.HALF_OPEN
            self._generation += 1
            self._probe_in_flight = True
            return Admission(self._generation, probe=True)
        return None

    def record_success(self, ticket: Admission) -> None:
        if ticket.generation != self._generation:
            return
        if ticket.probe:
            self._state = CircuitState.CLOSED
            self._generation += 1
            self._probe_in_flight = False
        self._failures = 0

    def record_failure(self, ticket: Admission) -> None:
        if ticket.generation != self._generation:
            return
        if ticket.probe:
            self._open()
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._open()

    def release(self, ticket: Admission) -> None:
        """End a request whose outcome says nothing about the target's health."""
        if ticket.generation == self._generation and ticket.probe:
            self._probe_in_flight = False

    def _open(self) -> None:
        self._state = CircuitState.OPEN
        self._generation += 1
        self._opened_at = self._clock()
        self._failures = 0
        self._probe_in_flight = False


class CircuitRegistry:
    def __init__(self, cfg: CircuitConfig, clock: Clock = time.monotonic) -> None:
        self._cfg = cfg
        self._clock = clock
        self._breakers: dict[tuple[str, str], CircuitBreaker] = {}

    def get(self, provider: str, model: str) -> CircuitBreaker:
        key = (provider, model)
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = CircuitBreaker(
                self._cfg.failure_threshold, self._cfg.open_seconds, self._clock
            )
            self._breakers[key] = breaker
        return breaker

    def states(self) -> dict[tuple[str, str], CircuitState]:
        return {key: b.state for key, b in self._breakers.items()}
