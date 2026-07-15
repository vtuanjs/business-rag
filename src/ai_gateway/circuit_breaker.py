"""Async-safe circuit breaker.

State machine:

    CLOSED --(failures >= threshold)--> OPEN
    OPEN --(recovery timeout elapsed)--> HALF_OPEN
    HALF_OPEN --(probe succeeds)--> CLOSED
    HALF_OPEN --(probe fails)--> OPEN

While OPEN, calls fail fast with CircuitOpenError instead of hitting a
provider that is known to be down — protecting latency budgets and avoiding
retry storms against an already-degraded dependency.

An optional `CircuitBreakerStore` makes state survive a process restart and
be visible to other replicas sharing the same backend, instead of every
process tracking a model's health independently — see
`storages.redis.RedisCircuitBreakerStore`, the one implementation, wired in
by `ai_gateway.gateway.get_gateway()`. State is loaded once, lazily, on a
breaker's first `acquire()` (not on every call — this is a resume-on-start
mechanism, not a live cross-process sync), and written through on every
transition. `_opened_at` is wall-clock (`time.time()`), not
`time.monotonic()`, since a monotonic clock's epoch resets on process
restart and can't be compared across processes.
"""

import asyncio
import enum
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from ai_gateway.errors import GatewayError


class CircuitState(enum.Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class BreakerDetail:
    """Per-model breaker snapshot for admin/observability surfaces —
    `AIGateway.breaker_details()`, richer than `breaker_states()`'s bare
    state string."""

    model_id: str
    state: str
    failure_count: int
    opened_at: float | None
    recovery_seconds: float
    retry_after_seconds: float | None
    """Seconds remaining until this breaker is eligible to move OPEN ->
    HALF_OPEN, i.e. `recovery_seconds - (now - opened_at)` clamped to >= 0.
    None when not OPEN. Computed fresh on every read (not stored/cached),
    so it counts down across repeated admin-panel polls instead of showing
    the static configured `recovery_seconds` forever — there's no Redis TTL
    to read this off of, since `RedisCircuitBreakerStore` deliberately sets
    no expiry on its keys (see that class's docstring)."""


class CircuitOpenError(GatewayError):
    def __init__(self, name: str, retry_after: float):
        self.name = name
        self.retry_after = retry_after
        super().__init__(f"Circuit '{name}' is open; retry in {retry_after:.1f}s")


class CircuitBreakerStore(Protocol):
    """Backend a `CircuitBreaker` persists/loads its state against. A
    separate, narrow Protocol (matched structurally, so any
    `storages.interface.CircuitBreakerStore` implementation already
    satisfies this without importing it) — same pattern as
    `ai_gateway.cache.EmbeddingCacheStore`, keeping `ai_gateway` free of a
    `storages` import here."""

    async def get(self, name: str) -> dict[str, Any] | None:
        """Return the stored snapshot for a breaker, or None if none exists."""
        ...

    async def set(self, name: str, snapshot: dict[str, Any]) -> None: ...


@dataclass
class CircuitBreaker:
    name: str
    failure_threshold: int = 5
    recovery_seconds: float = 30.0
    half_open_max_calls: int = 1
    store: CircuitBreakerStore | None = None

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _opened_at: float = field(default=0.0, init=False)
    _half_open_in_flight: int = field(default=0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _hydrated: bool = field(default=False, init=False)

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def failure_count(self) -> int:
        return self._failure_count

    @property
    def opened_at(self) -> float:
        return self._opened_at

    async def _hydrate(self) -> None:
        if self._hydrated or self.store is None:
            return
        self._hydrated = True
        snapshot = await self.store.get(self.name)
        if snapshot is None:
            return
        try:
            self._state = CircuitState(snapshot["state"])
            self._failure_count = int(snapshot.get("failure_count", 0))
            self._opened_at = float(snapshot.get("opened_at", 0.0))
        except (KeyError, ValueError):
            pass  # corrupt/unrecognized snapshot: fall back to a fresh CLOSED breaker

    async def refresh(self) -> None:
        """Hydrate from the store if this breaker hasn't been hydrated yet
        in this process. Used by admin/observability reads
        (`AIGateway.breaker_details`) so a model this process has never
        `acquire()`d — e.g. it only ever tripped in another replica or the
        eval worker — still reflects that persisted state instead of
        silently defaulting to CLOSED. Also applies `_maybe_expire()` so a
        breaker nothing has called since its recovery window elapsed still
        shows as HALF_OPEN here instead of OPEN with a stuck `retry_after=0`."""
        await self._hydrate()
        await self._maybe_expire()

    async def _maybe_expire(self) -> None:
        """If OPEN and the recovery window has elapsed, transition to
        HALF_OPEN. Split out of `acquire()` so admin reads (`refresh`) can
        apply the same timer-based transition without going through the
        call-admission path — otherwise a breaker nothing has called since
        expiry sits reporting OPEN with `retry_after_seconds` clamped to 0
        indefinitely."""
        async with self._lock:
            if self._state is CircuitState.OPEN:
                elapsed = time.time() - self._opened_at
                if elapsed >= self.recovery_seconds:
                    self._state = CircuitState.HALF_OPEN
                    self._half_open_in_flight = 0
                    await self._persist()

    async def _persist(self) -> None:
        if self.store is None:
            return
        await self.store.set(
            self.name,
            {
                "state": self._state.value,
                "failure_count": self._failure_count,
                "opened_at": self._opened_at,
            },
        )

    async def acquire(self) -> None:
        """Check whether a call may proceed. Raises CircuitOpenError if not."""
        await self._hydrate()
        await self._maybe_expire()
        async with self._lock:
            if self._state is CircuitState.OPEN:
                elapsed = time.time() - self._opened_at
                raise CircuitOpenError(self.name, self.recovery_seconds - elapsed)

            if self._state is CircuitState.HALF_OPEN:
                if self._half_open_in_flight >= self.half_open_max_calls:
                    raise CircuitOpenError(self.name, self.recovery_seconds)
                self._half_open_in_flight += 1

    async def record_success(self) -> None:
        async with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            await self._persist()

    async def record_failure(self) -> None:
        async with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                # The probe failed: reopen immediately and restart the recovery clock.
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                await self._trip()
                return
            self._failure_count += 1
            if self._failure_count >= self.failure_threshold:
                await self._trip()
            else:
                await self._persist()

    async def _trip(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = time.time()
        self._failure_count = 0
        await self._persist()

    async def force_close(self) -> None:
        """Manually reset to CLOSED, e.g. an admin confirming a provider has
        recovered before the recovery timeout would have flipped it to
        HALF_OPEN on its own. Only affects this process's in-memory breaker
        (and its persisted snapshot, if a store is configured) — a replica
        that already hydrated its own breaker keeps tracking independently
        until it next trips or recovers, same "resume-on-start, not a live
        cross-process sync" model as `_hydrate`."""
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = 0.0
            self._half_open_in_flight = 0
            await self._persist()
