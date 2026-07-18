"""Async-safe circuit breaker.

State machine:

    CLOSED --(failure rate over window >= threshold)--> OPEN
    OPEN --(recovery timeout elapsed)--> HALF_OPEN
    HALF_OPEN --(probe succeeds)--> CLOSED
    HALF_OPEN --(probe fails)--> OPEN

While OPEN, calls fail fast with CircuitOpenError instead of hitting a
provider that is known to be down — protecting latency budgets and avoiding
retry storms against an already-degraded dependency.

The CLOSED -> OPEN trigger is a *rolling failure rate*, not a consecutive
failure count. A consecutive counter only ever catches a provider that is
hard-down: any intermittent success resets it to zero, so a provider failing
~40% of calls (the shape a rate-limited free tier actually has) never trips
and taxes every request with retries plus backoff before the chain falls
through. The window keeps the last `window_size` outcomes and trips once at
least `min_window_calls` of them are in and the failure fraction reaches
`failure_rate_threshold`. Timestamps bound the window in time as well as in
count, so a model called rarely can't trip on failures from an hour ago.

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
from collections import deque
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
    """Failures currently inside the rolling window — not a consecutive
    streak. Reads as "N of `window_calls` recent calls failed"."""
    window_calls: int
    failure_rate: float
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
    failure_rate_threshold: float = 0.5
    min_window_calls: int = 4
    window_size: int = 20
    window_seconds: float = 300.0
    recovery_seconds: float = 30.0
    half_open_max_calls: int = 1
    store: CircuitBreakerStore | None = None

    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _window: deque[tuple[float, bool]] = field(default_factory=deque, init=False)
    """(timestamp, failed) per recent call, oldest first."""
    _opened_at: float = field(default=0.0, init=False)
    _half_open_in_flight: int = field(default=0, init=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _hydrated: bool = field(default=False, init=False)

    @property
    def state(self) -> CircuitState:
        return self._state

    @property
    def failure_count(self) -> int:
        return sum(1 for _, failed in self._window if failed)

    @property
    def window_calls(self) -> int:
        return len(self._window)

    @property
    def failure_rate(self) -> float:
        return self.failure_count / len(self._window) if self._window else 0.0

    @property
    def opened_at(self) -> float:
        return self._opened_at

    def _prune_window(self, now: float) -> None:
        """Drop entries that fell out of the window by age or by count.
        Called under `_lock` by the record_* paths."""
        cutoff = now - self.window_seconds
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()
        while len(self._window) > self.window_size:
            self._window.popleft()

    async def _hydrate(self) -> None:
        if self._hydrated or self.store is None:
            return
        self._hydrated = True
        snapshot = await self.store.get(self.name)
        if snapshot is None:
            return
        try:
            self._state = CircuitState(snapshot["state"])
            self._opened_at = float(snapshot.get("opened_at", 0.0))
            # A snapshot written before the window existed carries only
            # `failure_count`; seed the window with that many failures so an
            # in-flight rollout degrades to the old behaviour rather than
            # silently starting every breaker from a clean slate.
            window = snapshot.get("window")
            if isinstance(window, list):
                self._window = deque(
                    (float(ts), bool(failed))
                    for ts, failed in window
                    if isinstance(ts, int | float)
                )
            else:
                legacy_failures = int(snapshot.get("failure_count", 0))
                now = time.time()
                self._window = deque((now, True) for _ in range(legacy_failures))
        except (KeyError, TypeError, ValueError):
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
                # Retained for a reader still on the pre-window snapshot
                # shape (another replica mid-rollout, the admin surface).
                "failure_count": self.failure_count,
                "window": [[ts, failed] for ts, failed in self._window],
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
                # A passing probe means the provider recovered: clear the
                # window rather than carrying pre-outage failures forward,
                # which would re-trip the breaker on the next single failure.
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                self._window.clear()
                self._state = CircuitState.CLOSED
            else:
                # Records the outcome without changing state. Reachable while
                # OPEN by a call that started before the breaker tripped —
                # only a HALF_OPEN probe may close it, never a straggler.
                now = time.time()
                self._window.append((now, False))
                self._prune_window(now)
            await self._persist()

    async def record_failure(self) -> None:
        async with self._lock:
            if self._state is CircuitState.HALF_OPEN:
                # The probe failed: reopen immediately and restart the recovery clock.
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
                await self._trip()
                return
            now = time.time()
            self._window.append((now, True))
            self._prune_window(now)
            if (
                len(self._window) >= self.min_window_calls
                and self.failure_rate >= self.failure_rate_threshold
            ):
                await self._trip()
            else:
                await self._persist()

    async def _trip(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = time.time()
        # Clear rather than keep: the window that justified tripping must not
        # also be what judges the HALF_OPEN probe, or a single post-recovery
        # failure re-opens on stale pre-outage evidence.
        self._window.clear()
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
            self._window.clear()
            self._opened_at = 0.0
            self._half_open_in_flight = 0
            await self._persist()
