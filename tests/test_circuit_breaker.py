import pytest

from ai_gateway import CircuitBreaker, CircuitOpenError, CircuitState


def make_breaker(**kwargs) -> CircuitBreaker:
    defaults = {
        "name": "test",
        "failure_rate_threshold": 0.5,
        "min_window_calls": 3,
        "recovery_seconds": 0.05,
    }
    return CircuitBreaker(**{**defaults, **kwargs})


class FakeStore:
    """In-memory stand-in for storages.redis.RedisCircuitBreakerStore."""

    def __init__(self):
        self._data: dict[str, dict] = {}
        self.get_calls = 0

    async def get(self, name):
        self.get_calls += 1
        return self._data.get(name)

    async def set(self, name, snapshot):
        self._data[name] = dict(snapshot)


async def test_starts_closed_and_allows_calls():
    breaker = make_breaker()
    await breaker.acquire()
    assert breaker.state is CircuitState.CLOSED


async def test_opens_after_threshold_failures():
    breaker = make_breaker()
    for _ in range(3):
        await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()


async def test_does_not_open_below_min_window_calls():
    """One unlucky failure on a rarely-called model must not trip it on a
    1/1 sample, even though that's a 100% failure rate."""
    breaker = make_breaker(min_window_calls=4)
    await breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED


async def test_opens_on_failure_rate_despite_interleaved_successes():
    """The regression this window exists for: a provider failing ~50% of
    calls never accumulates a consecutive-failure streak, so a counter-based
    breaker left it in every fallback chain forever."""
    breaker = make_breaker(failure_rate_threshold=0.5, min_window_calls=4)
    for _ in range(3):
        await breaker.record_success()
        await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN


async def test_healthy_model_with_occasional_failure_stays_closed():
    breaker = make_breaker(failure_rate_threshold=0.5, min_window_calls=4)
    for _ in range(9):
        await breaker.record_success()
    await breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.failure_rate == pytest.approx(0.1)


async def test_window_is_bounded_by_size():
    """Old failures age out by count, so a model that has since recovered
    isn't judged on evidence from long ago."""
    breaker = make_breaker(failure_rate_threshold=0.5, min_window_calls=4, window_size=4)
    for _ in range(2):
        await breaker.record_failure()
    for _ in range(4):
        await breaker.record_success()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.window_calls == 4
    assert breaker.failure_count == 0


async def test_window_is_bounded_by_age():
    import asyncio

    breaker = make_breaker(failure_rate_threshold=0.5, min_window_calls=2, window_seconds=0.05)
    await breaker.record_failure()
    await asyncio.sleep(0.06)
    await breaker.record_failure()
    # The first failure aged out, so this is 1/1 — below min_window_calls.
    assert breaker.state is CircuitState.CLOSED
    assert breaker.window_calls == 1


async def test_half_open_after_recovery_then_closes_on_success():
    import asyncio

    breaker = make_breaker()
    for _ in range(3):
        await breaker.record_failure()
    await asyncio.sleep(0.06)

    await breaker.acquire()  # probe allowed
    assert breaker.state is CircuitState.HALF_OPEN
    await breaker.record_success()
    assert breaker.state is CircuitState.CLOSED


async def test_half_open_limits_concurrent_probes():
    import asyncio

    breaker = make_breaker(half_open_max_calls=1)
    for _ in range(3):
        await breaker.record_failure()
    await asyncio.sleep(0.06)

    await breaker.acquire()
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()  # second probe rejected while first in flight


async def test_half_open_probe_failure_reopens():
    import asyncio

    breaker = make_breaker()
    for _ in range(3):
        await breaker.record_failure()
    await asyncio.sleep(0.06)

    await breaker.acquire()
    await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()


async def test_trip_persists_state_to_store():
    store = FakeStore()
    breaker = make_breaker(store=store)
    for _ in range(3):
        await breaker.record_failure()
    assert store._data["test"]["state"] == "open"
    assert store._data["test"]["opened_at"] > 0


async def test_new_instance_resumes_open_state_from_store():
    store = FakeStore()
    tripped = make_breaker(store=store)
    for _ in range(3):
        await tripped.record_failure()

    # A fresh CircuitBreaker (e.g. a new process/replica) sharing the same
    # store hydrates as OPEN instead of starting CLOSED.
    resumed = make_breaker(store=store)
    with pytest.raises(CircuitOpenError):
        await resumed.acquire()
    assert resumed.state is CircuitState.OPEN


async def test_hydrates_window_from_store():
    """A replica resuming mid-window inherits the failure evidence, not just
    the state — otherwise every restart hands a flaky provider a clean slate."""
    store = FakeStore()
    original = make_breaker(store=store, min_window_calls=4)
    await original.record_failure()
    await original.record_failure()

    resumed = make_breaker(store=store, min_window_calls=4)
    await resumed.acquire()
    assert resumed.window_calls == 2
    assert resumed.failure_count == 2
    # Two more failures reach the rate threshold across both processes.
    await resumed.record_failure()
    await resumed.record_failure()
    assert resumed.state is CircuitState.OPEN


async def test_hydrates_legacy_snapshot_without_window():
    """A snapshot written by the pre-window code carries only failure_count;
    it must degrade to that evidence rather than reading as a clean slate."""
    store = FakeStore()
    store._data["test"] = {"state": "closed", "failure_count": 2, "opened_at": 0.0}

    breaker = make_breaker(store=store, min_window_calls=3)
    await breaker.acquire()
    assert breaker.failure_count == 2
    await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN


async def test_half_open_probe_success_clears_stale_window():
    """After a recovery probe passes, pre-outage failures must not linger and
    re-trip the breaker on the next single failure."""
    import asyncio

    breaker = make_breaker(min_window_calls=3)
    for _ in range(3):
        await breaker.record_failure()
    await asyncio.sleep(0.06)

    await breaker.acquire()
    await breaker.record_success()
    assert breaker.window_calls == 0

    await breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED


async def test_store_is_read_only_once_per_breaker():
    store = FakeStore()
    breaker = make_breaker(store=store)
    await breaker.acquire()
    await breaker.acquire()
    assert store.get_calls == 1


async def test_no_store_is_behavior_neutral():
    breaker = make_breaker(store=None)
    for _ in range(3):
        await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN


async def test_force_close_resets_a_tripped_breaker():
    breaker = make_breaker()
    for _ in range(3):
        await breaker.record_failure()
    assert breaker.state is CircuitState.OPEN

    await breaker.force_close()

    assert breaker.state is CircuitState.CLOSED
    assert breaker.failure_count == 0
    assert breaker.opened_at == 0.0
    await breaker.acquire()  # no longer fails fast


async def test_force_close_persists_to_store():
    store = FakeStore()
    breaker = make_breaker(store=store)
    for _ in range(3):
        await breaker.record_failure()

    await breaker.force_close()

    assert store._data["test"]["state"] == "closed"
    assert store._data["test"]["failure_count"] == 0


async def test_force_close_on_already_closed_breaker_is_a_no_op():
    breaker = make_breaker()
    await breaker.force_close()
    assert breaker.state is CircuitState.CLOSED


async def test_refresh_reflects_half_open_after_recovery_with_no_traffic():
    """Admin reads (`breaker_details` -> `refresh`) must not show a breaker
    stuck OPEN with retry_after clamped to 0 forever just because nothing
    happened to call `acquire()` after the recovery window elapsed."""
    import asyncio

    breaker = make_breaker()
    for _ in range(3):
        await breaker.record_failure()
    await asyncio.sleep(0.06)

    await breaker.refresh()
    assert breaker.state is CircuitState.HALF_OPEN
    # refresh() must not itself consume the single probe slot.
    await breaker.acquire()
    with pytest.raises(CircuitOpenError):
        await breaker.acquire()
