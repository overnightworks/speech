"""The one synthesis at a time: first come first served, no thread per waiter."""

import asyncio
import threading
from typing import TYPE_CHECKING

from speech_service.admission_gate import AdmissionGate, Lease
from tests.support.clock_support import FakeClock
from tests.support.poll_support import settle

if TYPE_CHECKING:
    from collections.abc import Callable


MANY_WAITERS = 100
WAIT_SECONDS = 5.0
SHORT_SECONDS = 0.05


def test_a_free_gate_is_taken_even_past_the_deadline() -> None:
    clock = FakeClock()
    gate = AdmissionGate(clock)

    lease = asyncio.run(gate.acquire(clock.now() - 1, MANY_WAITERS))

    assert lease is not None


def test_try_acquire_refuses_while_the_gate_is_held_and_serves_after_release() -> None:
    clock = FakeClock()
    gate = AdmissionGate(clock)
    held = gate.try_acquire()
    assert held is not None

    assert gate.try_acquire() is None
    held.close()

    assert gate.try_acquire() is not None


def test_a_waiter_that_reaches_its_deadline_gets_none() -> None:
    async def scenario() -> tuple[object, bool]:
        clock = FakeClock()
        gate = AdmissionGate(clock)
        held = await gate.acquire(clock.now(), MANY_WAITERS)
        assert held is not None
        waiting = asyncio.create_task(
            gate.acquire(clock.now() + SHORT_SECONDS, MANY_WAITERS)
        )
        await clock.until_a_wait_begins()
        clock.advance(SHORT_SECONDS)
        timed_out = await waiting
        held.close()
        return timed_out, gate.try_acquire() is not None

    timed_out, free_again = asyncio.run(scenario())

    assert timed_out is None
    assert free_again


def test_a_waiter_whose_deadline_passed_before_the_hand_off_gets_none() -> None:
    async def scenario() -> tuple[object, bool]:
        clock = FakeClock()
        gate = AdmissionGate(clock)
        running = gate.try_acquire()
        assert running is not None
        waiting = asyncio.create_task(gate.acquire(clock.now() + WAIT_SECONDS, 1))
        await clock.until_a_wait_begins()
        clock.advance(2 * WAIT_SECONDS)
        running.close()
        timed_out = await waiting
        return timed_out, gate.try_acquire() is not None

    timed_out, free_again = asyncio.run(scenario())

    assert timed_out is None
    assert free_again


def test_waiters_are_served_in_the_order_they_came() -> None:
    async def scenario() -> list[str]:
        clock = FakeClock()
        gate = AdmissionGate(clock)
        first = await gate.acquire(clock.now() + WAIT_SECONDS, MANY_WAITERS)
        assert first is not None
        served: list[str] = []

        async def wait(name: str) -> None:
            lease = await gate.acquire(clock.now() + WAIT_SECONDS, MANY_WAITERS)
            assert lease is not None
            served.append(name)
            lease.close()

        second = asyncio.create_task(wait("second"))
        await settle()
        third = asyncio.create_task(wait("third"))
        await settle()
        first.close()
        await asyncio.gather(second, third)
        return served

    served = asyncio.run(scenario())

    assert served == ["second", "third"]


def test_a_release_from_another_thread_serves_the_waiter() -> None:
    async def scenario() -> bool:
        clock = FakeClock()
        gate = AdmissionGate(clock)
        held = await gate.acquire(clock.now(), MANY_WAITERS)
        assert held is not None
        waiting = asyncio.create_task(
            gate.acquire(clock.now() + WAIT_SECONDS, MANY_WAITERS)
        )
        await settle()
        releasing = threading.Thread(target=held.close)
        releasing.start()
        lease = await waiting
        releasing.join()
        return lease is not None

    assert asyncio.run(scenario())


class _InterleavingGuard:
    """A guard that runs one action, once, right after it is next left."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.after_exit: Callable[[], None] | None = None

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *_exc: object) -> None:
        self._lock.release()
        action, self.after_exit = self.after_exit, None
        if action is not None:
            action()


class _InterleavedGate(AdmissionGate):
    def __init__(self) -> None:
        self.clock = FakeClock()
        super().__init__(self.clock)
        self.interleaving = _InterleavingGuard()
        self._guard = self.interleaving


def test_a_release_right_after_the_gate_is_found_held_still_serves_the_waiter() -> None:
    def release_from_another_thread(held: Lease) -> None:
        releasing = threading.Thread(target=held.close)
        releasing.start()
        releasing.join()

    async def scenario() -> Lease | None:
        gate = _InterleavedGate()
        held = gate.try_acquire()
        assert held is not None
        gate.interleaving.after_exit = lambda: release_from_another_thread(held)
        lease = await gate.acquire(gate.clock.now() + WAIT_SECONDS, MANY_WAITERS)
        assert gate.interleaving.after_exit is None
        return lease

    assert asyncio.run(scenario()) is not None


def test_a_cancelled_waiter_leaves_the_gate_to_the_next() -> None:
    async def scenario() -> bool:
        clock = FakeClock()
        gate = AdmissionGate(clock)
        held = await gate.acquire(clock.now(), MANY_WAITERS)
        assert held is not None
        cancelled = asyncio.create_task(
            gate.acquire(clock.now() + WAIT_SECONDS, MANY_WAITERS)
        )
        await settle()
        next_in_line = asyncio.create_task(
            gate.acquire(clock.now() + WAIT_SECONDS, MANY_WAITERS)
        )
        await settle()
        cancelled.cancel()
        await settle()
        held.close()
        lease = await next_in_line
        return lease is not None

    assert asyncio.run(scenario())


def test_a_waiter_cancelled_after_the_hand_off_is_scheduled_frees_the_gate() -> None:
    async def scenario() -> bool:
        clock = FakeClock()
        gate = AdmissionGate(clock)
        held = await gate.acquire(clock.now(), MANY_WAITERS)
        assert held is not None
        waiting = asyncio.create_task(
            gate.acquire(clock.now() + WAIT_SECONDS, MANY_WAITERS)
        )
        await settle()
        held.close()  # the hand-off to `waiting` is now scheduled on the loop
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await settle()
        return gate.try_acquire() is not None

    assert asyncio.run(scenario())


def test_a_waiter_whose_loop_closed_as_it_was_popped_passes_the_lease_on() -> None:
    gate = _InterleavedGate()
    held = gate.try_acquire()
    assert held is not None
    gone = asyncio.new_event_loop()
    leaving = gone.create_task(
        gate.acquire(gate.clock.now() + WAIT_SECONDS, MANY_WAITERS)
    )
    gone.run_until_complete(settle())

    def leave_and_close_the_loop() -> None:
        leaving.cancel()
        gone.run_until_complete(asyncio.gather(leaving, return_exceptions=True))
        gone.close()

    async def scenario() -> bool:
        next_in_line = asyncio.create_task(
            gate.acquire(gate.clock.now() + WAIT_SECONDS, MANY_WAITERS)
        )
        await settle()
        gate.interleaving.after_exit = leave_and_close_the_loop
        await asyncio.to_thread(held.close)
        lease = await next_in_line
        return lease is not None

    assert asyncio.run(scenario())


def test_a_waiter_cancelled_before_the_hand_off_runs_passes_the_lease_to_the_next() -> (
    None
):
    async def scenario() -> bool:
        clock = FakeClock()
        gate = AdmissionGate(clock)
        held = gate.try_acquire()
        assert held is not None
        cancelled = asyncio.create_task(
            gate.acquire(clock.now() + WAIT_SECONDS, MANY_WAITERS)
        )
        await settle()
        next_in_line = asyncio.create_task(
            gate.acquire(clock.now() + WAIT_SECONDS, MANY_WAITERS)
        )
        await settle()
        cancelled.cancel()  # its wake-up queues ahead of the hand-off the release makes
        held.close()
        await asyncio.gather(cancelled, return_exceptions=True)
        lease = await next_in_line
        return lease is not None

    assert asyncio.run(scenario())


def test_a_lease_gives_the_gate_back_once() -> None:
    clock = FakeClock()
    gate = AdmissionGate(clock)
    lease = gate.try_acquire()
    assert lease is not None
    lease.close()
    other = gate.try_acquire()
    assert other is not None

    lease.close()

    assert gate.try_acquire() is None
