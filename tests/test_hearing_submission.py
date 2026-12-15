"""One owner closes each decode lease as the native call returns or never starts."""

import threading
from typing import TYPE_CHECKING

import pytest

from tests.support.clock_support import FakeClock
from tests.support.hear_support import (
    WAIT_SECONDS,
    CountedLease,
    FakeHearing,
    loaded,
    transcribe,
)

if TYPE_CHECKING:
    from speech_service.hearing import Hearing


def test_the_lease_is_closed_when_the_native_call_returns() -> None:
    engine = FakeHearing()
    hearing = loaded(engine, FakeClock())
    counted = CountedLease()

    text = hearing.submit(counted.lease, transcribe).result(timeout=WAIT_SECONDS)

    assert text == "Guten Tag"
    assert counted.released == 1


def test_the_lease_is_closed_when_the_native_call_fails() -> None:
    engine = FakeHearing()
    engine.fail_transcription = True
    hearing = loaded(engine, FakeClock())
    counted = CountedLease()

    future = hearing.submit(counted.lease, transcribe)
    with pytest.raises(RuntimeError):
        future.result(timeout=WAIT_SECONDS)

    assert counted.released == 1


def test_a_submission_cancelled_before_it_starts_closes_its_lease_and_never_runs() -> (
    None
):
    blocker = FakeHearing(hold=True)
    hearing = loaded(blocker, FakeClock())
    running = CountedLease()
    waiting = CountedLease()
    first = hearing.submit(running.lease, transcribe)
    assert blocker.entered.wait(WAIT_SECONDS)
    second = hearing.submit(waiting.lease, transcribe)

    cancelled = second.cancel()
    blocker.release.set()
    first.result(timeout=WAIT_SECONDS)

    assert cancelled
    assert (running.released, waiting.released) == (1, 1)
    assert len(blocker.heard) == 1


def test_a_submission_that_cannot_be_made_closes_its_lease() -> None:
    hearing = loaded(FakeHearing(), FakeClock())
    hearing.close()
    counted = CountedLease()

    with pytest.raises(RuntimeError):
        hearing.submit(counted.lease, transcribe)

    assert counted.released == 1


def test_a_submission_without_an_engine_closes_its_lease() -> None:
    counted = CountedLease()
    unavailable: Hearing = loaded(None, FakeClock())

    with pytest.raises(RuntimeError):
        unavailable.submit(counted.lease, transcribe)

    assert counted.released == 1


def test_the_engine_is_freed_only_after_the_running_decode_returns() -> None:
    engine = FakeHearing(hold=True)
    hearing = loaded(engine, FakeClock())
    counted = CountedLease()
    future = hearing.submit(counted.lease, transcribe)
    assert engine.entered.wait(WAIT_SECONDS)
    closing = threading.Thread(target=hearing.close)

    late = CountedLease()

    closing.start()
    with pytest.raises(RuntimeError):
        hearing.submit(late.lease, transcribe)
    freed_while_running = engine.closed
    engine.release.set()
    closing.join(WAIT_SECONDS)

    assert future.result(timeout=WAIT_SECONDS) == "Guten Tag"
    assert (freed_while_running, engine.closed) == (0, 1)
    assert late.released == 1


def test_a_waiting_submission_never_runs_when_hearing_closes_and_closes_its_lease() -> (
    None
):
    blocker = FakeHearing(hold=True)
    hearing = loaded(blocker, FakeClock())
    running = CountedLease()
    waiting = CountedLease()
    first = hearing.submit(running.lease, transcribe)
    assert blocker.entered.wait(WAIT_SECONDS)
    second = hearing.submit(waiting.lease, transcribe)
    cancelled = threading.Event()
    second.add_done_callback(lambda _done: cancelled.set())
    closing = threading.Thread(target=hearing.close)

    closing.start()
    assert cancelled.wait(WAIT_SECONDS)
    blocker.release.set()
    closing.join(WAIT_SECONDS)

    assert first.result(timeout=WAIT_SECONDS) == "Guten Tag"
    assert second.cancelled()
    assert (running.released, waiting.released) == (1, 1)
    assert len(blocker.heard) == 1
