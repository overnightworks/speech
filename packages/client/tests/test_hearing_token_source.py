"""The hearing session takes its tokens from a source before every opening."""

from __future__ import annotations

import asyncio
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING

import pytest
from logline import current_traceparent, unit_trace
from logline.testing import configured

from packages.client.tests.support.elapsed_support import (
    SESSION_DEADLINE_SECONDS,
    well_before,
)
from packages.client.tests.support.hearing_support import (
    PERSON_TOKEN,
    WORKLOAD_TOKEN,
    SessionScenario,
    fixed_tokens,
    session_to,
)
from packages.client.tests.support.reconnect_support import (
    BOUND,
    WHOLE_RUN_SECONDS,
    HearScenario,
    Tokens,
    hear,
    hear_through,
    outcome_of,
)
from packages.client.tests.support.scripted_hearing_support import (
    answers_then_drains,
    drains,
    ends_in_order,
    scripted,
)
from speech_client.hearing import (
    CallerTokens,
    Closed,
    NoToken,
    ReconnectFailed,
)
from speech_client.outcomes import (
    PastDeadline,
    Unreachable,
)
from speech_client.wire import (
    AUTHORIZATION_HEADER,
    TRACEPARENT_HEADER,
    WORKLOAD_TOKEN_HEADER,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from packages.client.tests.support.scripted_hearing_support import Script
    from speech_client.hearing import HearingOutcome

pytestmark = pytest.mark.usefixtures("quick_bound")


def test_the_source_is_awaited_before_every_opening_and_its_tokens_travel() -> None:
    async def scenario() -> tuple[int, list[tuple[str | None, str | None]]]:
        tokens = Tokens()
        async with scripted(drains, ends_in_order) as (port, visits):
            await hear(port, HearScenario(token_source=tokens))
            return tokens.calls, [
                (
                    visit.headers.get(WORKLOAD_TOKEN_HEADER),
                    visit.headers.get(AUTHORIZATION_HEADER),
                )
                for visit in visits
            ]

    calls, sent = asyncio.run(scenario())

    assert calls == len(sent) == 2  # noqa: PLR2004 - the opening and the reopening
    assert sent == [
        ("workload-1", "Bearer person-1"),
        ("workload-2", "Bearer person-2"),
    ]


@pytest.mark.parametrize(
    "trace", ["caller's", "ambient", "ambient-unconfigured", "none"]
)
def test_every_opening_sends_the_callers_traceparent_over_the_running_one_or_none(
    trace: str,
) -> None:
    """WIRE-149: every upgrade carries the same traceparent, reopenings included.

    The caller's is given inside a running trace, which it must win over; the
    running trace reaches the upgrade through the host's configured logline, so
    a host that never configured it sends none.
    """
    given = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

    async def scenario() -> tuple[list[str | None], str | None]:
        async with scripted(drains, ends_in_order) as (port, visits):
            if trace == "none":
                await hear(port)
                ambient = None
            else:
                with unit_trace(None):
                    ambient = current_traceparent()
                    await hear(
                        port,
                        HearScenario(
                            traceparent=given if trace == "caller's" else None
                        ),
                    )
            return [visit.headers.get(TRACEPARENT_HEADER) for visit in visits], ambient

    with nullcontext() if trace == "ambient-unconfigured" else configured("speech"):
        sent, ambient = asyncio.run(scenario())

    expected = {"caller's": given, "ambient": ambient}.get(trace)
    assert sent == [expected, expected]


def test_a_session_built_in_one_trace_sends_the_trace_it_is_entered_in() -> None:
    """WIRE-149: the openings carry the trace running when the session runs."""

    async def scenario() -> tuple[list[str | None], str | None]:
        async with scripted(drains, ends_in_order) as (port, visits):
            with unit_trace(None):
                session = session_to(port)
            with unit_trace(None):
                entered_in = current_traceparent()
                await hear_through(session)
            return [
                visit.headers.get(TRACEPARENT_HEADER) for visit in visits
            ], entered_in

    with configured("speech"):
        sent, entered_in = asyncio.run(scenario())

    assert entered_in is not None
    assert sent == [entered_in, entered_in]


@pytest.mark.parametrize("explicit", [False, True], ids=["entered-in", "explicit"])
def test_a_reconnect_carries_the_trace_entered_in_after_the_host_moved_on(
    *, explicit: bool
) -> None:
    """WIRE-149: both openings carry the trace entered in, or the explicit value."""
    given = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

    async def scenario() -> tuple[list[str | None], str | None, str | None]:
        async with scripted(drains, ends_in_order) as (port, visits):
            with unit_trace(None):
                entered_in = current_traceparent()
                session = session_to(
                    port, SessionScenario(traceparent=given if explicit else None)
                )
                async with session:
                    with unit_trace(None):
                        moved_to = current_traceparent()
                        async with asyncio.timeout(WHOLE_RUN_SECONDS):
                            async for _ in session.events():
                                pass
            return (
                [visit.headers.get(TRACEPARENT_HEADER) for visit in visits],
                entered_in,
                moved_to,
            )

    with configured("speech"):
        sent, entered_in, moved_to = asyncio.run(scenario())

    assert entered_in is not None
    assert moved_to not in (None, entered_in)
    expected = given if explicit else entered_in
    assert sent == [expected, expected]


def test_a_token_repr_carries_no_token() -> None:
    shown = repr(CallerTokens(WORKLOAD_TOKEN, PERSON_TOKEN))

    assert WORKLOAD_TOKEN not in shown
    assert PERSON_TOKEN not in shown


@pytest.mark.parametrize("scripts", [(ends_in_order,), (drains, ends_in_order)])
def test_a_source_without_tokens_ends_the_hearing_with_no_token(
    scripts: tuple[Script, ...],
) -> None:
    async def scenario() -> tuple[HearingOutcome | None, int]:
        calls = 0

        async def lapses_at_the_second_call() -> CallerTokens | None:
            nonlocal calls
            calls += 1
            if calls == len(scripts):
                return None
            return await fixed_tokens()

        async with scripted(*scripts) as (port, visits):
            outcome = (
                await hear(port, HearScenario(token_source=lapses_at_the_second_call))
            )[1]
            return outcome, len(visits)

    assert asyncio.run(scenario()) == (NoToken(), len(scripts) - 1)


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("no"), TimeoutError("slow"), OSError("down")],
    ids=["runtime", "timeout", "os"],
)
@pytest.mark.parametrize("reopening", [False, True], ids=["first", "reopened"])
def test_an_exception_of_the_source_is_raised_from_leaving_and_opens_nothing_more(
    failure: Exception, *, reopening: bool
) -> None:
    async def scenario() -> tuple[HearingOutcome | None, int]:
        calls = 0

        async def raises() -> CallerTokens:
            nonlocal calls
            calls += 1
            if calls == (2 if reopening else 1):
                raise failure
            return await fixed_tokens()

        async with scripted(drains, ends_in_order) as (port, visits):
            session = session_to(
                port, SessionScenario(deadline_seconds=10, token_source=raises)
            )
            with pytest.raises(type(failure)) as raised:
                await hear_through(session)
            assert raised.value is failure
            return session.outcome, len(visits)

    assert asyncio.run(scenario()) == (None, 1 if reopening else 0)


def test_a_cancel_the_source_raises_propagates_with_the_closed_outcome() -> None:
    async def scenario() -> HearingOutcome | None:
        async def cancels() -> CallerTokens:
            raise asyncio.CancelledError

        async with scripted(ends_in_order) as (port, _):
            session = session_to(
                port, SessionScenario(deadline_seconds=10, token_source=cancels)
            )
            with pytest.raises(asyncio.CancelledError):
                await hear_through(session)
            return session.outcome

    assert asyncio.run(scenario()) == Closed()


async def _stalls() -> CallerTokens:
    await asyncio.Event().wait()
    raise AssertionError


async def _fails_when_cancelled() -> CallerTokens:
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        message = "the source's own failure"
        raise OSError(message) from None
    raise AssertionError


@pytest.mark.parametrize(
    "source", [_stalls, _fails_when_cancelled], ids=["stalls", "fails-when-cancelled"]
)
def test_a_bound_that_expires_while_the_source_runs_ends_as_that_bound_says(
    source: Callable[[], Awaitable[CallerTokens]],
) -> None:
    started = time.monotonic()

    outcome = outcome_of(
        ends_in_order,
        scenario=HearScenario(
            token_source=source,
            deadline_seconds=SESSION_DEADLINE_SECONDS,
            opening_seconds=0.2,
        ),
    )

    assert outcome == Unreachable()
    assert time.monotonic() - started < well_before(SESSION_DEADLINE_SECONDS)


def test_a_deadline_that_expires_while_the_source_runs_is_past_deadline() -> None:
    outcome = outcome_of(
        ends_in_order,
        scenario=HearScenario(
            token_source=_stalls, deadline_seconds=0.3, opening_seconds=5
        ),
    )

    assert outcome == PastDeadline()


def test_a_source_that_stalls_at_the_reopening_counts_every_attempt_as_failed() -> None:
    async def scenario() -> tuple[HearingOutcome | None, int]:
        calls = 0

        async def stalls_from_the_second_call() -> CallerTokens:
            nonlocal calls
            calls += 1
            if calls > 1:
                await asyncio.Event().wait()
            return await fixed_tokens()

        async with scripted(answers_then_drains) as (port, _):
            outcome = (
                await hear(
                    port,
                    HearScenario(
                        token_source=stalls_from_the_second_call, opening_seconds=0.1
                    ),
                )
            )[1]
            return outcome, calls

    assert asyncio.run(scenario()) == (ReconnectFailed(), 1 + BOUND.attempts)
