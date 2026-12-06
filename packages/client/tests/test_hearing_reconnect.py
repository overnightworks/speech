"""The hearing session reopens after a drain or a cut and bounds the attempts."""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING

import pytest
from websockets.asyncio.server import serve

from packages.client.tests.support.elapsed_support import (
    SESSION_DEADLINE_SECONDS,
    well_before,
)
from packages.client.tests.support.hearing_support import (
    CREATED_EVENT,
    HEARD_DELTA,
    LOOPBACK,
    SessionScenario,
    fixed_tokens,
    session_to,
)
from packages.client.tests.support.reconnect_support import (
    BOUND,
    CHUNK,
    UNAVAILABLE,
    HearScenario,
    Tokens,
    hear,
    jumpable_clock,
    outcome_of,
    skip_ahead,
    visits_and_outcome,
)
from packages.client.tests.support.scripted_hearing_support import (
    Refusal,
    Visit,
    answers_then_drains,
    drains,
    drains_before_opening,
    drops_after_opening,
    ends_in_order,
    errored,
    failed,
    opens,
    says,
    scripted,
    speech_started,
    takes_audio,
    updated,
)
from speech_client import hearing
from speech_client.hearing import (
    Closed,
    ReconnectBound,
    ReconnectCause,
    Reconnected,
    ReconnectFailed,
    accept_first_event,
)
from speech_client.outcomes import (
    Cut,
    Malformed,
    PastDeadline,
    Refused,
)
from speech_client.realtime_wire import ServerEvent, SessionCreated, parse_server_event
from speech_client.wire import DRAIN_CLOSE_CODE, RefusalCode, refusal

if TYPE_CHECKING:
    from websockets.asyncio.server import ServerConnection

    from packages.client.tests.support.scripted_hearing_support import Script
    from speech_client.hearing import CallerTokens, HearingOutcome, HearingSession
pytestmark = pytest.mark.usefixtures("quick_bound")

BUSY_RETRY_AFTER_SECONDS = 30
SILENT_OPENING_SECONDS = 30


def test_a_drain_reopens_at_the_same_origin_with_the_same_update() -> None:
    async def scenario() -> tuple[list[ServerEvent | Reconnected], list[Visit]]:
        async with scripted(drains, ends_in_order) as (port, visits):
            events, outcome = await hear(port)
            assert outcome == Closed()
            return events, visits

    events, visits = asyncio.run(scenario())

    assert [type(event) for event in events] == [
        SessionCreated,
        Reconnected,
        SessionCreated,
    ]
    assert len(visits) == 2  # noqa: PLR2004 - the drained session and its successor
    assert visits[0].update is not None
    assert visits[1].update == visits[0].update


@pytest.mark.parametrize(
    ("script", "cause"),
    [
        pytest.param(drains, ReconnectCause.DRAIN, id="drain"),
        pytest.param(drops_after_opening, ReconnectCause.CUT, id="cut-after-opening"),
    ],
)
def test_a_session_that_ends_without_error_after_it_opened_is_reopened(
    script: Script, cause: ReconnectCause
) -> None:
    async def scenario() -> list[ServerEvent | Reconnected]:
        async with scripted(script, ends_in_order) as (port, _):
            return (await hear(port))[0]

    events = asyncio.run(scenario())

    assert Reconnected(cause, 0, 0) in events


@pytest.mark.parametrize(
    ("script", "outcome"),
    [
        pytest.param(
            says(errored(), then_close=DRAIN_CLOSE_CODE), Cut(), id="error-then-drain"
        ),
        pytest.param(
            says(failed("i"), then_close=DRAIN_CLOSE_CODE),
            Cut(),
            id="failed-then-drain",
        ),
        pytest.param(says(errored(), then_close=1011), Cut(), id="error-then-1011"),
        pytest.param(ends_in_order, Closed(), id="close-1000"),
        pytest.param(says(then_close=1001), Closed(), id="close-1001"),
        pytest.param(drains_before_opening, Cut(), id="drain-before-the-first-opening"),
    ],
)
def test_these_ends_do_not_reopen_the_hearing(
    script: Script, outcome: HearingOutcome
) -> None:
    visits, ended = visits_and_outcome(script, ends_in_order)

    assert (visits, ended) == (1, outcome)


@pytest.mark.parametrize(
    "unopened",
    [
        pytest.param(drains_before_opening, id="drain-before-created"),
        pytest.param(UNAVAILABLE, id="unavailable"),
        pytest.param(
            Refusal(RefusalCode.BUSY, retry_after=str(BUSY_RETRY_AFTER_SECONDS)),
            id="busy",
        ),
    ],
)
def test_a_failed_attempt_is_retried_until_the_hearing_goes_on(
    unopened: Script,
) -> None:
    visits, ended = visits_and_outcome(
        answers_then_drains, unopened, unopened, ends_in_order
    )

    assert (visits, ended) == (4, Closed())


async def stays_silent(connection: ServerConnection, visit: Visit) -> None:
    del visit
    await connection.wait_closed()


def test_an_attempt_whose_opening_bound_expires_counts_as_failed() -> None:
    visits, ended = visits_and_outcome(
        drains, stays_silent, ends_in_order, scenario=HearScenario(opening_seconds=0.2)
    )

    assert (visits, ended) == (3, Closed())


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param(drains_before_opening, id="cut-before-created"),
        pytest.param(UNAVAILABLE, id="unavailable"),
        pytest.param(
            Refusal(RefusalCode.BUSY, retry_after=str(BUSY_RETRY_AFTER_SECONDS)),
            id="busy",
        ),
    ],
)
def test_attempts_that_all_fail_end_the_hearing_with_reconnect_failed(
    failing: Script,
) -> None:
    visits, ended = visits_and_outcome(answers_then_drains, failing)

    assert (visits, ended) == (1 + BOUND.attempts, ReconnectFailed())


def test_an_unreachable_service_counts_every_attempt_and_ends_reconnect_failed() -> (
    None
):
    async def scenario() -> HearingOutcome | None:
        async def drains_and_goes(connection: ServerConnection, visit: Visit) -> None:
            await drains(connection, visit)
            server.close()

        async def handler(connection: ServerConnection) -> None:
            await drains_and_goes(connection, Visit(connection.request.headers))

        async with serve(handler, LOOPBACK, 0) as server:
            port = server.sockets[0].getsockname()[1]
            return (await hear(port))[1]

    assert asyncio.run(scenario()) == ReconnectFailed()


def test_a_session_created_in_hand_after_the_bound_expired_fails_the_attempt() -> None:
    created = parse_server_event(CREATED_EVENT)

    with pytest.raises(TimeoutError):
        accept_first_event(created, bound_expired=True)


def test_a_deadline_falling_due_with_the_last_opening_bound_ends_reconnect_failed() -> (
    None
):
    deadline_seconds = 1.5

    async def stalls_past_both(connection: ServerConnection, visit: Visit) -> None:
        visit.update = str(await connection.recv())
        # Both bounds are due in the pass that follows, before the attempt ends.
        skip_ahead(deadline_seconds + 0.1)
        await connection.wait_closed()

    silent_attempts = (stays_silent,) * (BOUND.attempts - 1)

    visits, outcome = visits_and_outcome(
        answers_then_drains,
        *silent_attempts,
        stalls_past_both,
        scenario=HearScenario(opening_seconds=0.2, deadline_seconds=deadline_seconds),
    )

    assert (visits, outcome) == (1 + BOUND.attempts, ReconnectFailed())


def test_a_deadline_due_after_the_reconnect_bound_ran_out_ends_reconnect_failed() -> (
    None
):
    deadline_seconds = 1.5

    async def scenario() -> tuple[int, HearingOutcome | None]:
        jump = jumpable_clock()

        async def stalls_past_both(connection: ServerConnection, visit: Visit) -> None:
            visit.update = str(await connection.recv())
            # The bound ran out and the deadline is due when the attempt is ended.
            jump(BOUND.within_seconds + deadline_seconds)
            await connection.wait_closed()

        async with scripted(answers_then_drains, stalls_past_both) as (port, visits):
            outcome = (
                await hear(
                    port,
                    HearScenario(
                        opening_seconds=0.2, deadline_seconds=deadline_seconds
                    ),
                )
            )[1]
            return len(visits), outcome

    assert asyncio.run(scenario()) == (2, ReconnectFailed())


def test_the_last_failed_attempt_ends_the_hearing_without_a_pause() -> None:
    one_attempt = ReconnectBound(attempts=1, pause_seconds=30, within_seconds=30)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", one_attempt)
        outcome = outcome_of(
            drains, UNAVAILABLE, scenario=HearScenario(deadline_seconds=1)
        )

    assert outcome == ReconnectFailed()


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        pytest.param(
            Refusal(RefusalCode.UNAUTHORIZED),
            Refused(refusal(RefusalCode.UNAUTHORIZED)),
            id="unauthorized",
        ),
        pytest.param(Refusal(None), Malformed(), id="off-contract"),
        pytest.param(
            Refusal(RefusalCode.BUSY), Malformed(), id="busy-without-retry-after"
        ),
    ],
)
def test_any_other_refusal_of_an_attempt_ends_the_hearing_with_it(
    answer: Refusal, outcome: HearingOutcome
) -> None:
    visits, ended = visits_and_outcome(drains, answer, ends_in_order)

    assert (visits, ended) == (2, outcome)


@pytest.mark.parametrize(
    "first_event",
    [HEARD_DELTA, speech_started("i", 0)],
    ids=["a-delta", "speech-started"],
)
@pytest.mark.parametrize("reopening", [False, True], ids=["first", "reopened"])
def test_a_first_event_that_is_not_session_created_is_malformed(
    first_event: str, *, reopening: bool
) -> None:
    async def says_it_first(connection: ServerConnection, visit: Visit) -> None:
        visit.update = str(await connection.recv())
        await connection.send(first_event)
        await connection.wait_closed()

    scripts = (drains, says_it_first) if reopening else (says_it_first,)

    assert outcome_of(*scripts) == Malformed()


def test_no_audio_reaches_a_session_before_its_session_created() -> None:
    async def scenario() -> tuple[bool, list[bytes]]:
        async def opens_late(connection: ServerConnection, visit: Visit) -> None:
            visit.update = str(await connection.recv())
            try:
                async with asyncio.timeout(0.3):
                    await connection.recv()
            except TimeoutError:
                quiet.append(True)
            await connection.send(CREATED_EVENT)
            await takes_audio(connection, visit, 2)
            await connection.close()

        quiet: list[bool] = []
        async with scripted(opens_late) as (port, visits):

            def send(session: HearingSession) -> None:
                session.send(b"a")
                session.send(b"b")

            await hear(port, HearScenario(held_limit_bytes=10, before=send))
            return bool(quiet), visits[0].audio

    assert asyncio.run(scenario()) == (True, [b"a", b"b"])


@pytest.mark.parametrize(
    "dropping",
    [
        pytest.param(drains, id="drain"),
        pytest.param(drops_after_opening, id="cut"),
        pytest.param(says(updated(), then_close=DRAIN_CLOSE_CODE), id="updated-only"),
    ],
)
@pytest.mark.parametrize("audio", [(), (CHUNK,)], ids=["silent", "audio-offered"])
def test_sessions_that_end_unanswered_end_the_hearing_with_reconnect_failed(
    dropping: Script, audio: tuple[bytes, ...]
) -> None:
    def offers(session: HearingSession) -> None:
        for chunk in audio:
            session.send(chunk)

    visits, ended = visits_and_outcome(
        dropping,
        scenario=HearScenario(
            held_limit_bytes=hearing.NEEDED_HOLD_BYTES, before=offers
        ),
    )

    assert (visits, ended) == (BOUND.attempts, ReconnectFailed())


def test_a_session_that_answered_resets_the_bound() -> None:
    visits, ended = visits_and_outcome(
        drains, drains, answers_then_drains, drains, drains, ends_in_order
    )

    assert (visits, ended) == (6, Closed())


def test_a_successful_opening_that_answered_resets_the_bound() -> None:
    visits, ended = visits_and_outcome(
        answers_then_drains,
        UNAVAILABLE,
        UNAVAILABLE,
        answers_then_drains,
        UNAVAILABLE,
        UNAVAILABLE,
        ends_in_order,
    )

    assert (visits, ended) == (7, Closed())


def test_slow_unanswered_sessions_run_the_bound_out_not_the_deadline() -> None:
    slow_bound = ReconnectBound(attempts=100, pause_seconds=0.05, within_seconds=3)

    async def scenario() -> HearingOutcome | None:
        jump = jumpable_clock()

        async def slow_tokens() -> CallerTokens:
            jump(slow_bound.within_seconds * 2 / 3)
            return await fixed_tokens()

        async with scripted(drains) as (port, _):
            return (
                await hear(
                    port, HearScenario(token_source=slow_tokens, opening_seconds=10)
                )
            )[1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", slow_bound)
        ended = asyncio.run(scenario())

    assert ended == ReconnectFailed()


@pytest.mark.parametrize(
    "earlier",
    [
        pytest.param((answers_then_drains,), id="straight-after-an-answer"),
        pytest.param((answers_then_drains, drains), id="after-a-failed-attempt"),
    ],
)
def test_a_reopened_session_that_stays_silent_runs_to_the_hearing_deadline(
    earlier: tuple[Script, ...],
) -> None:
    deadline_seconds = 5
    hearings: list[HearingSession] = []

    async def stays_silent(connection: ServerConnection, visit: Visit) -> None:
        await opens(connection, visit)
        # The audio proves the client took the session.created.
        hearings[0].send(CHUNK)
        await takes_audio(connection, visit, 1)
        # The hearing deadline is due in the pass that follows; the reconnect bound
        # is due with it, and a session the bound ended would end ReconnectFailed.
        skip_ahead(deadline_seconds + BOUND.within_seconds)
        await connection.wait_closed()

    async def scenario() -> HearingOutcome | None:
        async with scripted(*earlier, stays_silent) as (port, _):
            return (
                await hear(
                    port,
                    HearScenario(
                        deadline_seconds=deadline_seconds,
                        held_limit_bytes=hearing.NEEDED_HOLD_BYTES,
                        before=hearings.append,
                    ),
                )
            )[1]

    assert asyncio.run(scenario()) == PastDeadline()


def test_a_session_that_stayed_open_past_the_bound_is_followed_by_an_opening() -> None:
    hearings: list[HearingSession] = []

    async def scenario() -> HearingOutcome | None:
        jump = jumpable_clock()

        async def stays_open_then_drains(
            connection: ServerConnection, visit: Visit
        ) -> None:
            await opens(connection, visit)
            # The audio proves the client took the session.created.
            hearings[0].send(CHUNK)
            await takes_audio(connection, visit, 1)
            jump(BOUND.within_seconds + 1)
            await connection.close(DRAIN_CLOSE_CODE)

        async with scripted(
            answers_then_drains, stays_open_then_drains, ends_in_order
        ) as (
            port,
            _,
        ):
            return (
                await hear(
                    port,
                    HearScenario(
                        held_limit_bytes=hearing.NEEDED_HOLD_BYTES,
                        before=hearings.append,
                    ),
                )
            )[1]

    assert asyncio.run(scenario()) == Closed()


def test_a_repeated_session_created_does_not_answer() -> None:
    created_again = says(CREATED_EVENT, then_close=DRAIN_CLOSE_CODE)

    visits, ended = visits_and_outcome(
        answers_then_drains, *(created_again,) * (BOUND.attempts + 2), ends_in_order
    )

    assert (visits, ended) == (1 + BOUND.attempts, ReconnectFailed())


def test_the_reconnect_bound_ends_the_hearing_within_its_time() -> None:
    long_bound = ReconnectBound(attempts=100, pause_seconds=0.1, within_seconds=0.45)

    async def scenario() -> tuple[HearingOutcome | None, float]:
        async def stays_silent(connection: ServerConnection, visit: Visit) -> None:
            del visit
            await connection.wait_closed()

        async with scripted(drains, stays_silent) as (port, _):
            started = time.monotonic()
            outcome = (
                await hear(port, HearScenario(opening_seconds=SILENT_OPENING_SECONDS))
            )[1]
            return outcome, time.monotonic() - started

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", long_bound)
        outcome, elapsed = asyncio.run(scenario())

    assert outcome == ReconnectFailed()
    assert long_bound.within_seconds <= elapsed


def test_a_deadline_below_the_reconnect_bound_wins() -> None:
    slow_bound = ReconnectBound(attempts=5, pause_seconds=30, within_seconds=30)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", slow_bound)
        outcome = outcome_of(
            drains, UNAVAILABLE, scenario=HearScenario(deadline_seconds=0.5)
        )

    assert outcome == PastDeadline()


def test_a_deadline_due_with_the_bound_during_a_pause_ends_reconnect_failed() -> None:
    pausing_bound = ReconnectBound(attempts=5, pause_seconds=30, within_seconds=1)
    deadline_seconds = 2

    async def fails_into_the_pause(connection: ServerConnection, visit: Visit) -> None:
        del visit
        await connection.wait_closed()
        # The client pauses now; the bound and the deadline are due in one pass.
        skip_ahead(deadline_seconds + pausing_bound.within_seconds)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", pausing_bound)
        outcome = outcome_of(
            drains,
            fails_into_the_pause,
            scenario=HearScenario(
                opening_seconds=0.2, deadline_seconds=deadline_seconds
            ),
        )

    assert outcome == ReconnectFailed()


def test_leaving_during_a_reconnect_ends_the_session_closed_at_once() -> None:
    async def scenario() -> tuple[HearingOutcome | None, float]:
        tokens = Tokens(2)
        async with scripted(drains, ends_in_order) as (port, _):
            session = session_to(
                port,
                SessionScenario(
                    deadline_seconds=SESSION_DEADLINE_SECONDS,
                    held_limit_bytes=1,
                    opening_seconds=SESSION_DEADLINE_SECONDS,
                    token_source=tokens,
                ),
            )
            async with session:
                await tokens.reached(2)
                started = time.monotonic()
            return session.outcome, time.monotonic() - started

    outcome, elapsed = asyncio.run(scenario())

    assert outcome == Closed()
    assert elapsed < well_before(BOUND.within_seconds)


def test_a_cancel_during_a_reconnect_leaves_no_task_behind() -> None:
    async def scenario() -> None:
        tokens = Tokens(2)
        async with scripted(drains) as (port, _):
            with contextlib.suppress(TimeoutError):
                async with (
                    asyncio.timeout(0.5),
                    session_to(
                        port,
                        SessionScenario(
                            deadline_seconds=30,
                            held_limit_bytes=1,
                            opening_seconds=5,
                            token_source=tokens,
                        ),
                    ) as session,
                ):
                    async for _ in session.events():
                        pass
            assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
