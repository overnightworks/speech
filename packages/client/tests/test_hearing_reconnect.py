"""The hearing session reopens after a drain or a cut and bounds the attempts."""

from __future__ import annotations

import asyncio
import contextlib
import time
from http import HTTPStatus
from typing import TYPE_CHECKING

import pytest
from websockets.asyncio.server import serve

from packages.client.tests.support.elapsed_support import (
    SESSION_DEADLINE_SECONDS,
    well_before,
)
from packages.client.tests.support.hearing_support import (
    CREATED_EVENT,
    DRAINS,
    ENDS_IN_ORDER,
    HEARD_EVENT,
    LOOPBACK,
    SessionScenario,
    fixed_tokens,
    holding_scenario,
    origin_on,
    serving,
    serving_in_loop,
    session_to,
)
from packages.client.tests.support.kernel_support import (
    address_of,
    loop_connects_time_out,
)
from packages.client.tests.support.reconnect_support import (
    ANSWERS_THEN_DRAINS,
    BOUND,
    CHUNK,
    UNAVAILABLE,
    HearScenario,
    Tokens,
    audio_sent,
    hear,
    jumpable_clock,
    outcome_from_answers,
    says,
    skip_ahead,
    visits_and_outcome,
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
from speech_client.realtime_wire import (
    ServerEvent,
    SessionCreated,
    SessionUpdated,
    SpeechStarted,
    TranscriptFailed,
    TranscriptionSession,
    error_event,
    item_failure,
    parse_server_event,
)
from speech_client.testing import (
    BareAnswer,
    Close,
    Drop,
    Open,
    RefusalAnswer,
    Say,
    SessionAnswer,
    TakeAudio,
    wait_until,
)
from speech_client.wire import DRAIN_CLOSE_CODE, RefusalCode, refusal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from websockets.asyncio.server import ServerConnection

    from speech_client.hearing import CallerTokens, HearingOutcome, HearingSession
pytestmark = [pytest.mark.usefixtures("quick_bound"), pytest.mark.integration]

BUSY_RETRY_AFTER_SECONDS = 30
SILENT_OPENING_SECONDS = 30
BUSY = RefusalAnswer(
    refusal(RefusalCode.BUSY), retry_after_seconds=BUSY_RETRY_AFTER_SECONDS
)
DROPS_AFTER_OPENING = SessionAnswer(Drop())
DRAINS_BEFORE_OPENING = SessionAnswer(Close(DRAIN_CLOSE_CODE), opens=False)
STAYS_SILENT = SessionAnswer(opens=False)
UPDATED = SessionUpdated(session=TranscriptionSession(type="transcription"))
STARTED = SpeechStarted(item_id="i", audio_start_ms=0)
UNAVAILABLE_ERROR = error_event(RefusalCode.UNAVAILABLE)
UNAVAILABLE_FAILURE = TranscriptFailed(
    item_id="i", error=item_failure(RefusalCode.UNAVAILABLE)
)


async def _drains(connection: ServerConnection) -> None:
    """An in-loop session that opens and drains."""
    await connection.recv()
    await connection.send(CREATED_EVENT)
    await connection.close(DRAIN_CLOSE_CODE)


async def _answers_then_drains(connection: ServerConnection) -> None:
    await connection.recv()
    await connection.send(CREATED_EVENT)
    await connection.send(STARTED.model_dump_json())
    await connection.close(DRAIN_CLOSE_CODE)


async def _stays_silent(connection: ServerConnection) -> None:
    await connection.wait_closed()


def test_a_drain_reopens_at_the_same_origin_with_the_same_update() -> None:
    async def scenario() -> tuple[list[ServerEvent | Reconnected], list[str]]:
        with serving(DRAINS, ENDS_IN_ORDER) as fake:
            events, outcome = await hear(fake.origin)
            assert outcome == Closed()
            return events, [served.frames[0] for served in fake.sessions]

    events, updates = asyncio.run(scenario())

    assert [type(event) for event in events] == [
        SessionCreated,
        Reconnected,
        SessionCreated,
    ]
    assert len(updates) == 2  # noqa: PLR2004 - the drained session and its successor
    assert updates[1] == updates[0]


@pytest.mark.parametrize(
    ("script", "cause"),
    [
        pytest.param(DRAINS, ReconnectCause.DRAIN, id="drain"),
        pytest.param(DROPS_AFTER_OPENING, ReconnectCause.CUT, id="cut-after-opening"),
    ],
)
def test_a_session_that_ends_without_error_after_it_opened_is_reopened(
    script: SessionAnswer, cause: ReconnectCause
) -> None:
    async def scenario() -> list[ServerEvent | Reconnected]:
        with serving(script, ENDS_IN_ORDER) as fake:
            return (await hear(fake.origin))[0]

    events = asyncio.run(scenario())

    assert Reconnected(cause, 0, 0) in events


@pytest.mark.parametrize(
    ("script", "outcome"),
    [
        pytest.param(
            says(UNAVAILABLE_ERROR, then_close=DRAIN_CLOSE_CODE),
            Cut(),
            id="error-then-drain",
        ),
        pytest.param(
            says(UNAVAILABLE_FAILURE, then_close=DRAIN_CLOSE_CODE),
            Cut(),
            id="failed-then-drain",
        ),
        pytest.param(
            says(UNAVAILABLE_ERROR, then_close=1011), Cut(), id="error-then-1011"
        ),
        pytest.param(ENDS_IN_ORDER, Closed(), id="close-1000"),
        pytest.param(says(then_close=1001), Closed(), id="close-1001"),
        pytest.param(DRAINS_BEFORE_OPENING, Cut(), id="drain-before-the-first-opening"),
    ],
)
def test_these_ends_do_not_reopen_the_hearing(
    script: SessionAnswer, outcome: HearingOutcome
) -> None:
    visits, ended = visits_and_outcome(script, ENDS_IN_ORDER)

    assert (visits, ended) == (1, outcome)


@pytest.mark.parametrize(
    "unopened",
    [
        pytest.param(DRAINS_BEFORE_OPENING, id="drain-before-created"),
        pytest.param(UNAVAILABLE, id="unavailable"),
        pytest.param(BUSY, id="busy"),
    ],
)
def test_a_failed_attempt_is_retried_until_the_hearing_goes_on(
    unopened: SessionAnswer | RefusalAnswer,
) -> None:
    visits, ended = visits_and_outcome(
        ANSWERS_THEN_DRAINS, unopened, unopened, ENDS_IN_ORDER
    )

    assert (visits, ended) == (4, Closed())


def test_an_attempt_whose_opening_bound_expires_counts_as_failed() -> None:
    visits, ended = visits_and_outcome(
        DRAINS, STAYS_SILENT, ENDS_IN_ORDER, scenario=HearScenario(opening_seconds=0.2)
    )

    assert (visits, ended) == (3, Closed())


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param(DRAINS_BEFORE_OPENING, id="cut-before-created"),
        pytest.param(UNAVAILABLE, id="unavailable"),
        pytest.param(BUSY, id="busy"),
    ],
)
def test_attempts_that_all_fail_end_the_hearing_with_reconnect_failed(
    failing: SessionAnswer | RefusalAnswer,
) -> None:
    visits, ended = visits_and_outcome(ANSWERS_THEN_DRAINS, failing)

    assert (visits, ended) == (1 + BOUND.attempts, ReconnectFailed())


def test_an_unreachable_service_counts_every_attempt_and_ends_reconnect_failed() -> (
    None
):
    async def scenario() -> HearingOutcome | None:
        async def drains_and_goes(connection: ServerConnection) -> None:
            await _drains(connection)
            server.close()

        async with serve(drains_and_goes, LOOPBACK, 0) as server:
            port = server.sockets[0].getsockname()[1]
            return (await hear(origin_on(port)))[1]

    assert asyncio.run(scenario()) == ReconnectFailed()


def test_a_timeout_the_network_reports_costs_each_reopening_one_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WIRE-179, WIRE-180: a kernel connect timeout is `Unreachable`, per attempt."""

    async def scenario() -> HearingOutcome | None:
        with serving(ANSWERS_THEN_DRAINS) as fake:
            loop_connects_time_out(monkeypatch, address_of(fake.origin), after=1)
            return (await hear(fake.origin))[1]

    assert asyncio.run(scenario()) == ReconnectFailed()


def test_a_session_created_in_hand_after_the_bound_expired_fails_the_attempt() -> None:
    created = parse_server_event(CREATED_EVENT)

    with pytest.raises(TimeoutError):
        accept_first_event(created, bound_expired=True)


def test_a_deadline_falling_due_with_the_last_opening_bound_ends_reconnect_failed() -> (
    None
):
    deadline_seconds = 1.5

    async def stalls_past_both(connection: ServerConnection) -> None:
        await connection.recv()
        # Both bounds are due in the pass that follows, before the attempt ends.
        skip_ahead(deadline_seconds + 0.1)
        await connection.wait_closed()

    silent_attempts = (_stays_silent,) * (BOUND.attempts - 1)

    async def scenario() -> tuple[int, HearingOutcome | None]:
        async with serving_in_loop(
            _answers_then_drains, *silent_attempts, stalls_past_both
        ) as (origin, arrivals):
            outcome = (
                await hear(
                    origin,
                    HearScenario(
                        opening_seconds=0.2, deadline_seconds=deadline_seconds
                    ),
                )
            )[1]
            return len(arrivals), outcome

    assert asyncio.run(scenario()) == (1 + BOUND.attempts, ReconnectFailed())


def test_a_deadline_due_after_the_reconnect_bound_ran_out_ends_reconnect_failed() -> (
    None
):
    deadline_seconds = 1.5

    async def scenario() -> tuple[int, HearingOutcome | None]:
        jump = jumpable_clock()

        async def stalls_past_both(connection: ServerConnection) -> None:
            await connection.recv()
            # The bound ran out and the deadline is due when the attempt is ended.
            jump(BOUND.within_seconds + deadline_seconds)
            await connection.wait_closed()

        async with serving_in_loop(_answers_then_drains, stalls_past_both) as (
            origin,
            arrivals,
        ):
            outcome = (
                await hear(
                    origin,
                    HearScenario(
                        opening_seconds=0.2, deadline_seconds=deadline_seconds
                    ),
                )
            )[1]
            return len(arrivals), outcome

    assert asyncio.run(scenario()) == (2, ReconnectFailed())


def test_the_last_failed_attempt_ends_the_hearing_without_a_pause() -> None:
    one_attempt = ReconnectBound(attempts=1, pause_seconds=30, within_seconds=30)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", one_attempt)
        outcome = outcome_from_answers(
            DRAINS, UNAVAILABLE, scenario=HearScenario(deadline_seconds=1)
        )

    assert outcome == ReconnectFailed()


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        pytest.param(
            RefusalAnswer(refusal(RefusalCode.UNAUTHORIZED)),
            Refused(refusal(RefusalCode.UNAUTHORIZED)),
            id="unauthorized",
        ),
        pytest.param(
            BareAnswer(HTTPStatus.BAD_GATEWAY), Malformed(), id="off-contract"
        ),
        pytest.param(
            RefusalAnswer(refusal(RefusalCode.BUSY)),
            Malformed(),
            id="busy-without-retry-after",
        ),
    ],
)
def test_any_other_refusal_of_an_attempt_ends_the_hearing_with_it(
    answer: RefusalAnswer | BareAnswer, outcome: HearingOutcome
) -> None:
    visits, ended = visits_and_outcome(DRAINS, answer, ENDS_IN_ORDER)

    assert (visits, ended) == (2, outcome)


@pytest.mark.parametrize(
    "first_event",
    [HEARD_EVENT, STARTED],
    ids=["a-delta", "speech-started"],
)
@pytest.mark.parametrize("reopening", [False, True], ids=["first", "reopened"])
def test_a_first_event_that_is_not_session_created_is_malformed(
    first_event: ServerEvent, *, reopening: bool
) -> None:
    says_it_first = SessionAnswer(Say(first_event), opens=False)
    answers = (DRAINS, says_it_first) if reopening else (says_it_first,)

    assert outcome_from_answers(*answers) == Malformed()


def test_no_audio_reaches_a_session_before_its_session_created() -> None:
    def send(session: HearingSession) -> None:
        session.send(b"aa")
        session.send(b"bb")

    async def scenario() -> list[bytes]:
        with serving(SessionAnswer(opens=False)) as fake:
            hearing_run = asyncio.create_task(
                hear(fake.origin, HearScenario(held_limit_bytes=10, before=send))
            )
            await asyncio.to_thread(wait_until, lambda: fake.sessions)
            (served,) = fake.sessions
            await asyncio.to_thread(wait_until, lambda: served.frames)
            with pytest.raises(TimeoutError):
                await asyncio.to_thread(
                    wait_until, lambda: len(served.frames) > 1, timeout_seconds=0.3
                )
            served.play(Open(), TakeAudio(2), Close())
            await hearing_run
            return audio_sent(served)

    assert asyncio.run(scenario()) == [b"aa", b"bb"]


@pytest.mark.parametrize(
    "dropping",
    [
        pytest.param(DRAINS, id="drain"),
        pytest.param(DROPS_AFTER_OPENING, id="cut"),
        pytest.param(says(UPDATED, then_close=DRAIN_CLOSE_CODE), id="updated-only"),
    ],
)
@pytest.mark.parametrize("audio", [(), (CHUNK,)], ids=["silent", "audio-offered"])
def test_sessions_that_end_unanswered_end_the_hearing_with_reconnect_failed(
    dropping: SessionAnswer, audio: tuple[bytes, ...]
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
        DRAINS, DRAINS, ANSWERS_THEN_DRAINS, DRAINS, DRAINS, ENDS_IN_ORDER
    )

    assert (visits, ended) == (6, Closed())


def test_a_successful_opening_that_answered_resets_the_bound() -> None:
    visits, ended = visits_and_outcome(
        ANSWERS_THEN_DRAINS,
        UNAVAILABLE,
        UNAVAILABLE,
        ANSWERS_THEN_DRAINS,
        UNAVAILABLE,
        UNAVAILABLE,
        ENDS_IN_ORDER,
    )

    assert (visits, ended) == (7, Closed())


def test_slow_unanswered_sessions_run_the_bound_out_not_the_deadline() -> None:
    slow_bound = ReconnectBound(attempts=100, pause_seconds=0.05, within_seconds=3)

    async def scenario() -> HearingOutcome | None:
        jump = jumpable_clock()

        async def slow_tokens() -> CallerTokens:
            jump(slow_bound.within_seconds * 2 / 3)
            return await fixed_tokens()

        with serving(DRAINS) as fake:
            return (
                await hear(
                    fake.origin,
                    HearScenario(token_source=slow_tokens, opening_seconds=10),
                )
            )[1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", slow_bound)
        ended = asyncio.run(scenario())

    assert ended == ReconnectFailed()


@pytest.mark.parametrize(
    "earlier",
    [
        pytest.param((_answers_then_drains,), id="straight-after-an-answer"),
        pytest.param((_answers_then_drains, _drains), id="after-a-failed-attempt"),
    ],
)
def test_a_reopened_session_that_stays_silent_runs_to_the_hearing_deadline(
    earlier: tuple[Callable[[ServerConnection], Awaitable[None]], ...],
) -> None:
    deadline_seconds = 5
    hearings: list[HearingSession] = []

    async def stays_silent(connection: ServerConnection) -> None:
        await connection.recv()
        await connection.send(CREATED_EVENT)
        # The audio proves the client took the session.created.
        hearings[0].send(CHUNK)
        await connection.recv()
        # The hearing deadline is due in the pass that follows; the reconnect bound
        # is due with it, and a session the bound ended would end ReconnectFailed.
        skip_ahead(deadline_seconds + BOUND.within_seconds)
        await connection.wait_closed()

    async def scenario() -> HearingOutcome | None:
        async with serving_in_loop(*earlier, stays_silent) as (origin, _):
            return (
                await hear(
                    origin,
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

        async def stays_open_then_drains(connection: ServerConnection) -> None:
            await connection.recv()
            await connection.send(CREATED_EVENT)
            # The audio proves the client took the session.created.
            hearings[0].send(CHUNK)
            await connection.recv()
            jump(BOUND.within_seconds + 1)
            await connection.close(DRAIN_CLOSE_CODE)

        async def ends_in_order(connection: ServerConnection) -> None:
            await connection.recv()
            await connection.send(CREATED_EVENT)
            await connection.close()

        async with serving_in_loop(
            _answers_then_drains, stays_open_then_drains, ends_in_order
        ) as (origin, _):
            return (
                await hear(
                    origin,
                    HearScenario(
                        held_limit_bytes=hearing.NEEDED_HOLD_BYTES,
                        before=hearings.append,
                    ),
                )
            )[1]

    assert asyncio.run(scenario()) == Closed()


def test_a_repeated_session_created_does_not_answer() -> None:
    created_again = says(
        SessionCreated(session=TranscriptionSession(type="transcription")),
        then_close=DRAIN_CLOSE_CODE,
    )

    visits, ended = visits_and_outcome(
        ANSWERS_THEN_DRAINS, *(created_again,) * (BOUND.attempts + 2), ENDS_IN_ORDER
    )

    assert (visits, ended) == (1 + BOUND.attempts, ReconnectFailed())


def test_the_reconnect_bound_ends_the_hearing_within_its_time() -> None:
    long_bound = ReconnectBound(attempts=100, pause_seconds=0.1, within_seconds=0.45)

    async def scenario() -> tuple[HearingOutcome | None, float]:
        with serving(DRAINS, STAYS_SILENT) as fake:
            started = time.monotonic()
            outcome = (
                await hear(
                    fake.origin, HearScenario(opening_seconds=SILENT_OPENING_SECONDS)
                )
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
        outcome = outcome_from_answers(
            DRAINS, UNAVAILABLE, scenario=HearScenario(deadline_seconds=0.5)
        )

    assert outcome == PastDeadline()


def test_a_deadline_due_with_the_bound_during_a_pause_ends_reconnect_failed() -> None:
    pausing_bound = ReconnectBound(attempts=5, pause_seconds=30, within_seconds=1)
    deadline_seconds = 2

    async def fails_into_the_pause(connection: ServerConnection) -> None:
        await connection.wait_closed()
        # The client pauses now; the bound and the deadline are due in one pass.
        skip_ahead(deadline_seconds + pausing_bound.within_seconds)

    async def scenario() -> HearingOutcome | None:
        async with serving_in_loop(_drains, fails_into_the_pause) as (origin, _):
            return (
                await hear(
                    origin,
                    HearScenario(
                        opening_seconds=0.2, deadline_seconds=deadline_seconds
                    ),
                )
            )[1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", pausing_bound)
        outcome = asyncio.run(scenario())

    assert outcome == ReconnectFailed()


def test_leaving_during_a_reconnect_ends_the_session_closed_at_once() -> None:
    async def scenario() -> tuple[HearingOutcome | None, float]:
        tokens = Tokens(2)
        with serving(DRAINS, ENDS_IN_ORDER) as fake:
            session = session_to(
                fake.origin,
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
        with serving(DRAINS) as fake:
            with contextlib.suppress(TimeoutError):
                async with (
                    asyncio.timeout(0.5),
                    session_to(fake.origin, holding_scenario(1, tokens)) as session,
                ):
                    async for _ in session.events():
                        pass
            assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())
