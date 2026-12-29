"""A reconnect holds audio under the held limit and keeps one audio timeline."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest

from packages.client.tests.support.elapsed_support import (
    SESSION_DEADLINE_SECONDS,
    well_before,
)
from packages.client.tests.support.hearing_support import (
    DRAINS,
    ENDS_IN_ORDER,
    HEARD_EVENT,
    SessionScenario,
    holding_scenario,
    serving,
    session_to,
)
from packages.client.tests.support.reconnect_support import (
    BOUND,
    CHUNK,
    CHUNK_MS,
    UNAVAILABLE,
    WHOLE_RUN_SECONDS,
    HearScenario,
    Tokens,
    audio_sent,
    collected,
    hear,
    reads,
    says,
)
from speech_client import hearing
from speech_client.hearing import (
    NEEDED_HOLD_BYTES,
    OPENING_SECONDS,
    RECONNECT_BOUND,
    WRITE_SECONDS,
    Closed,
    ReconnectCause,
    Reconnected,
)
from speech_client.outcomes import (
    OverCap,
)
from speech_client.realtime_wire import (
    PcmFormat,
    ServerEvent,
    SessionInput,
    SoundDetected,
    SoundName,
    SpeechStarted,
    SpeechStopped,
    SpeechSustained,
)
from speech_client.testing import (
    Drop,
    Say,
    SessionAnswer,
    TakeAudio,
    transcript_completed,
)
from speech_client.wire import DRAIN_CLOSE_CODE

if TYPE_CHECKING:
    from speech_client.hearing import HearingOutcome, HearingSession
    from speech_client.testing import ServedSession

pytestmark = [pytest.mark.usefixtures("quick_bound"), pytest.mark.integration]


def test_one_byte_over_the_held_limit_ends_the_hearing_while_the_source_runs() -> None:
    async def scenario() -> tuple[HearingOutcome | None, float]:
        tokens = Tokens(2)
        with serving(DRAINS, ENDS_IN_ORDER) as fake:
            session = session_to(
                fake.origin,
                SessionScenario(
                    deadline_seconds=SESSION_DEADLINE_SECONDS,
                    held_limit_bytes=3,
                    opening_seconds=SESSION_DEADLINE_SECONDS,
                    token_source=tokens,
                ),
            )
            async with session:
                await tokens.reached(2)
                started = time.monotonic()
                session.send(b"ab")
                session.send(b"cd")
                async with asyncio.timeout(WHOLE_RUN_SECONDS):
                    async for _ in session.events():
                        pass
            return session.outcome, time.monotonic() - started

    outcome, elapsed = asyncio.run(scenario())

    assert outcome == OverCap()
    assert elapsed < well_before(BOUND.within_seconds)


def test_one_byte_over_the_held_limit_ends_the_hearing_during_a_pause() -> None:
    pause_seconds = 10
    pausing = asyncio.Event()

    class AnnouncingBound:
        """The reconnect bound, announcing that the session reads the pause it waits."""

        attempts = 3
        within_seconds = 30

        @property
        def pause_seconds(self) -> float:
            pausing.set()
            return pause_seconds

    async def scenario() -> tuple[HearingOutcome | None, float]:
        with serving(DRAINS, UNAVAILABLE) as fake:
            session = session_to(fake.origin, holding_scenario(1))
            async with session:
                async with asyncio.timeout(WHOLE_RUN_SECONDS):
                    await pausing.wait()
                started = time.monotonic()
                session.send(b"ab")
                async with asyncio.timeout(WHOLE_RUN_SECONDS):
                    async for _ in session.events():
                        pass
            return session.outcome, time.monotonic() - started

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hearing, "RECONNECT_BOUND", AnnouncingBound())
        outcome, elapsed = asyncio.run(scenario())

    assert outcome == OverCap()
    assert elapsed < well_before(pause_seconds)


def test_the_needed_hold_covers_the_opening_write_and_reconnect_bounds_together() -> (
    None
):
    audio_rate = SessionInput().format.rate * PcmFormat.sample_bytes
    together = OPENING_SECONDS + WRITE_SECONDS + RECONNECT_BOUND.within_seconds
    assert together * audio_rate <= NEEDED_HOLD_BYTES


@pytest.mark.parametrize(
    ("extra_bytes", "outcome", "reaching_the_new_session"),
    [
        pytest.param(0, Closed(), NEEDED_HOLD_BYTES, id="at-the-limit"),
        pytest.param(2, OverCap(), 0, id="one-sample-over"),
    ],
)
def test_the_needed_hold_is_held_through_a_reconnect_and_one_sample_more_is_not(
    extra_bytes: int, outcome: HearingOutcome, reaching_the_new_session: int
) -> None:
    async def scenario() -> tuple[HearingOutcome | None, list[ServedSession]]:
        tokens = Tokens(2)
        with serving(DRAINS, reads(3)) as fake:
            session = session_to(
                fake.origin, holding_scenario(NEEDED_HOLD_BYTES, tokens)
            )
            async with session:
                await tokens.reached(2)
                # In parts, each within the message size the fake takes.
                session.send(bytes(NEEDED_HOLD_BYTES // 2))
                session.send(bytes(NEEDED_HOLD_BYTES // 2 - 2))
                session.send(bytes(2 + extra_bytes))
                tokens.release(2)
                async with asyncio.timeout(WHOLE_RUN_SECONDS):
                    async for _ in session.events():
                        pass
            return session.outcome, list(fake.sessions)

    ended, served = asyncio.run(scenario())

    assert ended == outcome
    assert sum(len(chunk) for visit in served[1:] for chunk in audio_sent(visit)) == (
        reaching_the_new_session
    )


def test_audio_held_while_reconnecting_reaches_the_new_session_in_order_once() -> None:
    async def scenario() -> list[list[bytes]]:
        tokens = Tokens(2)
        with serving(reads(2, closes_with=DRAIN_CLOSE_CODE), reads(2)) as fake:
            session = session_to(fake.origin, holding_scenario(10, tokens))
            async with session:
                session.send(b"aa")
                session.send(b"bb")
                await tokens.reached(2)
                session.send(b"cc")
                session.send(b"dd")
                tokens.release(2)
                async with asyncio.timeout(WHOLE_RUN_SECONDS):
                    async for _ in session.events():
                        pass
            return [audio_sent(visit) for visit in fake.sessions]

    assert asyncio.run(scenario()) == [[b"aa", b"bb"], [b"cc", b"dd"]]


async def _positions_of(
    first: SessionAnswer, second: SessionAnswer, chunk_sizes: tuple[int, ...]
) -> list[int]:
    tokens = Tokens(2)
    with serving(first, second) as fake:
        session = session_to(
            fake.origin, holding_scenario(sum(chunk_sizes) + 1, tokens)
        )
        async with session:
            for size in chunk_sizes:
                session.send(bytes(size))
            await tokens.reached(2)
            tokens.release(2)
            async with asyncio.timeout(WHOLE_RUN_SECONDS):
                return [
                    event.audio_start_ms
                    async for event in session.events()
                    if isinstance(event, SpeechStarted)
                ]


@pytest.mark.parametrize(
    ("chunk_sizes", "shift_ms"),
    [
        pytest.param((len(CHUNK),) * 3, 300, id="whole-chunks"),
        pytest.param((len(CHUNK), 100), 102, id="rounded-down"),
        pytest.param((47,), 0, id="under-a-millisecond"),
    ],
)
def test_positions_count_every_byte_whose_write_began_even_one_the_peer_never_read(
    chunk_sizes: tuple[int, ...], shift_ms: int
) -> None:
    # The old peer reads all chunks but the last, so the last was lost in flight.
    first = reads(len(chunk_sizes) - 1, closes_with=DRAIN_CLOSE_CODE)
    second = says(SpeechStarted(item_id="item", audio_start_ms=40), then_close=1000)

    positions = asyncio.run(_positions_of(first, second, chunk_sizes))

    assert positions == [40 + shift_ms]


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        pytest.param(
            SoundDetected(
                sound=SoundName.LAUGHTER, audio_start_ms=40, audio_end_ms=240
            ),
            SoundDetected(
                sound=SoundName.LAUGHTER, audio_start_ms=340, audio_end_ms=540
            ),
            id="sound",
        ),
        pytest.param(
            SpeechSustained(item_id="item", audio_end_ms=240),
            SpeechSustained(item_id="item", audio_end_ms=540),
            id="sustained-speech",
        ),
    ],
)
def test_an_event_after_a_reconnect_is_on_the_hearings_timeline(
    event: SoundDetected | SpeechSustained, expected: SoundDetected | SpeechSustained
) -> None:
    first = reads(3, closes_with=DRAIN_CLOSE_CODE)
    second = says(event, then_close=1000)

    async def scenario() -> list[SoundDetected | SpeechSustained]:
        tokens = Tokens(2)
        with serving(first, second) as fake:
            session = session_to(
                fake.origin, holding_scenario(3 * len(CHUNK) + 1, tokens)
            )
            async with session:
                for _ in range(3):
                    session.send(CHUNK)
                await tokens.reached(2)
                tokens.release(2)
                async with asyncio.timeout(WHOLE_RUN_SECONDS):
                    return [
                        heard
                        async for heard in session.events()
                        if isinstance(heard, type(event))
                    ]

    (heard,) = asyncio.run(scenario())

    assert heard.model_dump(exclude={"event_id"}) == expected.model_dump(
        exclude={"event_id"}
    )


def test_positions_stay_on_one_timeline_across_two_reconnects() -> None:
    async def scenario() -> list[object]:
        tokens = Tokens(2, 3)
        first = reads(3, closes_with=DRAIN_CLOSE_CODE)
        second = reads(
            2,
            closes_with=DRAIN_CLOSE_CODE,
            says=(SpeechStarted(item_id="x", audio_start_ms=50),),
        )
        third = says(SpeechStarted(item_id="y", audio_start_ms=10), then_close=1000)
        with serving(first, second, third) as fake:
            session = session_to(fake.origin, holding_scenario(100_000, tokens))
            async with session:
                reading = asyncio.create_task(collected(session))
                for _ in range(3):
                    session.send(CHUNK)
                await tokens.reached(2)
                for _ in range(2):
                    session.send(CHUNK)
                tokens.release(2)
                await tokens.reached(3)
                tokens.release(3)
                async with asyncio.timeout(WHOLE_RUN_SECONDS):
                    return [
                        event
                        for event in await reading
                        if isinstance(event, SpeechStarted | Reconnected)
                    ]

    events = asyncio.run(scenario())

    assert [
        (event.audio_start_ms if isinstance(event, SpeechStarted) else event)
        for event in events
    ] == [
        Reconnected(ReconnectCause.DRAIN, 0, 300),
        350,
        Reconnected(ReconnectCause.DRAIN, 300, 500),
        510,
    ]


@pytest.mark.parametrize(
    ("turn_events", "unheard_start_ms"),
    [
        pytest.param(
            (
                SpeechStarted(item_id="a", audio_start_ms=100),
                SpeechStopped(item_id="a", audio_end_ms=900),
                transcript_completed("words", item_id="a"),
                SpeechStarted(item_id="b", audio_start_ms=1000),
            ),
            900,
            id="after-the-last-delivered-turn",
        ),
        pytest.param(
            (
                SpeechStarted(item_id="a", audio_start_ms=100),
                SpeechStopped(item_id="a", audio_end_ms=900),
            ),
            0,
            id="no-turn-delivered",
        ),
    ],
)
def test_reconnected_spans_the_audio_after_the_last_delivered_turn(
    turn_events: tuple[ServerEvent, ...], unheard_start_ms: int
) -> None:
    chunks = 15

    hears_and_drops = SessionAnswer(TakeAudio(chunks), Say(*turn_events), Drop())

    async def scenario() -> list[ServerEvent | Reconnected]:
        with serving(hears_and_drops, ENDS_IN_ORDER) as fake:

            def send(session: HearingSession) -> None:
                for _ in range(chunks):
                    session.send(CHUNK)

            return (
                await hear(
                    fake.origin,
                    HearScenario(held_limit_bytes=chunks * len(CHUNK), before=send),
                )
            )[0]

    events = asyncio.run(scenario())

    reconnected = [event for event in events if isinstance(event, Reconnected)]
    assert reconnected == [
        Reconnected(ReconnectCause.CUT, unheard_start_ms, chunks * CHUNK_MS)
    ]


def test_reconnected_comes_before_the_new_sessions_events() -> None:
    async def scenario() -> list[ServerEvent | Reconnected]:
        with serving(DRAINS, says(HEARD_EVENT, then_close=1000)) as fake:
            return (await hear(fake.origin))[0]

    kinds = [type(event).__name__ for event in asyncio.run(scenario())]

    assert kinds == [
        "SessionCreated",
        "Reconnected",
        "SessionCreated",
        "TranscriptDelta",
    ]


def test_a_failed_reconnect_yields_no_reconnected() -> None:
    async def scenario() -> list[ServerEvent | Reconnected]:
        with serving(DRAINS, UNAVAILABLE) as fake:
            return (await hear(fake.origin))[0]

    assert not any(isinstance(event, Reconnected) for event in asyncio.run(scenario()))
