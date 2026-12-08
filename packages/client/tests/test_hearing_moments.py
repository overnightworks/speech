"""A hearing names moments at the audio queued and delivers the newest one's event."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from packages.client.tests.support.hearing_support import (
    ENDS_IN_ORDER,
    SessionScenario,
    fixed_tokens,
    serving,
    session_to,
)
from packages.client.tests.support.reconnect_support import (
    CHUNK,
    WHOLE_RUN_SECONDS,
    Tokens,
    collected,
    reads,
)
from speech_client.realtime_wire import (
    AudioAppend,
    SpeechSustainedFrom,
    SustainedSpeech,
    SustainFrom,
    parse_client_event,
)
from speech_client.testing import Close, Say, SessionAnswer, TakeAudio, wait_until
from speech_client.wire import DRAIN_CLOSE_CODE

if TYPE_CHECKING:
    from speech_client.hearing import HearingSession
    from speech_client.realtime_wire import ServerEvent
    from speech_client.testing import FakeSpeechService, ServedSession

pytestmark = [pytest.mark.usefixtures("quick_bound"), pytest.mark.integration]

# A chunk is 100 ms of the browser's 24 kHz audio, and the cases count under 200 ms.
SUSTAINED = SustainedSpeech(duration_ms=200)
HELD_LIMIT = 100_000
QUEUED_BY_THEN_MS = 300


def _session(origin: str, tokens: Tokens | None = None) -> HearingSession:
    return session_to(
        origin,
        SessionScenario(
            deadline_seconds=30,
            held_limit_bytes=HELD_LIMIT,
            opening_seconds=5,
            token_source=fixed_tokens if tokens is None else tokens,
            sustained_speech=SUSTAINED,
        ),
    )


def _moments_heard(events: list[object]) -> list[SpeechSustainedFrom]:
    return [event for event in events if isinstance(event, SpeechSustainedFrom)]


async def _hear_all(session: HearingSession) -> list[object]:
    async with asyncio.timeout(WHOLE_RUN_SECONDS):
        return list(await collected(session))


def _after_moments(
    chunks: int, moments: int, *events: ServerEvent, closes_with: int = 1000
) -> SessionAnswer:
    """Open, take `chunks` chunks and `moments` moments, say `events`, then close."""
    return reads(chunks, moments=moments, says=events, closes_with=closes_with)


def _moments_sent(served: ServedSession) -> list[tuple[int, int]]:
    """Each `sustain_from` the client sent: the chunks before it, and its `from_ms`."""
    chunks = 0
    moments: list[tuple[int, int]] = []
    for frame in served.frames:
        event = parse_client_event(frame)
        if isinstance(event, AudioAppend):
            chunks += 1
        elif isinstance(event, SustainFrom):
            moments.append((chunks, event.from_ms))
    return moments


async def _until_moments_sent(fake: FakeSpeechService, count: int) -> None:
    await asyncio.to_thread(
        wait_until,
        lambda: fake.sessions and len(_moments_sent(fake.sessions[0])) >= count,
    )


@pytest.mark.parametrize(
    ("chunk_sizes", "position_ms"),
    [
        pytest.param((len(CHUNK),) * 2, 200, id="whole-chunks"),
        pytest.param((len(CHUNK), 100), 102, id="rounded-down"),
        pytest.param((46,), 0, id="under-a-millisecond"),
    ],
)
def test_a_moment_is_written_after_the_audio_before_it_at_its_position(
    chunk_sizes: tuple[int, ...], position_ms: int
) -> None:
    """WIRE-176: the moment's `from_ms` is its position, written after the audio."""

    async def scenario() -> tuple[int | None, list[tuple[int, int]]]:
        with serving(_after_moments(len(chunk_sizes) + 1, 1)) as fake:
            async with _session(fake.origin) as session:
                for size in chunk_sizes:
                    session.send(bytes(size))
                named = session.sustain_from_now()
                session.send(bytes(2))
                await _hear_all(session)
            return named, _moments_sent(fake.sessions[0])

    named, moments = asyncio.run(scenario())

    assert named == position_ms
    assert moments == [(len(chunk_sizes), position_ms)]


def test_a_moment_at_the_position_of_the_newest_is_not_written_again() -> None:
    """WIRE-178: an equal moment changes nothing."""

    async def scenario() -> tuple[tuple[int | None, int | None], list[tuple[int, int]]]:
        with serving(_after_moments(2, 1)) as fake:
            async with _session(fake.origin) as session:
                session.send(CHUNK)
                named = (session.sustain_from_now(), session.sustain_from_now())
                session.send(CHUNK)
                await _hear_all(session)
            return named, _moments_sent(fake.sessions[0])

    named, moments = asyncio.run(scenario())

    assert named == (100, 100)
    assert moments == [(1, 100)]


def test_a_moment_named_before_the_older_one_was_written_replaces_it() -> None:
    """WIRE-178: the session holds one moment, and only the newest travels."""

    async def scenario() -> list[tuple[int, int]]:
        with serving(_after_moments(2, 1)) as fake:
            async with _session(fake.origin) as session:
                session.send(CHUNK)
                session.sustain_from_now()
                session.send(CHUNK)
                session.sustain_from_now()
                await _hear_all(session)
            return _moments_sent(fake.sessions[0])

    assert asyncio.run(scenario()) == [(2, 200)]


def test_without_a_moment_the_frames_are_the_audio_appends_alone() -> None:
    """The bytes a hearing writes without a moment are the ones it always wrote."""

    async def scenario() -> tuple[str, ...]:
        with serving(_after_moments(2, 0)) as fake:
            async with _session(fake.origin) as session:
                session.send(b"ab")
                session.send(b"c" * 3 + b"d")
                await _hear_all(session)
            return fake.sessions[0].frames

    _update, *frames = asyncio.run(scenario())

    assert frames == [
        '{"type":"input_audio_buffer.append","audio":"YWI="}',
        '{"type":"input_audio_buffer.append","audio":"Y2NjZA=="}',
    ]


def test_a_session_that_did_not_ask_for_sustained_speech_names_no_moment() -> None:
    async def scenario() -> None:
        with serving(ENDS_IN_ORDER) as fake:
            async with session_to(fake.origin) as session:
                session.sustain_from_now()

    naming = scenario()
    with pytest.raises(ValueError, match="sustained speech"):
        asyncio.run(naming)


def test_no_moment_is_named_while_no_hearing_runs() -> None:
    async def scenario() -> tuple[int | None, int | None]:
        with serving(ENDS_IN_ORDER) as fake:
            session = _session(fake.origin)
            before = session.sustain_from_now()
            async with session:
                await _hear_all(session)
            return before, session.sustain_from_now()

    assert asyncio.run(scenario()) == (None, None)


def test_only_the_event_of_the_newest_moment_is_delivered() -> None:
    """WIRE-178: the event of an older moment arrives late and is dropped."""
    answer = SessionAnswer(
        TakeAudio(2, 2),
        Say(
            SpeechSustainedFrom(item_id="a", from_ms=100, audio_end_ms=400),
            SpeechSustainedFrom(item_id="a", from_ms=200, audio_end_ms=500),
        ),
        Close(),
    )

    async def scenario() -> list[object]:
        with serving(answer) as fake:
            async with _session(fake.origin) as session:
                session.send(CHUNK)
                session.sustain_from_now()
                await _until_moments_sent(fake, 1)
                session.send(CHUNK)
                session.sustain_from_now()
                return await _hear_all(session)

    delivered = _moments_heard(asyncio.run(scenario()))

    assert [(event.from_ms, event.audio_end_ms) for event in delivered] == [(200, 500)]


def test_a_moment_written_before_a_cut_is_written_on_the_next_wire_from_its_start() -> (
    None
):
    """WIRE-176: a moment at the cut opens the next wire, its event on the timeline."""
    first = _after_moments(3, 1, closes_with=DRAIN_CLOSE_CODE)
    second = _after_moments(
        0, 1, SpeechSustainedFrom(item_id="a", from_ms=0, audio_end_ms=340)
    )

    async def scenario() -> tuple[list[object], list[tuple[int, int]]]:
        tokens = Tokens(2)
        with serving(first, second) as fake:
            async with _session(fake.origin, tokens) as session:
                for _ in range(3):
                    session.send(CHUNK)
                session.sustain_from_now()
                await tokens.reached(2)
                tokens.release(2)
                return await _hear_all(session), _moments_sent(fake.sessions[1])

    events, moments = asyncio.run(scenario())

    assert moments == [(0, 0)]
    (heard,) = _moments_heard(events)
    assert (heard.from_ms, heard.audio_end_ms) == (300, 640)


def test_a_moment_below_the_next_wires_start_is_not_written_again() -> None:
    """WIRE-176: every item of the new session begins after such a moment."""
    first = _after_moments(3, 1, closes_with=DRAIN_CLOSE_CODE)

    async def scenario() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        tokens = Tokens(2)
        with serving(first, ENDS_IN_ORDER) as fake:
            async with _session(fake.origin, tokens) as session:
                session.send(CHUNK)
                session.sustain_from_now()
                session.send(CHUNK)
                session.send(CHUNK)
                await tokens.reached(2)
                tokens.release(2)
                await _hear_all(session)
            first_visit, second_visit = fake.sessions
            return _moments_sent(first_visit), _moments_sent(second_visit)

    first_moments, second_moments = asyncio.run(scenario())

    assert first_moments == [(1, 100)]
    assert second_moments == []


def test_a_moment_named_during_the_pause_is_written_on_the_next_wire() -> None:
    """WIRE-176: queued audio and the moment after it go out in order on a new wire."""
    first = _after_moments(1, 0, closes_with=DRAIN_CLOSE_CODE)
    second = _after_moments(2, 1)

    async def scenario() -> tuple[int | None, list[tuple[int, int]]]:
        tokens = Tokens(2)
        with serving(first, second) as fake:
            async with _session(fake.origin, tokens) as session:
                session.send(CHUNK)
                await tokens.reached(2)
                session.send(CHUNK)
                session.send(CHUNK)
                named = session.sustain_from_now()
                tokens.release(2)
                await _hear_all(session)
            return named, _moments_sent(fake.sessions[1])

    named, moments = asyncio.run(scenario())

    assert named == QUEUED_BY_THEN_MS
    assert moments == [(2, 200)]
