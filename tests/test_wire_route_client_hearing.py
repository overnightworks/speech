"""The client's live hearing session against the real service over TCP."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Unpack

import pytest

from speech_client.hearing import (
    CallerTokens,
    Closed,
    HearingSession,
)
from speech_client.outcomes import OverCap, PastDeadline, Refused, Unreachable
from speech_client.realtime_wire import (
    SessionCreated,
    SessionUpdated,
    TranscriptCompleted,
    TranscriptLanguage,
)
from speech_client.wire import Language, RefusalCode
from tests.support.app_hop_support import hearing_session
from tests.support.hear_support import HEARD_TEXT, FakeHearing
from tests.support.identity_support import valid_tokens
from tests.support.live_support import tone_pcm
from tests.support.tcp_server_support import free_loopback_port, serving_over_tcp
from tests.support.transcription_support import hear_runtime

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from speech_client.hearing import HearingOutcome, Reconnected
    from speech_client.realtime_wire import ServerEvent
    from tests.support.app_hop_support import SessionOptions

NOT_A_TOKEN = "no"


@asynccontextmanager
async def _serving_session(
    **options: Unpack[SessionOptions],
) -> AsyncGenerator[HearingSession]:
    """A session open against the real service over TCP."""
    async with (
        serving_over_tcp(hear_runtime(FakeHearing())) as server,
        hearing_session(server.base_url, **options) as session,
    ):
        yield session


async def _until_completed(session: HearingSession) -> list[ServerEvent | Reconnected]:
    seen: list[ServerEvent | Reconnected] = []
    async for event in session.events():
        seen.append(event)
        if isinstance(event, TranscriptCompleted):
            break
    return seen


async def _ended(session: HearingSession) -> HearingOutcome | None:
    async for _ in session.events():
        pass
    return session.outcome


def test_audio_sent_before_the_connection_is_open_is_heard_in_one_turn() -> None:
    """WIRE-48, WIRE-65: held audio reaches the service and a turn comes back."""

    async def scenario() -> list[ServerEvent | Reconnected]:
        async with _serving_session() as session:
            session.send(tone_pcm(0.5))
            session.send(tone_pcm(1.0, level=0))
            return await asyncio.wait_for(_until_completed(session), 10)

    events = asyncio.run(scenario())

    assert isinstance(events[0], SessionCreated)
    assert isinstance(events[-1], TranscriptCompleted)
    assert events[-1].transcript == HEARD_TEXT


def test_a_session_of_one_language_sends_the_set_and_hears_that_language() -> None:
    """WIRE-57, WIRE-136: the client always sends `languages`; completed names one."""

    async def scenario() -> list[ServerEvent | Reconnected]:
        async with _serving_session() as session:
            session.send(tone_pcm(0.5))
            session.send(tone_pcm(1.0, level=0))
            return await asyncio.wait_for(_until_completed(session), 10)

    events = asyncio.run(scenario())

    (updated,) = [event for event in events if isinstance(event, SessionUpdated)]
    setting = updated.session.audio.input.transcription
    assert (setting.language, setting.languages) == (None, (Language.EN,))
    assert isinstance(events[-1], TranscriptCompleted)
    assert events[-1].languages == (TranscriptLanguage(code=Language.EN),)


def test_a_heard_turn_comes_back_with_a_trace_of_its_own_beside_the_callers() -> None:
    """The turn's `traceparent` is the service's, never the caller's one it joined."""
    callers_trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    callers = f"00-{callers_trace_id}-00f067aa0ba902b7-01"

    async def scenario() -> list[ServerEvent | Reconnected]:
        async with (
            serving_over_tcp(hear_runtime(FakeHearing())) as server,
            hearing_session(server.base_url, traceparent=callers) as session,
        ):
            session.send(tone_pcm(0.5))
            session.send(tone_pcm(1.0, level=0))
            return await asyncio.wait_for(_until_completed(session), 10)

    completed = asyncio.run(scenario())[-1]

    assert isinstance(completed, TranscriptCompleted)
    assert completed.traceparent is not None
    assert completed.traceparent.split("-")[1] != callers_trace_id


def test_leaving_the_context_ends_the_session_closed() -> None:
    async def scenario() -> HearingOutcome | None:
        async with _serving_session() as session:
            await anext(session.events())
        return session.outcome

    assert asyncio.run(scenario()) == Closed()


def test_audio_exactly_the_held_limit_is_held_and_the_session_goes_on() -> None:
    async def scenario() -> ServerEvent | Reconnected:
        async with _serving_session(held_limit_bytes=4) as session:
            session.send(b"\0\0\0\0")
            return await asyncio.wait_for(anext(session.events()), 10)

    assert isinstance(asyncio.run(scenario()), SessionCreated)


def test_audio_one_byte_over_the_held_limit_ends_the_session_over_the_cap() -> None:
    async def scenario() -> HearingOutcome | None:
        async with _serving_session(held_limit_bytes=4) as session:
            session.send(b"\0\0\0\0")
            session.send(b"\0")
            return await asyncio.wait_for(_ended(session), 10)

    assert asyncio.run(scenario()) == OverCap()


def test_a_refused_upgrade_gives_the_status_and_the_code() -> None:
    """WIRE-51: the HTTP refusal before the session is the outcome."""

    async def scenario() -> HearingOutcome | None:
        async with _serving_session(
            tokens=CallerTokens(NOT_A_TOKEN, valid_tokens().person_token)
        ) as session:
            return await asyncio.wait_for(_ended(session), 10)

    outcome = asyncio.run(scenario())

    assert isinstance(outcome, Refused)
    assert outcome.code == RefusalCode.UNAUTHORIZED


def test_a_deadline_that_passes_in_an_idle_session_ends_it_past_the_deadline() -> None:
    async def scenario() -> HearingOutcome | None:
        async with _serving_session(deadline_seconds=0.3) as session:
            return await asyncio.wait_for(_ended(session), 10)

    assert asyncio.run(scenario()) == PastDeadline()


def test_a_port_nothing_listens_on_is_unreachable() -> None:
    async def scenario() -> HearingOutcome | None:
        base_url = f"http://127.0.0.1:{free_loopback_port()}"
        async with hearing_session(base_url) as session:
            return await asyncio.wait_for(_ended(session), 10)

    assert asyncio.run(scenario()) == Unreachable()
