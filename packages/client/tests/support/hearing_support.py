"""The scripted peers and session builders the hearing tests share."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING

from websockets.asyncio.server import serve
from websockets.frames import CloseCode

from speech_client.hearing import (
    OPENING_SECONDS,
    CallerTokens,
    HearingBounds,
    HearingOpening,
    HearingSession,
    TokenSource,
)
from speech_client.realtime_wire import (
    AudioCommitted,
    DurationUsage,
    ItemCreated,
    ServerEvent,
    SessionCreated,
    SessionUpdated,
    SoundDetected,
    SoundName,
    SpeechStarted,
    SpeechStopped,
    SpeechSustained,
    SpeechSustainedFrom,
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptFailed,
    TranscriptionSession,
    TranscriptLanguage,
    error_event,
    item_failure,
)
from speech_client.testing import Close, FakeSpeechService, SayText, SessionAnswer
from speech_client.wire import DRAIN_CLOSE_CODE, Language, RefusalCode

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

    from websockets.asyncio.server import ServerConnection

    from speech_client.hearing import HearingOutcome
    from speech_client.realtime_wire import SustainedSpeech
    from speech_client.testing import BareAnswer, RefusalAnswer, UpgradeAsked

LOOPBACK = "127.0.0.1"
WORKLOAD_TOKEN = "workload-secret"  # noqa: S105 - a scenario value
PERSON_TOKEN = "person-secret"  # noqa: S105 - a scenario value
HEARD_TEXT = "heard-secret-words"
OPENING_MARGIN = 2  # met in time, below the close timeout (10 s)


CREATED_EVENT = SessionCreated(
    session=TranscriptionSession(type="transcription")
).model_dump_json()


DRAINS = SessionAnswer(Close(DRAIN_CLOSE_CODE))
ENDS_IN_ORDER = SessionAnswer(Close(CloseCode.NORMAL_CLOSURE))
SAYS_NONSENSE = SessionAnswer(SayText("not json"), opens=False)


@contextlib.contextmanager
def serving(
    *answers: SessionAnswer | RefusalAnswer | BareAnswer,
) -> Iterator[FakeSpeechService]:
    """The fake, answering the upgrades with `answers` in order."""
    with FakeSpeechService() as fake:
        fake.answer_upgrades(*answers)
        yield fake


def header_of(asked: UpgradeAsked, name: str) -> str | None:
    """The value of the header `name` of the upgrade `asked`, if it carried one."""
    return asked.headers.get(name.lower())


async def fixed_tokens() -> CallerTokens:
    return CallerTokens(WORKLOAD_TOKEN, PERSON_TOKEN)


async def silent_peer(reader: asyncio.StreamReader, _: object) -> None:
    await reader.read()


async def takes_every_event(session: HearingSession) -> None:
    async for _ in session.events():
        pass


async def held_open(session: HearingSession) -> None:
    """Hold `session` open until the task is cancelled."""
    async with session:
        await asyncio.Event().wait()


async def leaves(_: HearingSession) -> None:
    return None


async def passes_the_limit(session: HearingSession) -> None:
    session.send(b"ab")


@dataclass(frozen=True)
class SessionScenario:
    """What a scenario varies about the session it opens."""

    deadline_seconds: float = 5
    held_limit_bytes: int = 1
    opening_seconds: float = OPENING_SECONDS
    token_source: TokenSource = fixed_tokens
    traceparent: str | None = None
    sustained_speech: SustainedSpeech | None = None


def holding_scenario(
    held_limit_bytes: int, token_source: TokenSource = fixed_tokens
) -> SessionScenario:
    """A session with a long deadline that holds up to `held_limit_bytes`."""
    return SessionScenario(
        deadline_seconds=30,
        held_limit_bytes=held_limit_bytes,
        opening_seconds=5,
        token_source=token_source,
    )


def origin_on(port: int) -> str:
    """The origin of the service a test serves inline on the loopback `port`."""
    return f"http://{LOOPBACK}:{port}"


@contextlib.asynccontextmanager
async def serving_in_loop(
    *handlers: Callable[[ServerConnection], Awaitable[None]],
) -> AsyncIterator[tuple[str, list[ServerConnection]]]:
    """Serve connection n with handler n (the last serves the rest) in the test's loop.

    For the cases that move the loop's clock from inside a handler, which a fake on
    a thread of its own cannot meet. Yield the origin and the connections so far.
    """
    arrivals: list[ServerConnection] = []

    async def dispatch(connection: ServerConnection) -> None:
        arrivals.append(connection)
        await handlers[min(len(arrivals), len(handlers)) - 1](connection)

    async with serve(dispatch, LOOPBACK, 0, close_timeout=0.2) as server:
        yield origin_on(server.sockets[0].getsockname()[1]), arrivals


def session_on_port(
    port: int, scenario: SessionScenario = SessionScenario()
) -> HearingSession:
    """A session to the service a test serves inline on `port`."""
    return session_to(origin_on(port), scenario)


def session_to(
    origin: str, scenario: SessionScenario = SessionScenario()
) -> HearingSession:
    return HearingSession(
        HearingBounds(
            origin,
            scenario.deadline_seconds,
            scenario.held_limit_bytes,
            scenario.opening_seconds,
        ),
        HearingOpening(scenario.token_source, (Language.DE,)),
        traceparent=scenario.traceparent,
        sustained_speech=scenario.sustained_speech,
    )


async def outcome_of(
    origin: str,
    deadline_seconds: float = 5,
    opening_seconds: float = OPENING_SECONDS,
) -> HearingOutcome | None:
    async with session_to(
        origin,
        SessionScenario(
            deadline_seconds=deadline_seconds, opening_seconds=opening_seconds
        ),
    ) as session:
        async with asyncio.timeout(deadline_seconds + 5):
            async for _ in session.events():
                pass
        return session.outcome


async def outcome_at(
    port: int, deadline_seconds: float = 5, opening_seconds: float = OPENING_SECONDS
) -> HearingOutcome | None:
    return await outcome_of(origin_on(port), deadline_seconds, opening_seconds)


@contextlib.asynccontextmanager
async def stalled_service(
    says_first: tuple[str, ...] = (CREATED_EVENT,),
    *,
    peers: list[socket.socket] | None = None,
) -> AsyncIterator[tuple[int, asyncio.Event]]:
    """A service that reads the first frame, then stops reading; yields port, opened.

    It says `session.created` first unless told otherwise. When `peers` is given,
    the service's end of the accepted connection is added to it, as a
    non-blocking socket of its own, before `opened` is set.
    """
    released = asyncio.Event()
    opened = asyncio.Event()

    async def stalls(connection: ServerConnection) -> None:
        await connection.recv()
        for message in says_first:
            await connection.send(message)
        if peers is not None:
            stream = connection.transport.get_extra_info("socket")
            peer = socket.socket(fileno=os.dup(stream.fileno()))
            peer.settimeout(0)
            peers.append(peer)
        opened.set()
        connection.transport.pause_reading()
        await released.wait()

    async with serve(stalls, LOOPBACK, 0, close_timeout=0.2) as server:
        try:
            yield server.sockets[0].getsockname()[1], opened
        finally:
            released.set()


HEARD_EVENT = TranscriptDelta(item_id="i", delta=HEARD_TEXT)
HEARD_DELTA = HEARD_EVENT.model_dump_json()


def each_server_event() -> list[ServerEvent]:
    session = TranscriptionSession(type="transcription")
    return [
        SessionCreated(session=session),
        SessionUpdated(session=session),
        SpeechStarted(item_id="item", audio_start_ms=10),
        TranscriptDelta(item_id="item", delta="Wie"),
        SpeechStopped(item_id="item", audio_end_ms=900),
        AudioCommitted(item_id="item", previous_item_id=None),
        ItemCreated(previous_item_id=None, item={"id": "item"}),
        TranscriptCompleted(
            item_id="item",
            transcript="Wie spät",
            usage=DurationUsage(seconds=1.5),
            languages=(TranscriptLanguage(code=Language.DE),),
        ),
        TranscriptFailed(
            item_id="item", error=item_failure(RefusalCode.BUSY, param="audio")
        ),
        error_event(RefusalCode.BUSY, param="audio"),
        SoundDetected(sound=SoundName.LAUGHTER, audio_start_ms=1500, audio_end_ms=3500),
        SpeechSustained(item_id="item", audio_end_ms=416),
        SpeechSustainedFrom(item_id="item", from_ms=96, audio_end_ms=416),
    ]
