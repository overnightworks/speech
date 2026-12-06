"""The scripted peers and session builders the hearing tests share."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING

from websockets.asyncio.server import serve

from speech_client.hearing import (
    OPENING_SECONDS,
    CallerTokens,
    HearingBounds,
    HearingOpening,
    HearingSession,
    TokenSource,
)
from speech_client.realtime_wire import (
    SessionCreated,
    TranscriptDelta,
    TranscriptionSession,
)
from speech_client.wire import Language

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from websockets.asyncio.server import ServerConnection

    from speech_client.hearing import HearingOutcome
    from speech_client.realtime_wire import SustainedSpeech

LOOPBACK = "127.0.0.1"
WORKLOAD_TOKEN = "workload-secret"  # noqa: S105 - a scenario value
PERSON_TOKEN = "person-secret"  # noqa: S105 - a scenario value
HEARD_TEXT = "heard-secret-words"
OPENING_MARGIN = 2  # met in time, below the close timeout (10 s)


CREATED_EVENT = SessionCreated(
    session=TranscriptionSession(type="transcription")
).model_dump_json()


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


def session_to(
    port: int, scenario: SessionScenario = SessionScenario()
) -> HearingSession:
    return HearingSession(
        HearingBounds(
            f"http://{LOOPBACK}:{port}",
            scenario.deadline_seconds,
            scenario.held_limit_bytes,
            scenario.opening_seconds,
        ),
        HearingOpening(scenario.token_source, (Language.DE,)),
        traceparent=scenario.traceparent,
        sustained_speech=scenario.sustained_speech,
    )


async def outcome_at(
    port: int, deadline_seconds: float = 5, opening_seconds: float = OPENING_SECONDS
) -> HearingOutcome | None:
    async with session_to(
        port,
        SessionScenario(
            deadline_seconds=deadline_seconds, opening_seconds=opening_seconds
        ),
    ) as session:
        async with asyncio.timeout(deadline_seconds + 5):
            async for _ in session.events():
                pass
        return session.outcome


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


HEARD_DELTA = TranscriptDelta(item_id="i", delta=HEARD_TEXT).model_dump_json()
