"""The scripted peers and session builders the hearing tests share."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

from websockets.asyncio import client as websockets_client
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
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
    SessionCreated,
    TranscriptDelta,
    TranscriptionSession,
)
from speech_client.testing import Close, FakeSpeechService, SayText, SessionAnswer
from speech_client.wire import DRAIN_CLOSE_CODE, Language

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
    from typing import Unpack

    import pytest
    from websockets.asyncio.server import ServerConnection
    from websockets.client import ClientProtocol

    from speech_client.hearing import HearingOutcome
    from speech_client.realtime_wire import SustainedSpeech
    from speech_client.testing import UpgradeAnswer, UpgradeAsked

LOOPBACK = "127.0.0.1"
WORKLOAD_TOKEN = "workload-secret"
PERSON_TOKEN = "person-secret"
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
    *answers: UpgradeAnswer,
) -> Generator[FakeSpeechService]:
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
) -> AsyncGenerator[tuple[str, list[ServerConnection]]]:
    """Serve connection n with handler n (the last serves the rest) in the test's loop.

    For the cases whose handler shares the test's loop, as one that moves the loop's
    clock or is told through asyncio events, which a fake on a thread of its own
    cannot meet. Yield the origin and the connections so far.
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


class DeafPeer:
    """A connection handler that opens a session, then stops reading it.

    It reads the first frame, says `says_first`, and reads nothing more until
    `reads_again` is set; `reads` sets it from the start. `frames` holds what it
    took and `closed` is set once the connection has ended. When `peers` is given,
    the service's end of the accepted connection is added to it, as a
    non-blocking socket of its own, before `opened` is set.
    """

    def __init__(
        self,
        says_first: tuple[str, ...] = (CREATED_EVENT,),
        *,
        reads: bool = False,
        peers: list[socket.socket] | None = None,
    ) -> None:
        """Say `says_first` to each connection; nothing is read until told."""
        self._says_first = says_first
        self._peers = peers
        self.frames: list[str] = []
        self.opened = asyncio.Event()
        self.reads_again = asyncio.Event()
        self.closed = asyncio.Event()
        if reads:
            self.reads_again.set()

    async def __call__(self, connection: ServerConnection) -> None:
        """Serve `connection`, as the class says."""
        self.frames.append(str(await connection.recv()))
        for message in self._says_first:
            await connection.send(message)
        if self._peers is not None:
            stream = connection.transport.get_extra_info("socket")
            peer = socket.socket(fileno=os.dup(stream.fileno()))
            peer.settimeout(0)
            self._peers.append(peer)
        self.opened.set()
        connection.transport.pause_reading()
        # A peer that reads nothing sees no end; the server's own close does.
        told = asyncio.create_task(self.reads_again.wait())
        gone = asyncio.create_task(connection.wait_closed())
        await asyncio.wait({told, gone}, return_when=asyncio.FIRST_COMPLETED)
        told.cancel()
        gone.cancel()
        connection.transport.resume_reading()
        try:
            with contextlib.suppress(ConnectionClosed):
                async for message in connection:
                    self.frames.append(str(message))
        finally:
            self.closed.set()


@contextlib.asynccontextmanager
async def stalled_service(
    says_first: tuple[str, ...] = (CREATED_EVENT,),
    *,
    peers: list[socket.socket] | None = None,
) -> AsyncGenerator[tuple[int, asyncio.Event]]:
    """A service that reads the first frame, then stops reading; yields port, opened.

    It says `session.created` first unless told otherwise. `peers` is `DeafPeer`'s.
    """
    deaf = DeafPeer(says_first, peers=peers)
    async with serve(deaf, LOOPBACK, 0, close_timeout=0.2) as server:
        yield server.sockets[0].getsockname()[1], deaf.opened


HEARD_EVENT = TranscriptDelta(item_id="i", delta=HEARD_TEXT)
HEARD_DELTA = HEARD_EVENT.model_dump_json()


class ConnectionTiming(TypedDict, total=False):
    """The timing and buffer settings websockets builds a client connection with."""

    ping_interval: float | None
    ping_timeout: float | None
    close_timeout: float | None
    max_queue: int | tuple[int | None, int | None] | None
    write_limit: int | tuple[int, int | None]


def tap_connections(
    monkeypatch: pytest.MonkeyPatch, **timing: Unpack[ConnectionTiming]
) -> list[ClientConnection]:
    """The connections the client opens from now on, built with `timing`."""
    opened: list[ClientConnection] = []

    class Tapped(ClientConnection):
        def __init__(
            self, protocol: ClientProtocol, **options: Unpack[ConnectionTiming]
        ) -> None:
            super().__init__(protocol, **options | timing)
            opened.append(self)

    monkeypatch.setattr(websockets_client, "ClientConnection", Tapped)
    return opened


async def flood_until_paused(
    session: HearingSession, connections: list[ClientConnection]
) -> ClientConnection:
    """Send `session` random audio until the transport of its socket has paused.

    Random audio does not compress, so the buffers towards a peer that reads
    nothing fill. The socket is the latest of the tapped `connections` and is
    returned; the chunks that filled it are no longer held.
    """
    connection = connections[-1]
    while not connection.paused:
        session.send(os.urandom(64 * 1024))
        await asyncio.sleep(0)
    return connection
