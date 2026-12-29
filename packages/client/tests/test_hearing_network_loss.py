"""A hearing whose network stops taking audio ends or reopens within its bounds."""

from __future__ import annotations

import asyncio
import contextlib
import os
from typing import TYPE_CHECKING

import pytest

from packages.client.tests.support.elapsed_support import (
    CLOSE_TIMEOUT_SECONDS,
    well_before,
)
from packages.client.tests.support.hearing_support import (
    ConnectionTiming,
    DeafPeer,
    SessionScenario,
    flood_until_paused,
    serving_in_loop,
    session_to,
    tap_connections,
)
from packages.client.tests.support.reconnect_support import (
    CHUNK,
    CHUNK_MS,
    HELD_CHUNKS,
    MARKED_CHUNK,
    audio_sent,
)
from speech_client import hearing
from speech_client.hearing import (
    Closed,
    ReconnectBound,
    Reconnected,
    ReconnectFailed,
)
from speech_client.outcomes import OverCap
from speech_client.realtime_wire import INPUT_BYTES_PER_SECOND, SessionCreated
from speech_client.testing import wait_until

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable
    from typing import Unpack

    from websockets.asyncio.client import ClientConnection

    from speech_client.hearing import HearingSession
    from speech_client.realtime_wire import ServerEvent

pytestmark = pytest.mark.integration

# The scaled bounds of a scenario: a ping falls due before the write bound does.
PING_SECONDS = 1.0
WRITE_SECONDS = 1.5
OPENING_SECONDS = 1.0
REOPENING_SECONDS = 2.0


def _scenario(held_limit_bytes: int = 1024 * 1024) -> SessionScenario:
    return SessionScenario(
        deadline_seconds=30,
        held_limit_bytes=held_limit_bytes,
        opening_seconds=OPENING_SECONDS,
    )


def _tap_pinging_connections(
    monkeypatch: pytest.MonkeyPatch, **timing: Unpack[ConnectionTiming]
) -> list[ClientConnection]:
    # Without a pong timeout a ping follows every interval, so one waits behind a
    # paused transport however long it took to pause.
    pinging: ConnectionTiming = {"ping_interval": PING_SECONDS, "ping_timeout": None}
    return tap_connections(monkeypatch, **(pinging | timing))


async def _paused(
    events: AsyncIterator[ServerEvent | Reconnected],
    session: HearingSession,
    connections: list[ClientConnection],
) -> ClientConnection:
    """Take the opening of the session, then fill its transport."""
    assert isinstance(await anext(events), SessionCreated)
    return await flood_until_paused(session, connections)


@contextlib.asynccontextmanager
async def _speaking(session: HearingSession) -> AsyncGenerator[None]:
    """Send a chunk of audio each time it would have been spoken."""

    async def speaks() -> None:
        while True:
            session.send(os.urandom(len(CHUNK)))
            await asyncio.sleep(CHUNK_MS / 1000)

    speaker = asyncio.create_task(speaks())
    try:
        yield
    finally:
        speaker.cancel()
        await asyncio.wait({speaker})


@pytest.fixture
def scaled_write_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hearing, "WRITE_SECONDS", WRITE_SECONDS)


@pytest.mark.usefixtures("scaled_write_bound")
def test_a_session_whose_audio_stops_moving_is_cut_and_the_hearing_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WIRE-181: the client cuts the session and reopens it."""
    connections = _tap_pinging_connections(monkeypatch)

    async def scenario() -> tuple[object, object]:
        working = DeafPeer(reads=True)
        async with serving_in_loop(DeafPeer(), working) as (origin, _):
            session = session_to(origin, _scenario())
            async with asyncio.timeout(10), session:
                events = session.events()
                await _paused(events, session, connections)
                async with _speaking(session):
                    reopened = await anext(events)
                    opened = await anext(events)
                    await asyncio.to_thread(wait_until, lambda: audio_sent(working))
            return reopened, opened

    reopened, opened = asyncio.run(scenario())

    assert isinstance(reopened, Reconnected)
    assert isinstance(opened, SessionCreated)


@pytest.mark.usefixtures("scaled_write_bound")
@pytest.mark.parametrize(
    "opening_audio_seconds",
    [
        pytest.param(0, id="audio-at-real-rate"),
        pytest.param(0.6, id="with-a-slow-openings-audio-still-held"),
    ],
)
def test_a_network_that_stays_lost_ends_reconnect_failed_and_never_over_cap(
    monkeypatch: pytest.MonkeyPatch, opening_audio_seconds: float
) -> None:
    """WIRE-181: a hearing that cannot be reopened ends `ReconnectFailed`."""
    connections = _tap_pinging_connections(monkeypatch)
    monkeypatch.setattr(
        hearing,
        "RECONNECT_BOUND",
        ReconnectBound(
            attempts=5, pause_seconds=0.05, within_seconds=REOPENING_SECONDS
        ),
    )
    needed_hold = int(
        (OPENING_SECONDS + WRITE_SECONDS + REOPENING_SECONDS) * INPUT_BYTES_PER_SECOND
    )

    async def scenario() -> object:
        async with serving_in_loop(DeafPeer(), DeafPeer(says_first=())) as (origin, _):
            session = session_to(origin, _scenario(needed_hold))
            async with asyncio.timeout(10), session:
                events = session.events()
                await _paused(events, session, connections)
                session.send(bytes(int(opening_audio_seconds * INPUT_BYTES_PER_SECOND)))
                async with _speaking(session):
                    async for _ in events:
                        pass
            return session.outcome

    assert asyncio.run(scenario()) == ReconnectFailed()


def _sends_over_the_limit(session: HearingSession) -> None:
    session.send(bytes(1024 * 1024 + 2))


def _only_leaves(_: HearingSession) -> None:
    pass


@pytest.mark.parametrize(
    ("decides", "outcome"),
    [
        pytest.param(
            _sends_over_the_limit,
            OverCap(),
            id="audio-over-the-limit",
        ),
        pytest.param(_only_leaves, Closed(), id="leaving"),
    ],
)
def test_an_end_decided_behind_a_waiting_ping_comes_within_the_close_timeout(
    monkeypatch: pytest.MonkeyPatch,
    decides: Callable[[HearingSession], None],
    outcome: object,
) -> None:
    connections = _tap_pinging_connections(monkeypatch, close_timeout=1.0)

    async def scenario() -> tuple[object, float]:
        clock = asyncio.get_running_loop().time
        async with serving_in_loop(DeafPeer()) as (origin, _):
            session = session_to(origin, _scenario())
            async with asyncio.timeout(10):
                async with session:
                    connection = await _paused(session.events(), session, connections)
                    # The writer waits for the transport, and behind it a ping.
                    await asyncio.to_thread(
                        wait_until, lambda: len(connection.drain_waiters) > 1
                    )
                    decides(session)
                    decided_at = clock()
                return session.outcome, clock() - decided_at

    ended, elapsed = asyncio.run(scenario())

    assert ended == outcome
    assert elapsed < well_before(CLOSE_TIMEOUT_SECONDS)


@pytest.mark.parametrize(
    ("leaves", "arriving"),
    [
        pytest.param(True, 0, id="leaving"),
        pytest.param(False, HELD_CHUNKS, id="staying"),
    ],
)
def test_audio_held_behind_a_paused_transport_is_written_only_while_the_hearing_runs(
    monkeypatch: pytest.MonkeyPatch, arriving: int, *, leaves: bool
) -> None:
    connections = tap_connections(monkeypatch)

    async def scenario() -> int:
        deaf = DeafPeer()
        async with serving_in_loop(deaf) as (origin, _):
            session = session_to(origin, _scenario())
            async with asyncio.timeout(10):
                async with session:
                    await _paused(session.events(), session, connections)
                    for _ in range(HELD_CHUNKS):
                        session.send(MARKED_CHUNK)
                    if leaves:
                        # Runs once leaving has begun, which waits for the close.
                        asyncio.get_running_loop().call_soon(deaf.reads_again.set)
                    else:
                        deaf.reads_again.set()
                        await asyncio.to_thread(
                            wait_until,
                            lambda: audio_sent(deaf).count(MARKED_CHUNK) == HELD_CHUNKS,
                        )
                await deaf.closed.wait()
                return audio_sent(deaf).count(MARKED_CHUNK)

    assert asyncio.run(scenario()) == arriving


@pytest.mark.parametrize(
    "cancelled",
    [pytest.param(False, id="in-order"), pytest.param(True, id="by-a-cancel")],
)
def test_audio_still_held_as_the_context_is_left_is_not_written(
    *, cancelled: bool
) -> None:
    async def scenario() -> list[bytes]:
        working = DeafPeer(reads=True)
        async with serving_in_loop(working) as (origin, _):

            async def hears() -> None:
                async with session_to(origin, _scenario()) as session:
                    assert isinstance(await anext(session.events()), SessionCreated)
                    session.send(MARKED_CHUNK)
                    if cancelled:
                        raise asyncio.CancelledError

            async with asyncio.timeout(10):
                hearing_task = asyncio.create_task(hears())
                await asyncio.wait({hearing_task})
                if cancelled:
                    assert hearing_task.cancelled()
                else:
                    hearing_task.result()
                await working.closed.wait()
        return audio_sent(working)

    assert asyncio.run(scenario()) == []
