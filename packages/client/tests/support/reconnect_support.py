"""The scripted scenarios of the hearing reconnect tests share: peers, sources, runs."""

from __future__ import annotations

import asyncio
import base64
import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from websockets.asyncio.server import serve

from packages.client.tests.support.hearing_support import (
    LOOPBACK,
    SessionScenario,
    serving,
    session_to,
)
from speech_client.hearing import (
    CallerTokens,
    ReconnectBound,
    Reconnected,
)
from speech_client.realtime_wire import (
    AudioAppend,
    PcmFormat,
    ServerEvent,
    SessionInput,
    SpeechStarted,
    parse_client_event,
)
from speech_client.testing import (
    Close,
    RefusalAnswer,
    Say,
    SessionAnswer,
    TakeAudio,
)
from speech_client.wire import DRAIN_CLOSE_CODE, RefusalCode, refusal

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from websockets.asyncio.server import ServerConnection

    from speech_client.hearing import HearingOutcome, HearingSession
    from speech_client.testing import BareAnswer, ServedSession


BOUND = ReconnectBound(attempts=3, pause_seconds=0.05, within_seconds=3)
CHUNK_MS = 100
CHUNK = bytes(SessionInput().format.rate * PcmFormat.sample_bytes * CHUNK_MS // 1000)
WHOLE_RUN_SECONDS = 15
UNAVAILABLE = RefusalAnswer(refusal(RefusalCode.UNAVAILABLE))
ANSWERS_THEN_DRAINS = SessionAnswer(
    Say(SpeechStarted(item_id="i", audio_start_ms=0)), Close(DRAIN_CLOSE_CODE)
)


class Tokens:
    """A token source that numbers its calls and holds the calls named in `gated`."""

    def __init__(self, *gated: int) -> None:
        """Hold the calls numbered `gated` until they are released."""
        self.calls = 0
        self._reached = {call: asyncio.Event() for call in gated}
        self._released = {call: asyncio.Event() for call in gated}

    async def __call__(self) -> CallerTokens:
        """The tokens of this call, numbered from 1."""
        self.calls += 1
        call = self.calls
        if call in self._reached:
            self._reached[call].set()
            await self._released[call].wait()
        return CallerTokens(f"workload-{call}", f"person-{call}")

    async def reached(self, call: int) -> None:
        """Wait until the held call `call` has been made."""
        async with asyncio.timeout(WHOLE_RUN_SECONDS):
            await self._reached[call].wait()

    def release(self, call: int) -> None:
        """Let the held call `call` return its tokens."""
        self._released[call].set()


@dataclass(frozen=True)
class HearScenario(SessionScenario):
    """What a reconnect scenario varies; it runs long and hears its opening in 1 s."""

    deadline_seconds: float = WHOLE_RUN_SECONDS
    opening_seconds: float = 1
    before: Callable[[HearingSession], None] = lambda _: None


async def hear(
    origin: str, scenario: HearScenario = HearScenario()
) -> tuple[list[ServerEvent | Reconnected], HearingOutcome | None]:
    session = session_to(origin, scenario)
    async with session:
        scenario.before(session)
        async with asyncio.timeout(WHOLE_RUN_SECONDS):
            events = [event async for event in session.events()]
    return events, session.outcome


def outcome_of(
    *answers: SessionAnswer | RefusalAnswer | BareAnswer,
    scenario: HearScenario = HearScenario(),
) -> HearingOutcome | None:
    async def run() -> HearingOutcome | None:
        with serving(*answers) as fake:
            return (await hear(fake.origin, scenario))[1]

    return asyncio.run(run())


def visits_and_outcome(
    *answers: SessionAnswer | RefusalAnswer | BareAnswer,
    scenario: HearScenario = HearScenario(),
) -> tuple[int, HearingOutcome | None]:
    async def run() -> tuple[int, HearingOutcome | None]:
        with serving(*answers) as fake:
            outcome = (await hear(fake.origin, scenario))[1]
            return len(fake.upgrades), outcome

    return asyncio.run(run())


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
        port = server.sockets[0].getsockname()[1]
        yield f"http://{LOOPBACK}:{port}", arrivals


def skip_ahead(seconds: float) -> None:
    """Let the loop's next pass see its clock `seconds` on, and only that pass.

    Every timer within `seconds` is due in that pass, together with the socket data
    already waiting, which fixes how a bound and an event of one pass interleave.
    """
    loop = asyncio.get_running_loop()
    clock = loop.time
    loop.time = lambda: clock() + seconds
    loop.call_soon(lambda: delattr(loop, "time"))


def jumpable_clock() -> Callable[[float], None]:
    """Make the running loop's clock movable; the returned function moves it on.

    Call it before the session starts: the session reads the clock it finds then.
    """
    loop = asyncio.get_running_loop()
    clock = loop.time
    moved = 0.0

    def jump(seconds: float) -> None:
        nonlocal moved
        moved += seconds

    loop.time = lambda: clock() + moved
    return jump


async def hear_through(session: HearingSession) -> None:
    async with session:
        async with asyncio.timeout(WHOLE_RUN_SECONDS):
            async for _ in session.events():
                pass


async def collected(session: HearingSession) -> list[ServerEvent | Reconnected]:
    return [event async for event in session.events()]


def audio_sent(served: ServedSession) -> list[bytes]:
    """The audio chunks the client sent to `served`, in order."""
    events = (parse_client_event(frame) for frame in served.frames)
    return [
        base64.b64decode(event.audio)
        for event in events
        if isinstance(event, AudioAppend)
    ]


def says(*events: ServerEvent, then_close: int) -> SessionAnswer:
    """Open, say `events`, then close with `then_close`."""
    return SessionAnswer(Say(*events), Close(then_close))


def reads(
    chunks: int,
    *,
    moments: int = 0,
    closes_with: int = 1000,
    says: tuple[ServerEvent, ...] = (),
) -> SessionAnswer:
    """Open, say `says`, take `chunks` chunks and `moments` moments, then close."""
    return SessionAnswer(Say(*says), TakeAudio(chunks, moments), Close(closes_with))
