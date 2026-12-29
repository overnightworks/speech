"""The relay of a browser's live audio to the service, for an app's server.

`relay` forwards the binary frames of a browser socket to a `HearingSession`, or
any other `RelayedSession`, and hands the session's typed events to the app,
never to the browser. The tokens stay in the session on the app's server; the
relay forwards the browser no token and no event, only the close code that names
how the hop ended. What the app's
route writes on its own browser socket is the app's. The app keeps the route,
admission (accepting the socket included), its switches, the token choice and
when a hearing ends: it sets `app_ended` to end it.

Frames from the browser are untrusted. A binary frame is forwarded unread; the
session holds it up to its own byte limit. A frame over `HOP_FRAME_BYTES` (a
text measured as UTF-8 bytes) ends the hop with its named close code, and so does
a text frame when the app passes no `on_text`. With `on_text`, each text frame
reaches it unread, in order with the audio frames; the relay interprets no text,
and the app validates it. `on_text` is a plain function: an `async def` returns a
coroutine the relay never awaits, so its text is lost. Nothing here
measures loudness or detects speech: everything is streamed, and the service's
own detector decides what speech is.

A browser sends 100 ms of audio a frame: `HOP_FRAME_SAMPLES` samples of the
wire's `PcmFormat`, `HOP_FRAME_BYTES` bytes; the last frame of a hop may be
shorter.

`relay` returns one `RelayOutcome`, a closed union a caller matches with
`assert_never`: the session's own `HearingOutcome`, or a hop end (`BrowserLeft`,
`AppEnded`, `RuleBroken`). Unless the browser left, the relay closes the browser
socket with the `HopClose` of that end: `NoToken` closes it as in order and
`ReconnectFailed` as `SERVICE_FAILED`. The session's `Reconnected` reaches
`on_event` like an event, and an exception of the session's token source is
raised from `relay` with the browser socket left to the app. `app_ended` ends
the browser hop at once, and the end is hard: a frame the relay receives, or an
event the session yields, after `app_ended` is set, also when it was set before
the call, reaches neither the session nor `on_event`, and the hop returns
`AppEnded`. A browser that disconnects in the same pass still ends the hop as
`BrowserLeft`. An `on_event` call already running when the end is set is
cancelled.
However the hop ends, a cancel of `relay` included, the relay ends the session
before it waits for the app's `on_event` or for the browser's close: once the hop
has ended no held audio is written, only what the socket already took may still
arrive.
`relay` itself returns when the session has closed: within the socket's close
timeout, or at the session's deadline if that ends sooner. A cancel of `relay`,
a caller's timeout included, does not wait for that close, whenever it lands, and
leaves no task behind: a service socket still open once a running `on_event` call
has returned is aborted, without a close handshake.
`relay` enters and leaves `session` itself: pass it unentered. A failure of
`on_event` or of `on_text` is raised, and no task the relay started outlives it;
the browser socket is then left to the app, as for the token source's. A text
received after `app_ended` reaches no `on_text`. The relay logs nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Final, Protocol, assert_never

from speech_client.hearing import (
    Closed,
    HearingOutcome,
    NoToken,
    Reconnected,
    ReconnectFailed,
)
from speech_client.outcomes import (
    Busy,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Refused,
    Unreachable,
)
from speech_client.realtime_wire import PcmFormat, SessionInput

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
    from types import TracebackType

    from speech_client.realtime_wire import ServerEvent


HOP_FRAME_SAMPLES: Final = SessionInput().format.rate // 10
HOP_FRAME_BYTES: Final = HOP_FRAME_SAMPLES * PcmFormat.sample_bytes * PcmFormat.channels


class HopClose(IntEnum):
    """The close code of the hop's browser socket, one per way the hop ends.

    A code of the hop's own is 4000 plus the HTTP status nearest its meaning.
    """

    NORMAL = 1000
    TEXT_FRAME = 4400  # Bad Request
    FRAME_TOO_LARGE = 4413  # Content Too Large
    OVER_CAP = 4507  # Insufficient Storage
    BUSY = 4429  # Too Many Requests
    PAST_DEADLINE = 4504  # Gateway Timeout
    SERVICE_FAILED = 4502  # Bad Gateway


class BrowserSocket(Protocol):
    """What the relay calls on the browser's socket; FastAPI's WebSocket fits."""

    async def receive(self) -> Mapping[str, object]:
        """The next ASGI message of the socket."""
        ...

    async def close(self, code: int) -> None:
        """Close the socket with `code`."""
        ...


class RelayedSession(Protocol):
    """What the relay calls on the hearing session; `HearingSession` fits."""

    @property
    def outcome(self) -> HearingOutcome | None:
        """How the session ended, once its events have."""
        ...

    async def __aenter__(self) -> object:
        """Start the session."""
        ...

    async def __aexit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> None:
        """End the session."""
        ...

    def send(self, pcm: bytes) -> None:
        """Queue PCM16 audio."""
        ...

    def end(self) -> None:
        """End the hearing in order, without waiting for the close."""
        ...

    def events(self) -> AsyncGenerator[ServerEvent | Reconnected]:
        """The server events, in order, until the session ends."""
        ...


@dataclass(frozen=True, slots=True)
class BrowserLeft:
    """The browser disconnected."""


@dataclass(frozen=True, slots=True)
class AppEnded:
    """The app set its end signal."""


@dataclass(frozen=True, slots=True)
class RuleBroken:
    """A frame broke the hop's rules; `close` names which rule."""

    close: HopClose


type RelayOutcome = HearingOutcome | BrowserLeft | AppEnded | RuleBroken


def _close_for(outcome: RelayOutcome) -> HopClose | None:
    match outcome:
        case BrowserLeft():
            close = None
        case Closed() | NoToken() | AppEnded():
            close = HopClose.NORMAL
        case RuleBroken(broken):
            close = broken
        case OverCap():
            close = HopClose.OVER_CAP
        case Busy():
            close = HopClose.BUSY
        case PastDeadline():
            close = HopClose.PAST_DEADLINE
        case Refused() | Malformed() | Cut() | Unreachable() | ReconnectFailed():
            close = HopClose.SERVICE_FAILED
        case _:
            assert_never(outcome)
    return close


def _pass_on(
    message: Mapping[str, object],
    session: RelayedSession,
    on_text: Callable[[str], None] | None,
) -> RuleBroken | None:
    """Pass the browser's frame on, or return the rule it breaks."""
    frame = message.get("bytes")
    text = message.get("text")
    if isinstance(frame, bytes):
        if len(frame) > HOP_FRAME_BYTES:
            return RuleBroken(HopClose.FRAME_TOO_LARGE)
        session.send(frame)
    elif on_text is not None and isinstance(text, str):
        if len(text.encode()) > HOP_FRAME_BYTES:
            return RuleBroken(HopClose.FRAME_TOO_LARGE)
        on_text(text)
    else:
        return RuleBroken(HopClose.TEXT_FRAME)
    return None


async def _forward(
    browser: BrowserSocket,
    session: RelayedSession,
    app_ended: asyncio.Event,
    on_text: Callable[[str], None] | None,
) -> RelayOutcome:
    while True:
        message = await browser.receive()
        if message["type"] == "websocket.disconnect":
            return BrowserLeft()
        if app_ended.is_set():
            return AppEnded()
        broken = _pass_on(message, session, on_text)
        if broken is not None:
            return broken


async def _deliver(
    session: RelayedSession,
    on_event: Callable[[ServerEvent | Reconnected], Awaitable[None]],
    app_ended: asyncio.Event,
) -> RelayOutcome:
    async with contextlib.aclosing(session.events()) as events:
        async for event in events:
            if app_ended.is_set():
                return AppEnded()
            await on_event(event)
    # After an unexpected failure the outcome stays `None`; leaving the session
    # then raises that failure in place of this error.
    if session.outcome is None:
        message = "the events ran out without an outcome"
        raise RuntimeError(message)
    return session.outcome


async def _signalled(app_ended: asyncio.Event) -> RelayOutcome:
    await app_ended.wait()
    return AppEnded()


async def relay(
    browser: BrowserSocket,
    session: RelayedSession,
    *,
    app_ended: asyncio.Event,
    on_event: Callable[[ServerEvent | Reconnected], Awaitable[None]],
    on_text: Callable[[str], None] | None = None,
) -> RelayOutcome:
    """Relay `browser` to `session` until the first end; see the module."""
    async with session:
        ends = [
            asyncio.create_task(_forward(browser, session, app_ended, on_text)),
            asyncio.create_task(_deliver(session, on_event, app_ended)),
            asyncio.create_task(_signalled(app_ended)),
        ]
        try:
            await asyncio.wait(ends, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # Before any wait, so nothing held is written while the hop winds up.
            session.end()
            for end in ends:
                end.cancel()
            await asyncio.gather(*ends, return_exceptions=True)
        # `result` raises a failure of the app's event handling.
        outcome, *_ = (end.result() for end in ends if not end.cancelled())
        code = _close_for(outcome)
        if code is not None:
            await browser.close(code)
    return outcome
