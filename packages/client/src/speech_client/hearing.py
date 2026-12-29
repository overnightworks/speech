"""The live hearing session: `WS /v1/realtime`, bounded in time and memory.

`HearingSession` is an async context manager. It starts opening the connection
on entry, takes every input from its call site, and never logs, and keeps its
socket's logger above debug; no outcome and no repr carries a token or heard text.
It takes the service with its bounds as `HearingBounds` (`origin`,
`deadline_seconds`, `held_limit_bytes`, `opening_seconds`) and what one hearing
opens with as `HearingOpening` (`token_source`, `languages`); a `CallerTokens` is the
tokens a source returns. A defect of the caller raises `ValueError` as the session is
made, before anything is opened or a token asked for: an `origin` that is not
`http://host[:port]`, and a `deadline_seconds` or `opening_seconds` that is not above
0 and at most `threading.TIMEOUT_MAX`.

- The tokens come from a `TokenSource`, an async callable with no arguments that
  returns `CallerTokens` or `None`. The session awaits it before every opening,
  reconnects included, within that opening's bound: the service checks tokens
  only at the upgrade (WIRE-140), so each opening presents the source's current
  ones. `None` ends the session with `NoToken`. An `Exception` the source
  raises ends the session at once, nothing more is opened and `outcome` stays
  `None`; leaving the context raises it. A bound that expires while the source
  runs ends the session as that bound says.
- `traceparent` goes on every upgrade as a header and parents only the service's
  own lines of the session, never a turn: a turn's trace comes back in its
  `transcript.completed`. Without it each opening, reconnects included, carries the
  trace the session was entered in when the host has called `logline.configure`, and
  none otherwise.
- `sound_detection` (default false) asks the service for sounds in the session
  update, so `events()` yields `SoundDetected` with its positions on the hearing's
  audio timeline, as for speech. Without it the session update carries no ask.
- `sustained_speech` (default `None`), a `SustainedSpeech`, asks the service in
  the session update for a `SpeechSustained` once a person's voice has lasted its
  `duration_ms` (the service's default when it names none), so `events()` yields
  it with its `audio_end_ms` on the hearing's audio timeline, after that item's
  `SpeechStarted` and before its `SpeechStopped`. `None` asks nothing and the
  update's bytes carry no ask. The ask needs service release `v2026.11.26.1`: an
  older service refuses the field and the session ends `invalid_request`.
- `sustain_from_now()` names a moment at the audio queued so far and returns its
  position on the hearing's timeline in whole milliseconds, rounded down; it returns
  `None` while no hearing runs and raises `ValueError` without the ask. `events()`
  yields the `SpeechSustainedFrom` of the newest moment only, also across a reconnect:
  a new session gets the newest moment when its position is at or above that session's
  start (WIRE-176 to WIRE-178).
- `send(pcm)` queues PCM16 audio at 24 kHz. Audio queued before a session is
  open, or faster than it is written, is held up to `held_limit_bytes`; one byte
  over ends the session with `OverCap`, at any moment. A chunk leaves the held
  audio when its write begins, and audio is written only after the session's
  `session.created`. `NEEDED_HOLD_BYTES` is the limit that covers the opening
  bound, the write bound and a whole reconnect together. There is no commit: the
  service ends turns itself (WIRE-65), and a commit with no audio is refused
  (WIRE-64).
- `end()` ends the hearing in order without waiting for the close: audio still
  held is dropped, and only what the socket already took may still arrive. The
  outcome is `Closed` unless another end was decided before.
- `events()` yields the typed server events until the session ends, and the
  client-side `Reconnected` between two wire sessions.
- `outcome` is `None` while the session runs and one `HearingOutcome` after
  `events()` ran out, a closed union a caller matches with `assert_never`:
  - `Closed`: the connection ended in order, by the service or by leaving the
    context.
  - `Refused`: the upgrade was answered with an HTTP refusal of the wire, with its
    status, code and param, as for `speak` (`speech_client.outcomes`).
  - `Busy`: the refusal is `busy`, with the wait the service asks for, as for
    `speak`; a `busy` without a whole-second `Retry-After` is `Malformed`.
  - `OverCap`: the held audio would pass `held_limit_bytes`.
  - `Malformed`: a server message is not an event the wire names, the first
    event of a session is not `session.created` (WIRE-68), or the upgrade was
    answered with a redirect or with a body other than the wire's refusal for
    its code, at that code's status: none is followed, so no token travels to
    another origin.
  - `NoToken`: the token source returned `None`.
  - `ReconnectFailed`: the reconnect bound ran out.
  - `Cut`, `PastDeadline` and `Unreachable`, as for `speak`
    (`speech_client.outcomes`); `deadline_seconds` bounds the whole hearing,
    reopenings included. `opening_seconds` (default `OPENING_SECONDS`) bounds each
    opening: the token source, the handshake and the wait for the first event, which
    the service sends first. A service that does not speak by then ends the opening
    with `Unreachable`; a strictly smaller deadline wins.

Each write on an open session is bounded by `WRITE_SECONDS`. A write that does not
finish by then, as when the network dies silently or the service stops reading,
aborts the connection, which the reconnect rule below reads as a cut. Audio that
never fills the socket is not noticed by a write; the socket's keepalive cuts
such a connection.

Once the hearing has had one successful opening, a session that closes with
`DRAIN_CLOSE_CODE` or is cut after its `session.created`, having sent no `error` and no
`failed` item, is reopened at the same origin with the same `session.update`:
`Reconnected` reports why and which stretch of audio went unheard, and the new session's
items start afresh. Any other end, and any end before the first success, ends the
hearing as it did. `RECONNECT_BOUND` bounds the reopening from the end of the open
session; a session that answered resets it. A session answers with an event about the
audio or a transcript after its `session.created`; a repeated `session.created` and
`session.updated` do not. A refusal `unavailable` or `busy` (its `Retry-After` is not
waited for), `Unreachable`, a cut before `session.created`, an expired opening bound and
a session that ended without answering each count as one failed attempt. A session that
ended without answering does not restart the total time, which runs from the end of the
last session that answered, or of the first session when none did, less the time the
sessions since stayed open. No timer of it runs while a session is open, so a reopened
session that stays open, silent or not, runs to the hearing deadline. Any other refusal
or `Malformed` ends the hearing with that outcome.

The positions `events()` yields (`audio_start_ms`, `audio_end_ms`) lie on one
audio timeline across reconnects: the service's position plus the audio of every
chunk whose write began on an earlier session, in whole milliseconds, rounded
down. A chunk whose write began on a session that ended is lost, never written
again, and still counted.

A failure outside these outcomes ends the session at once; `outcome` stays
`None` and leaving the context raises the failure.

A caller reads `events()` while it sends: the session waits for the caller to
take an event before it reads the next one.

Leaving the context ends the hearing as `end()` does, also under cancellation.
In order it closes the connection with the normal code. Every close, also of an
end already decided, is over within the socket's close timeout, at the deadline
or, before the first event, at the opening bound, which then keeps the end's
outcome. Leaving under cancellation, or a cancel while leaving, aborts the
connection at once, without a close handshake.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Self, assert_never

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import (
    ConnectionClosed,
    InvalidMessage,
    InvalidStatus,
)

from speech_client._failures import (
    FAILURES,
    SourceFailedError,
    failure_outcome,
    left_under_cancellation,
    settled,
)
from speech_client._reconnect import (
    Interrupted,
    ReconnectBound,
    ReconnectCause,
    ReconnectFailed,
    Reconnecting,
    answers,
)
from speech_client._traceparent import given_traceparent_headers
from speech_client._transport import checked_origin
from speech_client.moments import MomentLedger
from speech_client.outcomes import (
    Busy,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Refused,
    Unreachable,
    refusal_outcome,
)
from speech_client.realtime_wire import (
    INPUT_BYTES_PER_SECOND,
    AudioCommitted,
    ErrorEvent,
    ItemCreated,
    ServerEventError,
    SessionCreated,
    SessionUpdated,
    SoundDetected,
    SpeechStarted,
    SpeechStopped,
    SpeechSustained,
    SpeechSustainedFrom,
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptFailed,
    audio_append,
    input_milliseconds,
    parse_server_event,
    session_update,
)
from speech_client.wire import (
    REALTIME_INTENT,
    REALTIME_INTENT_PARAM,
    REALTIME_PATH,
    CallerTokens,
    Language,
    token_headers,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from types import TracebackType

    from speech_client.realtime_wire import ServerEvent, SustainedSpeech

__all__ = [
    "NEEDED_HOLD_BYTES",
    "OPENING_SECONDS",
    "RECONNECT_BOUND",
    "WRITE_SECONDS",
    "Busy",
    "CallerTokens",
    "Closed",
    "Cut",
    "HearingBounds",
    "HearingOpening",
    "HearingOutcome",
    "HearingSession",
    "Malformed",
    "NoToken",
    "OverCap",
    "PastDeadline",
    "ReconnectCause",
    "ReconnectFailed",
    "Reconnected",
    "Refused",
    "TokenSource",
    "Unreachable",
    "accept_first_event",
]


@dataclass(frozen=True, slots=True)
class Closed:
    """The connection ended in order."""


@dataclass(frozen=True, slots=True)
class NoToken:
    """The token source returned `None`; nothing more was opened."""


type HearingOutcome = (
    Closed
    | Refused
    | Busy
    | OverCap
    | Malformed
    | NoToken
    | ReconnectFailed
    | PastDeadline
    | Cut
    | Unreachable
)


type TokenSource = Callable[[], Awaitable[CallerTokens | None]]


@dataclass(frozen=True, slots=True)
class Reconnected:
    """A new session replaced one that ended; client side, not a wire event.

    The audio from `unheard_start_ms` to `unheard_end_ms`, on the session's
    audio timeline, may not have been heard: it follows the last turn the old
    session delivered and precedes the new session's first position.
    """

    cause: ReconnectCause
    unheard_start_ms: int
    unheard_end_ms: int


OPENING_SECONDS: Final = 5.0
WRITE_SECONDS: Final = 5.0
RECONNECT_BOUND: Final = ReconnectBound(
    attempts=5, pause_seconds=0.5, within_seconds=10
)
NEEDED_HOLD_BYTES: Final = int(
    (OPENING_SECONDS + WRITE_SECONDS + RECONNECT_BOUND.within_seconds)
    * INPUT_BYTES_PER_SECOND
)


@dataclass(frozen=True, slots=True)
class HearingBounds:
    """The service and what bounds a hearing: where it listens, how long, how much."""

    origin: str
    deadline_seconds: float
    held_limit_bytes: int
    opening_seconds: float = OPENING_SECONDS


@dataclass(frozen=True, slots=True)
class HearingOpening:
    """What one hearing opens with: where its tokens come from and what it hears."""

    token_source: TokenSource
    languages: tuple[Language, ...]


# The socket logs request headers and frame texts at debug; only an app that raises this
# logger on purpose sees them.
_SOCKET_LOGGER = logging.getLogger(f"{__name__}.socket")
_SOCKET_LOGGER.setLevel(logging.WARNING)


class _Connect(connect):
    """A connection that follows no redirect."""

    def process_redirect(self, exc: Exception) -> Exception:
        return exc


@dataclass(slots=True)
class _Wire:
    """One wire session: where its audio starts on the timeline and how it went."""

    offset_ms: int
    last_turn_end_ms: int
    opened: asyncio.Event = field(default_factory=asyncio.Event)
    opened_at: float = 0.0
    close_code: int | None = None
    failed_sent: bool = False
    stopped: dict[str, int] = field(default_factory=dict[str, int])
    ended: HearingOutcome | None = None
    opening: asyncio.Timeout | None = None
    carried: Interrupted | None = None
    answered: bool = False


def _timeout_outcome(ended: HearingOutcome | None) -> HearingOutcome:
    # A bound that cuts the polite close of an end keeps that end.
    return Unreachable() if ended is None else ended


def accept_first_event(first_event: ServerEvent, *, bound_expired: bool) -> None:
    """Accept the first event of an attempt as the opening of its session.

    Raises `ServerEventError` for any first event but `session.created`, and
    `TimeoutError` once the opening bound has expired: that attempt has failed even
    with its `session.created` in hand, since the cancel the bound sent ends it.
    """
    if not isinstance(first_event, SessionCreated):
        raise ServerEventError
    if bound_expired:
        raise TimeoutError


async def _abandoned(opening: asyncio.Task[ClientConnection | NoToken]) -> None:
    # A bound or an end that won the race beats what the token source raised.
    try:
        with contextlib.suppress(SourceFailedError):
            await settled(opening)
    finally:
        if not opening.cancelled() and opening.exception() is None:
            opened = opening.result()
            if isinstance(opened, ClientConnection):
                opened.transport.abort()


async def _send_within_bound(socket: ClientConnection, message: str) -> None:
    async with asyncio.timeout(WRITE_SECONDS):
        await socket.send(message)


def _refusal_outcome(refused: InvalidStatus) -> HearingOutcome:
    answer = refused.response
    return refusal_outcome(answer.status_code, answer.headers, bytes(answer.body))


def _realtime_url(origin: str) -> str:
    """The Realtime transcription WebSocket at an origin already judged."""
    return (
        f"ws{origin.removeprefix('http')}{REALTIME_PATH}"
        f"?{REALTIME_INTENT_PARAM}={REALTIME_INTENT}"
    )


class HearingSession:
    """A live hearing session; see the module for its calls and outcomes."""

    def __init__(
        self,
        service: HearingBounds,
        opening: HearingOpening,
        *,
        traceparent: str | None = None,
        sound_detection: bool = False,
        sustained_speech: SustainedSpeech | None = None,
    ) -> None:
        """Take every input; nothing is opened before `__aenter__`."""
        checked_origin(
            service.origin,
            service.deadline_seconds,
            opening_seconds=service.opening_seconds,
        )
        self._url = _realtime_url(service.origin)
        self._traceparent_headers = given_traceparent_headers(traceparent)
        self._token_source = opening.token_source
        self._update = session_update(
            opening.languages,
            sound_detection=sound_detection,
            sustained_speech=sustained_speech,
        )
        self._deadline_seconds = service.deadline_seconds
        self._opening_seconds = service.opening_seconds
        self._held_limit_bytes = service.held_limit_bytes
        self._reconnecting = Reconnecting(RECONNECT_BOUND, service.opening_seconds)
        self._held: deque[bytes] = deque()
        self._held_bytes = 0
        self._held_changed = asyncio.Event()
        self._written_bytes = 0
        self._sustained_asked = sustained_speech is not None
        self._moments = MomentLedger()
        self._wire: _Wire | None = None
        self._end: asyncio.Future[HearingOutcome] | None = None
        self._received: asyncio.Queue[ServerEvent | Reconnected | None] = asyncio.Queue(
            maxsize=1
        )
        self._runner: asyncio.Task[None] | None = None
        self._outcome: HearingOutcome | None = None

    @property
    def outcome(self) -> HearingOutcome | None:
        """How the session ended, `None` while it runs."""
        return self._outcome

    async def __aenter__(self) -> Self:
        """Start opening the connection."""
        self._end = asyncio.get_running_loop().create_future()
        # Eager, so a cancel cannot end the runner before its first await.
        self._runner = asyncio.create_task(self._run(self._end), eager_start=True)
        return self

    async def __aexit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the connection and wait until the session is gone."""
        runner, _ = self._entered()
        self.end()
        if left_under_cancellation(exception):
            runner.cancel()
        # A cancel landing while the runner runs is passed to it and raised here; after
        # it, asyncio raises it here or at the next await. Nothing absorbs it.
        await runner

    def _entered(self) -> tuple[asyncio.Task[None], asyncio.Future[HearingOutcome]]:
        if self._runner is None or self._end is None:
            message = "the session is used outside `async with`"
            raise RuntimeError(message)
        return self._runner, self._end

    def end(self) -> None:
        """End the hearing in order, without waiting for the close; see the module."""
        _, end = self._entered()
        self._held.clear()
        self._held_bytes = 0
        if not end.done():
            end.set_result(Closed())

    def send(self, pcm: bytes) -> None:
        """Queue PCM16 audio; past the held limit the session ends with `OverCap`."""
        _, end = self._entered()
        if end.done():
            return
        if self._held_bytes + len(pcm) > self._held_limit_bytes:
            end.set_result(OverCap())
            return
        self._held.append(pcm)
        self._held_bytes += len(pcm)
        self._held_changed.set()

    def sustain_from_now(self) -> int | None:
        """Name a moment at the audio queued so far and return its position in ms."""
        if not self._sustained_asked:
            message = "sustain_from_now needs a session that asked for sustained speech"
            raise ValueError(message)
        if self._end is None or self._end.done() or self.outcome is not None:
            return None
        queued = self._written_bytes + self._held_bytes
        position = input_milliseconds(queued)
        self._moments.name(queued, position)
        self._held_changed.set()
        return position

    async def events(self) -> AsyncGenerator[ServerEvent | Reconnected]:
        """The server events, in order, until the session ends."""
        while True:
            if (
                self._runner is not None
                and self._runner.done()
                and self._received.empty()
            ):
                return
            event = await self._received.get()
            if event is None:
                return
            yield event

    async def _run(self, end: asyncio.Future[HearingOutcome]) -> None:
        source_failure: Exception | None = None
        try:
            self._outcome = await self._hear(end)
        except asyncio.CancelledError:
            self._outcome = Closed()
            raise
        except SourceFailedError as failed:
            source_failure = failed.original
        finally:
            # Wakes a caller waiting in `events()`; when an event is still queued,
            # that caller sees the session ended after taking it.
            with contextlib.suppress(asyncio.QueueFull):
                self._received.put_nowait(None)
        if source_failure is not None:
            raise source_failure

    async def _hear(self, end: asyncio.Future[HearingOutcome]) -> HearingOutcome:
        started = asyncio.get_running_loop().time()
        deadline_at = started + self._deadline_seconds
        try:
            async with asyncio.timeout_at(deadline_at):
                return await self._reopening(end, started)
        except TimeoutError:
            return self._past_deadline(deadline_at)

    def _past_deadline(self, deadline_at: float) -> HearingOutcome:
        now = asyncio.get_running_loop().time()
        return self._reconnecting.past_deadline(deadline_at, now, self._wire)

    async def _reopening(
        self, end: asyncio.Future[HearingOutcome], started: float
    ) -> HearingOutcome:
        """Run one wire session after another until the hearing ends."""
        clock = asyncio.get_running_loop().time
        attempt_started = started
        while True:
            if end.done():
                return end.result()
            opening_at = self._reconnecting.opening_at(attempt_started)
            if opening_at is None:
                return ReconnectFailed()
            self._moments.new_wire()
            wire = self._wire = _Wire(
                offset_ms=input_milliseconds(self._written_bytes),
                last_turn_end_ms=input_milliseconds(self._written_bytes),
            )
            outcome = await self._wire_session(wire, end, opening_at)
            self._wire = None
            ended = self._reconnecting.ended_by(outcome, wire, clock())
            if ended is not None:
                return ended
            pause = self._reconnecting.pause_seconds(clock())
            if pause is not None:
                await asyncio.wait({end}, timeout=pause)
            attempt_started = clock()

    async def _wire_session(
        self, wire: _Wire, end: asyncio.Future[HearingOutcome], opening_at: float
    ) -> HearingOutcome:
        opening = wire.opening = asyncio.timeout_at(opening_at)
        try:
            async with opening:
                return await self._opened_session(wire, end, opening)
        except TimeoutError:
            return _timeout_outcome(wire.ended)
        except InvalidStatus as refused:
            return _refusal_outcome(refused)
        except InvalidMessage as unparsed:
            return Cut() if isinstance(unparsed.__cause__, EOFError) else Malformed()
        except FAILURES as failure:
            return failure_outcome(failure)

    async def _opened_session(
        self, wire: _Wire, end: asyncio.Future[HearingOutcome], opening: asyncio.Timeout
    ) -> HearingOutcome:
        socket = await self._open(end)
        if socket is None:
            return end.result()
        if isinstance(socket, NoToken):
            return socket
        try:
            await socket.send(self._update)
            wire.ended = await self._converse(socket, end, opening, wire)
            # websockets' close waits for a paused transport before its own
            # close timeout starts to count.
            async with asyncio.timeout(socket.close_timeout):
                await socket.close()
            return wire.ended
        finally:
            # websockets aborts only on its close timeout, not on a cancelled
            # close; aborting after a completed close is a no-op.
            socket.transport.abort()

    async def _open(
        self, end: asyncio.Future[HearingOutcome]
    ) -> ClientConnection | NoToken | None:
        opening = asyncio.create_task(self._connect())
        try:
            await asyncio.wait({opening, end}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            await _abandoned(opening)
            raise
        if opening.done():
            return opening.result()
        await _abandoned(opening)
        return None

    async def _connect(self) -> ClientConnection | NoToken:
        try:
            tokens = await self._token_source()
        except Exception as failure:
            raise SourceFailedError(failure) from failure
        if tokens is None:
            return NoToken()
        return await _Connect(
            self._url,
            additional_headers={
                **token_headers(tokens),
                **self._traceparent_headers,
            },
            open_timeout=None,
            logger=_SOCKET_LOGGER,
            # The upgrade carries both tokens, which a proxy from the
            # environment would read.
            proxy=None,
        )

    async def _converse(
        self,
        socket: ClientConnection,
        end: asyncio.Future[HearingOutcome],
        opening: asyncio.Timeout,
        wire: _Wire,
    ) -> HearingOutcome:
        reader = asyncio.create_task(self._read(socket, opening, wire))
        writer = asyncio.create_task(self._write(socket, wire))
        pending = {reader, writer, end}
        try:
            while reader in pending and end in pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                if writer in done and writer.exception() is not None:
                    break
        finally:
            await settled(reader, writer)
        for child in (reader, writer):
            if not child.cancelled() and (failure := child.exception()) is not None:
                if isinstance(failure, ConnectionClosed):
                    wire.close_code = socket.close_code
                return failure_outcome(failure)
        return end.result() if reader.cancelled() else Closed()

    async def _read(
        self, socket: ClientConnection, opening: asyncio.Timeout, wire: _Wire
    ) -> None:
        async for message in socket:
            if not isinstance(message, str):
                raise ServerEventError
            event = parse_server_event(message)
            if wire.opened.is_set():
                wire.answered = wire.answered or answers(event)
            else:
                accept_first_event(event, bound_expired=opening.expired())
                # The first event proves the session is open, before a slow caller
                # can hold the queue.
                opening.reschedule(None)
                wire.opened_at = asyncio.get_running_loop().time()
                wire.opened.set()
                await self._announce_reconnect(wire)
            if (moved := self._on_timeline(event, wire)) is not None:
                await self._received.put(moved)

    async def _announce_reconnect(self, wire: _Wire) -> None:
        interrupted = self._reconnecting.take_interrupted()
        if interrupted is not None:
            wire.carried = interrupted
            await self._received.put(
                Reconnected(
                    interrupted.cause, interrupted.unheard_start_ms, wire.offset_ms
                )
            )

    def _on_timeline(self, event: ServerEvent, wire: _Wire) -> ServerEvent | None:
        """Put the service's positions on the hearing's audio timeline.

        `None` drops an event of a moment that is not the newest.
        """
        match event:
            case SpeechSustainedFrom():
                return self._moments.on_timeline(event, wire.offset_ms)
            case SpeechStarted():
                return event.model_copy(
                    update={"audio_start_ms": event.audio_start_ms + wire.offset_ms}
                )
            case SpeechSustained():
                return event.model_copy(
                    update={"audio_end_ms": event.audio_end_ms + wire.offset_ms}
                )
            case SoundDetected():
                return event.model_copy(
                    update={
                        "audio_start_ms": event.audio_start_ms + wire.offset_ms,
                        "audio_end_ms": event.audio_end_ms + wire.offset_ms,
                    }
                )
            case SpeechStopped():
                moved = event.audio_end_ms + wire.offset_ms
                wire.stopped[event.item_id] = moved
                event = event.model_copy(update={"audio_end_ms": moved})
            case TranscriptCompleted():
                if event.item_id in wire.stopped:
                    wire.last_turn_end_ms = wire.stopped.pop(event.item_id)
            case TranscriptFailed() | ErrorEvent():
                wire.failed_sent = True
            case (
                SessionCreated()
                | SessionUpdated()
                | TranscriptDelta()
                | AudioCommitted()
                | ItemCreated()
            ):
                return event
            case _:
                assert_never(event)
        return event

    async def _write(self, socket: ClientConnection, wire: _Wire) -> None:
        # The reader tells how the connection ended.
        with contextlib.suppress(ConnectionClosed):
            await wire.opened.wait()
            try:
                while True:
                    moment = self._moments.take_due(self._written_bytes, wire.offset_ms)
                    if moment is not None:
                        await _send_within_bound(socket, moment)
                    elif self._held:
                        pcm = self._held.popleft()
                        self._held_bytes -= len(pcm)
                        self._written_bytes += len(pcm)
                        await _send_within_bound(socket, audio_append(pcm))
                    else:
                        self._held_changed.clear()
                        await self._held_changed.wait()
            except TimeoutError:
                # Releases every wait on the transport, a keepalive ping's too,
                # which close() alone would not.
                socket.transport.abort()
