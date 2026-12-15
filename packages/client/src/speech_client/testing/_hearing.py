"""The Realtime hearing route of the fake: its answers, steps and served sessions."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from websockets.exceptions import ConnectionClosed
from websockets.frames import CloseCode

from speech_client.realtime_wire import (
    AudioAppend,
    ClientEventError,
    DurationUsage,
    SessionCreated,
    SustainFrom,
    TranscriptCompleted,
    TranscriptionSession,
    TranscriptLanguage,
    appended_pcm,
    error_event,
    parse_client_event,
)
from speech_client.testing._speaking import OffWireRequestError, RefusalAnswer
from speech_client.wire import REALTIME_PATH, Language, RefusalCode

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Mapping
    from http import HTTPStatus

    from websockets.asyncio.server import ServerConnection

    from speech_client.realtime_wire import ServerEvent


@dataclass(frozen=True, slots=True)
class BareAnswer:
    """An upgrade answered with `status` and an empty body, as a proxy in front does."""

    status: HTTPStatus


@dataclass(frozen=True, slots=True)
class NoAnswer:
    """An upgrade read and recorded, then the connection closed without a byte.

    A crashed service or a proxy in front does this.
    """


@dataclass(frozen=True, slots=True)
class UpgradeAsked:
    """One upgrade attempt: its headers, names in lower case, and its target."""

    headers: Mapping[str, str]
    target: str


@dataclass(frozen=True, slots=True)
class Open:
    """Say `session.created`."""


@dataclass(frozen=True, slots=True, init=False)
class Say:
    """Say these events, in order."""

    events: tuple[ServerEvent, ...]

    def __init__(self, *events: ServerEvent) -> None:
        """Say `events`."""
        object.__setattr__(self, "events", events)


@dataclass(frozen=True, slots=True, init=False)
class SayText:
    """Say these text frames verbatim, in order, unparsed and unchecked."""

    frames: tuple[str, ...]

    def __init__(self, *frames: str) -> None:
        """Say `frames`."""
        object.__setattr__(self, "frames", frames)


@dataclass(frozen=True, slots=True)
class TakeAudio:
    """Wait until the client sent `chunks` audio chunks and `moments` moments."""

    chunks: int
    moments: int = 0


@dataclass(frozen=True, slots=True)
class Close:
    """Close with the close handshake, `code` and `reason`."""

    code: int = CloseCode.NORMAL_CLOSURE
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Drop:
    """Abort the connection, with no close handshake."""


type Step = Open | Say | SayText | TakeAudio | Close | Drop


@dataclass(frozen=True, slots=True, init=False)
class SessionAnswer:
    """An accepted upgrade: take `session.update`, open, then play `steps`."""

    steps: tuple[Step, ...]
    opens: bool

    def __init__(self, *steps: Step, opens: bool = True) -> None:
        """Play `steps` after the opening; with `opens` false, after the update."""
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "opens", opens)


type UpgradeAnswer = SessionAnswer | RefusalAnswer | BareAnswer | NoAnswer


def transcript_completed(
    text: str,
    *,
    item_id: str,
    language: Language = Language.DE,
    traceparent: str | None = None,
) -> TranscriptCompleted:
    """The completed transcript of `item_id`, one second long, decoded in `language`."""
    return TranscriptCompleted(
        item_id=item_id,
        transcript=text,
        usage=DurationUsage(seconds=1),
        languages=(TranscriptLanguage(code=language),),
        traceparent=traceparent,
    )


class ServedSession:
    """A live view of one accepted upgrade: its text frames and whether it ended."""

    def __init__(self, asked: UpgradeAsked, lock: threading.Lock) -> None:
        """View the session of the upgrade `asked`, guarded by the fake's `lock`."""
        self.asked = asked
        self._lock = lock
        self._frames: list[str] = []
        self._closed = False
        self._loop = asyncio.get_running_loop()
        self._steps: asyncio.Queue[Step] = asyncio.Queue()
        self._connection: ServerConnection | None = None
        self._holding = False

    @property
    def frames(self) -> tuple[str, ...]:
        """The text frames the client sent so far, `session.update` first."""
        with self._lock:
            return tuple(self._frames)

    @property
    def closed(self) -> bool:
        """Whether the connection has ended, whoever ended it."""
        with self._lock:
            return self._closed

    def play(self, *steps: Step) -> None:
        """Play `steps` after the ones already due; the test's thread may call it."""
        for step in steps:
            self._loop.call_soon_threadsafe(self._steps.put_nowait, step)

    def hold_close_reply(self, *, held: bool = True) -> None:
        """Hold the reply to the client's close until called with `held` false.

        The session stops reading, so the client's close frame waits unread and the
        client sees a service slow to answer. Reading stops altogether, so any frame
        the client sends meanwhile is unread and unrecorded until release. The test's
        thread may call it, at any time; the session reads again once released.
        """
        self._loop.call_soon_threadsafe(partial(self._hold, held=held))

    def _hold(self, *, held: bool) -> None:
        self._holding = held
        self._apply_hold()

    def _apply_hold(self) -> None:
        if self._connection is None:
            return
        if self._holding:
            self._connection.transport.pause_reading()
        else:
            self._connection.transport.resume_reading()


class Conversation(ServedSession):
    """A served session and what the fake's loop does for it."""

    def __init__(
        self,
        asked: UpgradeAsked,
        answer: SessionAnswer,
        lock: threading.Lock,
        report: Callable[[Exception], None],
    ) -> None:
        super().__init__(asked, lock)
        self._report = report
        self._changed = asyncio.Condition()
        self._chunks = 0
        self._moments = 0
        for step in (*((Open(),) if answer.opens else ()), *answer.steps):
            self._steps.put_nowait(step)

    async def take_frames(self, connection: ServerConnection) -> None:
        """Record what the client sends until the connection ends."""
        self._connection = connection
        self._apply_hold()
        try:
            with contextlib.suppress(ConnectionClosed):
                while True:
                    await self._take(await connection.recv(), connection)
        finally:
            with self._lock:
                self._closed = True

    async def perform_steps(self, connection: ServerConnection) -> None:
        """Take `session.update`, then play the steps as they come."""
        with contextlib.suppress(ConnectionClosed):
            await self._wait_for(lambda: bool(self._frames))
            while True:
                await self._perform(await self._steps.get(), connection)

    async def _take(self, frame: str | bytes, connection: ServerConnection) -> None:
        event = None
        if isinstance(frame, str):
            with self._lock:
                self._frames.append(frame)
            with contextlib.suppress(ClientEventError):
                event = parse_client_event(frame)
        if event is None:
            message = f"{REALTIME_PATH} frame is no client event"
            # Reported first: the exit may cancel this task during the close.
            self._report(OffWireRequestError(message))
            await connection.close(CloseCode.POLICY_VIOLATION)
        elif isinstance(event, AudioAppend) and appended_pcm(event.audio) is None:
            message = f"{REALTIME_PATH} audio append is no PCM16 in base64"
            self._report(OffWireRequestError(message))
            failure = error_event(RefusalCode.INVALID_REQUEST, "audio", event.event_id)
            await connection.send(failure.model_dump_json())
            await connection.close(CloseCode.NORMAL_CLOSURE)
        else:
            self._chunks += isinstance(event, AudioAppend)
            self._moments += isinstance(event, SustainFrom)
            async with self._changed:
                self._changed.notify_all()

    async def _wait_for(self, holds: Callable[[], bool]) -> None:
        async with self._changed:
            await self._changed.wait_for(holds)

    async def _perform(self, step: Step, connection: ServerConnection) -> None:
        match step:
            case Open():
                created = SessionCreated(
                    session=TranscriptionSession(type="transcription")
                )
                await connection.send(created.model_dump_json())
            case Say(events=events):
                for event in events:
                    await connection.send(event.model_dump_json())
            case SayText(frames=frames):
                for frame in frames:
                    await connection.send(frame)
            case TakeAudio(chunks=chunks, moments=moments):
                await self._wait_for(
                    lambda: self._chunks >= chunks and self._moments >= moments
                )
            case Close(code=code, reason=reason):
                await connection.close(code, reason)
            case _:  # Drop: the last of the steps, so no other case follows
                connection.transport.abort()
