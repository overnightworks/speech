"""A loopback fake of the speech service, for an app's tests of its calls.

`FakeSpeechService` is a context manager. On entry it serves one origin on
127.0.0.1, on a thread and event loop of its own, for the speak, health and
Realtime hearing routes. `answer_health`, `answer_speech` and `answer_upgrades`
queue the answers still to come: each request takes the next, and the last
answers every request after it. `health_requests`, `speech_requests` and
`upgrades` hold what was asked, each speak parsed as the wire's `SpeechRequest`;
`sessions` holds the accepted upgrades. Every answer is built from the client's
own owners (`wav_head`, `wire`, `realtime_wire`), so the fake follows the wire
where it moves. The module imports no test framework, keeps no module-level
state and listens only on 127.0.0.1.

A `SessionAnswer` takes the client's `session.update`, says `session.created`
unless told not to, then plays its steps and those `ServedSession.play` adds; a
refused upgrade is only an `UpgradeAsked`. `wait_until` is the one bounded wait.
The front of the origin relays an upgrade to an internal `websockets` server on
the same loop and passes the bytes both ways. That server's logger is the
module's own `speech_client.testing.socket`, set above `CRITICAL`; no global
logger is touched.

Lifecycle and failures:

- A request is recorded before the first byte of its answer is written. Records
  are snapshots.
- A request the wire does not allow (an unknown method or path, a speech body
  that is no `SpeechRequest`, a `Content-Length` that is no whole number, a head
  over 64 KiB) is answered `400` with an empty body; a frame that is no client
  event closes its session with 1008. The exit raises each as an
  `OffWireRequestError`, never naming a header value or body text.
- A Realtime request that is no upgrade the internal `websockets` server accepts
  is answered, or closed, by that server with its own refusal; it stays
  recorded as an `UpgradeAsked` and in `sessions` as an unclosed session, and is
  raised at the exit as an `OffWireRequestError` too.
- The exit stops the fake first, then raises every defect it took as one
  `ExceptionGroup`; a test body's own error is chained as its context.
- The stop cancels the connections and steps still running, aborts the open
  connections without waiting for a peer, closes the servers and joins the
  thread, each step within five seconds: a stuck loop raises `TimeoutError`.
- A fake can be entered again after its exit; each entry serves a new origin,
  while the records and the queued answers carry over from one entry to the next.
- A client that leaves mid-request, mid-answer or mid-session is no defect. Any
  other error on the fake's thread stays on its task and reaches the exit.

The HTTP is hand-written HTTP/1.1 over asyncio streams, one request per
connection. `http.server` is rejected because it cannot share one origin with a
WebSocket upgrade, and FastAPI or uvicorn because they would be a new dependency
of the published client.

Not served: answers the wire does not allow (each app keeps a raw listener for
them). An `opus` request is answered with the parts verbatim under `audio/ogg`:
the fake builds no Ogg, so a test that asks for `opus` queues its own Ogg Opus
parts, which carry the mark.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Self
from urllib.parse import urlsplit, urlunsplit

from pydantic import ValidationError
from websockets.asyncio.server import serve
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
    parse_client_event,
)
from speech_client.wav_head import wav_header
from speech_client.wire import (
    CONTENT_TYPE_HEADER,
    HEALTH_PATH,
    JSON_MEDIA_TYPE,
    REALTIME_PATH,
    RETRY_AFTER_HEADER,
    SPEECH_PATH,
    VOICES,
    AudioEventType,
    CatalogueVoice,
    Health,
    HearingHealth,
    Language,
    Refusal,
    SentenceMarks,
    SpeakingHealth,
    SpeechRequest,
    StreamFormat,
    VoiceHealth,
    VoiceId,
    audio_delta_event,
    audio_event,
    marks_event,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping

    from pydantic_core import ErrorDetails
    from websockets.asyncio.server import ServerConnection

    from speech_client.realtime_wire import ServerEvent

SAMPLE_RATE: Final = 22_050
WAIT_SECONDS: Final = 5.0
WAIT_POLL_SECONDS: Final = 0.01
_LOOPBACK: Final = "127.0.0.1"
_STOP_SECONDS: Final = 5.0
_CLOSE_SECONDS: Final = 0.2
_BUFFER_BYTES: Final = 64 * 1024
_SOCKET_LOGGER: Final = logging.getLogger(f"{__name__}.socket")
_SOCKET_LOGGER.setLevel(logging.CRITICAL + 1)
_HEARING_MODEL: Final = "whisper"
_FOUR_SAMPLES: Final = b"\x01\x00" * 4
_LAST_CHUNK: Final = b"0\r\n\r\n"


class OffWireRequestError(Exception):
    """One request the wire does not allow; the exit raises them as one group."""


@dataclass(frozen=True, slots=True)
class HealthAsked:
    """One health read: its headers, names in lower case."""

    headers: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class SpeechAsked:
    """One speak: its headers, names in lower case, and its parsed body."""

    headers: Mapping[str, str]
    request: SpeechRequest


@dataclass(frozen=True, slots=True)
class AudioAnswer:
    """A chunked 200 of `parts`, sent verbatim, one chunk or event per part.

    A raw request is answered under its `response_format`'s media type. An
    `sse` request is answered with one audio event per part, one marks event of
    `marks`, then `done`. `cut` ends the answer without its end: no `done` and
    no last chunk. The default parts are a WAV, right only for `wav`.
    """

    parts: tuple[bytes, ...] = (wav_header(SAMPLE_RATE), _FOUR_SAMPLES)
    marks: SentenceMarks = field(default_factory=SentenceMarks)
    cut: bool = False


@dataclass(frozen=True, slots=True)
class RefusalAnswer:
    """The wire's refusal, with its status and, when given, `Retry-After`."""

    refusal: Refusal
    retry_after_seconds: int | None = None


@dataclass(frozen=True, slots=True)
class BareAnswer:
    """An upgrade answered with `status` and an empty body, as a proxy in front does."""

    status: HTTPStatus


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


type Step = Open | Say | TakeAudio | Close | Drop


@dataclass(frozen=True, slots=True, init=False)
class SessionAnswer:
    """An accepted upgrade: take `session.update`, open, then play `steps`."""

    steps: tuple[Step, ...]
    opens: bool

    def __init__(self, *steps: Step, opens: bool = True) -> None:
        """Play `steps` after the opening; with `opens` false, after the update."""
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "opens", opens)


type _Sender = Callable[[asyncio.StreamWriter], Awaitable[None]]


def wait_until(
    condition: Callable[[], object], *, timeout_seconds: float = WAIT_SECONDS
) -> None:
    """Wait until `condition()` holds, else raise `TimeoutError` naming the bound."""
    deadline = time.monotonic() + timeout_seconds
    while not condition():
        if time.monotonic() >= deadline:
            message = f"the condition did not hold within {timeout_seconds} seconds"
            raise TimeoutError(message)
        time.sleep(WAIT_POLL_SECONDS)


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


def _voice_health(
    voice: VoiceId, *, ready: bool, sample_rate: int
) -> tuple[str, VoiceHealth]:
    catalogue: CatalogueVoice = VOICES[voice]
    return voice.value, VoiceHealth(
        model=catalogue.model,
        name=catalogue.name,
        languages=catalogue.languages,
        takes_instructions=catalogue.takes_instructions,
        ready=ready,
        sample_rate=sample_rate,
    )


def health_offering(
    ready: Iterable[VoiceId],
    *,
    unready: Iterable[VoiceId] = (),
    sample_rate: int = SAMPLE_RATE,
) -> Health:
    """The health of a service that offers `ready` voices and `unready` ones."""
    offered = {**dict.fromkeys(ready, True), **dict.fromkeys(unready, False)}
    return Health(
        speaking=SpeakingHealth(
            ready=True,
            voices=dict(
                _voice_health(voice, ready=is_ready, sample_rate=sample_rate)
                for voice, is_ready in offered.items()
            ),
        ),
        hearing=HearingHealth(model=_HEARING_MODEL, ready=True),
        card_memory_mb=0,
    )


@dataclass(frozen=True, slots=True)
class _Request:
    method: str
    path: str
    headers: Mapping[str, str]
    body: bytes
    head: bytes


async def _read_request(reader: asyncio.StreamReader) -> _Request:
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except asyncio.LimitOverrunError:
        message = f"a request head over {_BUFFER_BYTES} bytes"
        raise OffWireRequestError(message) from None
    text = head.decode("latin-1")
    request_line, *header_lines = text.removesuffix("\r\n\r\n").split("\r\n")
    method, _, target = request_line.partition(" ")
    path, _, _version = target.partition(" ")
    headers = {
        name.lower(): value.strip()
        for name, _, value in (line.partition(":") for line in header_lines)
    }
    length = headers.get("content-length", "0")
    if not (length.isascii() and length.isdigit()):
        message = "a Content-Length that is no whole number"
        raise OffWireRequestError(message)
    body = await reader.readexactly(int(length))
    return _Request(method, path, MappingProxyType(headers), body, head)


def _fault(problem: ErrorDetails) -> str:
    """The field at fault and its error type; an undeclared key stays unnamed."""
    location = problem["loc"]
    if problem["type"] == "extra_forbidden":
        location = location[:-1]
    return f"{'.'.join(map(str, location))} {problem['type']}"


def _speech_request(body: bytes) -> SpeechRequest:
    try:
        return SpeechRequest.model_validate_json(body)
    except ValidationError as error:
        fields = "; ".join(map(_fault, error.errors()))
        message = f"POST {SPEECH_PATH} body: {fields}"
        raise OffWireRequestError(message) from None


def _head(status: HTTPStatus, *headers: tuple[str, str]) -> bytes:
    lines = [
        f"HTTP/1.1 {status.value} {status.phrase}",
        *(f"{name}: {value}" for name, value in headers),
        "Connection: close",
        "",
        "",
    ]
    return "\r\n".join(lines).encode("latin-1")


async def _send_whole(
    writer: asyncio.StreamWriter,
    status: HTTPStatus,
    body: bytes,
    *headers: tuple[str, str],
) -> None:
    writer.write(_head(status, ("Content-Length", str(len(body))), *headers) + body)
    await writer.drain()


async def _send_health(health: Health, writer: asyncio.StreamWriter) -> None:
    await _send_whole(
        writer,
        HTTPStatus.OK,
        health.model_dump_json().encode(),
        (CONTENT_TYPE_HEADER, JSON_MEDIA_TYPE),
    )


async def _send_refusal(answer: RefusalAnswer, writer: asyncio.StreamWriter) -> None:
    retry_after = (
        ()
        if answer.retry_after_seconds is None
        else ((RETRY_AFTER_HEADER, str(answer.retry_after_seconds)),)
    )
    await _send_whole(
        writer,
        answer.refusal.status,
        answer.refusal.model_dump_json().encode(),
        (CONTENT_TYPE_HEADER, JSON_MEDIA_TYPE),
        *retry_after,
    )


async def _send_bare(answer: BareAnswer, writer: asyncio.StreamWriter) -> None:
    await _send_whole(writer, answer.status, b"")


def _pieces(answer: AudioAnswer, speech: SpeechRequest) -> tuple[bytes, ...]:
    if speech.stream_format is StreamFormat.AUDIO:
        return answer.parts
    events = (
        *(audio_delta_event(part) for part in answer.parts),
        marks_event(answer.marks),
    )
    return events if answer.cut else (*events, audio_event(AudioEventType.DONE))


async def _send_audio(
    answer: AudioAnswer, speech: SpeechRequest, writer: asyncio.StreamWriter
) -> None:
    writer.write(
        _head(
            HTTPStatus.OK,
            (CONTENT_TYPE_HEADER, speech.media_type),
            ("Transfer-Encoding", "chunked"),
        )
    )
    for piece in _pieces(answer, speech):
        writer.write(b"%x\r\n%b\r\n" % (len(piece), piece))
        await writer.drain()
    if not answer.cut:
        writer.write(_LAST_CHUNK)
        await writer.drain()


def _take[Answer](answers: deque[Answer]) -> Answer:
    """The next answer; the last one stays and answers every request after it."""
    return answers.popleft() if len(answers) > 1 else answers[0]


async def _let_accepts_settle() -> None:
    """Let a connection accepted a moment ago attach; a closed server leaks it."""
    for _ in range(2):
        await asyncio.sleep(0)


async def _pipe(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
    """Pass the bytes of `source` to `sink`, then close `sink`."""
    try:
        with contextlib.suppress(ConnectionError):
            while data := await source.read(_BUFFER_BYTES):
                sink.write(data)
                await sink.drain()
    finally:
        sink.close()


class ServedSession:
    """One accepted upgrade, as a live view: what the client sent, and whether it left.

    `frames` are the text frames the client sent, `session.update` first.
    """

    def __init__(self, asked: UpgradeAsked, lock: threading.Lock) -> None:
        """View the session of the upgrade `asked`, guarded by the fake's `lock`."""
        self.asked = asked
        self._lock = lock
        self._frames: list[str] = []
        self._closed = False
        self._loop = asyncio.get_running_loop()
        self._steps: asyncio.Queue[Step] = asyncio.Queue()

    @property
    def frames(self) -> tuple[str, ...]:
        """The text frames taken so far."""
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


class _Conversation(ServedSession):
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
        try:
            with contextlib.suppress(ConnectionClosed):
                while True:
                    await self._take(await connection.recv(decode=True), connection)
        finally:
            with self._lock:
                self._closed = True

    async def perform_steps(self, connection: ServerConnection) -> None:
        """Take `session.update`, then play the steps as they come."""
        with contextlib.suppress(ConnectionClosed):
            await self._wait_for(lambda: bool(self._frames))
            while True:
                await self._perform(await self._steps.get(), connection)

    async def _take(self, frame: str, connection: ServerConnection) -> None:
        with self._lock:
            self._frames.append(frame)
        try:
            event = parse_client_event(frame)
        except ClientEventError as error:
            message = (
                f"{REALTIME_PATH} frame is no client event, at fault: {error.param}"
            )
            # Reported first: the exit may cancel this task during the close.
            self._report(OffWireRequestError(message))
            await connection.close(CloseCode.POLICY_VIOLATION)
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
            case TakeAudio(chunks=chunks, moments=moments):
                await self._wait_for(
                    lambda: self._chunks >= chunks and self._moments >= moments
                )
            case Close(code=code, reason=reason):
                await connection.close(code, reason)
            case _:  # Drop: the last of the steps, so no other case follows
                connection.transport.abort()


class FakeSpeechService:
    """The speech service on a loopback origin, for as long as the context holds."""

    origin: str

    def __init__(self) -> None:
        """Offer every voice of the catalogue as ready and answer a WAV."""
        self._lock = threading.Lock()
        self._health_answers = deque([health_offering(VOICES)])
        self._speech_answers: deque[AudioAnswer | RefusalAnswer] = deque(
            [AudioAnswer()]
        )
        self._upgrade_answers: deque[SessionAnswer | RefusalAnswer | BareAnswer] = (
            deque([SessionAnswer()])
        )
        self._health_requests: list[HealthAsked] = []
        self._speech_requests: list[SpeechAsked] = []
        self._upgrades: list[UpgradeAsked] = []
        self._sessions: list[_Conversation] = []
        self._relayed: dict[int, _Conversation] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._failures: list[Exception] = []

    def answer_health(self, first: Health, *rest: Health) -> None:
        """Answer the health reads still to come with these, in order."""
        with self._lock:
            self._health_answers = deque([first, *rest])

    def answer_speech(
        self, first: AudioAnswer | RefusalAnswer, *rest: AudioAnswer | RefusalAnswer
    ) -> None:
        """Answer the speaks still to come with these, in order."""
        with self._lock:
            self._speech_answers = deque([first, *rest])

    def answer_upgrades(
        self,
        first: SessionAnswer | RefusalAnswer | BareAnswer,
        *rest: SessionAnswer | RefusalAnswer | BareAnswer,
    ) -> None:
        """Answer the upgrades still to come with these, in order."""
        with self._lock:
            self._upgrade_answers = deque([first, *rest])

    @property
    def health_requests(self) -> tuple[HealthAsked, ...]:
        """The health reads taken so far."""
        with self._lock:
            return tuple(self._health_requests)

    @property
    def speech_requests(self) -> tuple[SpeechAsked, ...]:
        """The speaks taken so far."""
        with self._lock:
            return tuple(self._speech_requests)

    @property
    def upgrades(self) -> tuple[UpgradeAsked, ...]:
        """The upgrade attempts taken so far, refused ones included."""
        with self._lock:
            return tuple(self._upgrades)

    @property
    def sessions(self) -> tuple[ServedSession, ...]:
        """The accepted upgrades taken so far."""
        with self._lock:
            return tuple(self._sessions)

    def __enter__(self) -> Self:
        """Serve on a thread of its own and set `origin`."""
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="fake-speech-service", daemon=True
        )
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._listen(), self._loop).result(
            timeout=_STOP_SECONDS
        )
        port = self._server.sockets[0].getsockname()[1]
        self.origin = urlunsplit(("http", f"{_LOOPBACK}:{port}", "", "", ""))
        return self

    def __exit__(self, *_error: object) -> None:
        """Stop, then raise what the fake took off the wire."""
        failures = asyncio.run_coroutine_threadsafe(self._stop(), self._loop).result(
            timeout=_STOP_SECONDS
        )
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=_STOP_SECONDS)
        self._loop.close()
        if failures:
            message = "the fake speech service took requests it cannot answer"
            raise ExceptionGroup(message, failures)

    async def _listen(self) -> None:
        """Serve the front, and behind it the `websockets` server of the sessions."""
        self._sockets = await serve(
            self._converse,
            _LOOPBACK,
            0,
            close_timeout=_CLOSE_SECONDS,
            logger=_SOCKET_LOGGER,
        )
        self._server = await asyncio.start_server(
            self._accept, _LOOPBACK, 0, limit=_BUFFER_BYTES
        )

    async def _stop(self) -> list[Exception]:
        await _let_accepts_settle()
        self._server.close()
        self._server.abort_clients()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await _let_accepts_settle()
        self._sockets.close()
        await self._sockets.wait_closed()
        await self._server.wait_closed()
        failures, self._failures = self._failures, []
        return failures

    def _accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._start(self._serve(reader, writer))

    def _start(self, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._finished)
        return task

    def _finished(self, task: asyncio.Task[None]) -> None:
        """Forget a finished connection and keep its failure in arrival order."""
        self._tasks.discard(task)
        if task.cancelled():
            return
        failure = task.exception()
        if isinstance(failure, Exception):
            self._failures.append(failure)

    async def _serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            with contextlib.suppress(ConnectionError, asyncio.IncompleteReadError):
                try:
                    send = self._accepted(await _read_request(reader), reader)
                except OffWireRequestError:
                    with contextlib.suppress(ConnectionError):
                        await _send_whole(writer, HTTPStatus.BAD_REQUEST, b"")
                    raise
                await send(writer)
        finally:
            writer.close()

    def _accepted(self, request: _Request, reader: asyncio.StreamReader) -> _Sender:
        """Record `request` and pick its answer, or raise `OffWireRequestError`."""
        route = (request.method, urlsplit(request.path).path)
        if route == ("GET", HEALTH_PATH):
            with self._lock:
                self._health_requests.append(HealthAsked(request.headers))
                return partial(_send_health, _take(self._health_answers))
        if route == ("POST", SPEECH_PATH):
            speech = _speech_request(request.body)
            with self._lock:
                self._speech_requests.append(SpeechAsked(request.headers, speech))
                answer = _take(self._speech_answers)
            if isinstance(answer, RefusalAnswer):
                return partial(_send_refusal, answer)
            return partial(_send_audio, answer, speech)
        if route == ("GET", REALTIME_PATH):
            return self._upgraded(request, reader)
        message = f"{request.method} {request.path}"
        raise OffWireRequestError(message)

    def _upgraded(self, request: _Request, reader: asyncio.StreamReader) -> _Sender:
        asked = UpgradeAsked(request.headers, request.path)
        with self._lock:
            self._upgrades.append(asked)
            answer = _take(self._upgrade_answers)
            if isinstance(answer, SessionAnswer):
                conversation = _Conversation(
                    asked, answer, self._lock, self._failures.append
                )
                self._sessions.append(conversation)
                return partial(self._relay, conversation, request.head, reader)
        if isinstance(answer, RefusalAnswer):
            return partial(_send_refusal, answer)
        return partial(_send_bare, answer)

    async def _relay(
        self,
        conversation: _Conversation,
        head: bytes,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Hand the upgrade to the `websockets` server and pass the bytes both ways."""
        port = self._sockets.sockets[0].getsockname()[1]
        inside_reader, inside_writer = await asyncio.open_connection(_LOOPBACK, port)
        # The server finds its session by the relay's own end of the connection.
        inside_port = inside_writer.get_extra_info("sockname")[1]
        self._relayed[inside_port] = conversation
        inside_writer.write(head)
        await asyncio.gather(_pipe(reader, inside_writer), _pipe(inside_reader, writer))
        if self._relayed.pop(inside_port, None) is not None:
            # The server refuses a handshake itself and never reaches `_converse`.
            message = f"GET {REALTIME_PATH} is no WebSocket upgrade the server accepts"
            raise OffWireRequestError(message)

    async def _converse(self, connection: ServerConnection) -> None:
        conversation = self._relayed.pop(connection.remote_address[1])
        reading = self._start(conversation.take_frames(connection))
        playing = self._start(conversation.perform_steps(connection))
        await asyncio.wait({reading})
        playing.cancel()
