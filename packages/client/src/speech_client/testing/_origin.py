"""The origin of the fake: its listener, its thread and the routes it serves."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Self
from urllib.parse import urlsplit, urlunsplit

from websockets.asyncio.server import serve

from speech_client.testing._hearing import (
    Conversation,
    NoAnswer,
    ServedSession,
    SessionAnswer,
    UpgradeAnswer,
    UpgradeAsked,
)
from speech_client.testing._speaking import (
    AudioAnswer,
    HealthAsked,
    OffWireRequestError,
    RefusalAnswer,
    SpeechAsked,
    health_offering,
    send_audio,
    send_health,
    send_refusal,
    send_whole,
    speech_request,
)
from speech_client.wire import HEALTH_PATH, REALTIME_PATH, SPEECH_PATH, VOICES, Health

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Mapping

    from websockets.asyncio.server import ServerConnection

WAIT_SECONDS: Final = 5.0
WAIT_POLL_SECONDS: Final = 0.01
_LOOPBACK: Final = "127.0.0.1"
_STOP_SECONDS: Final = 5.0
_CLOSE_SECONDS: Final = 0.2
_BUFFER_BYTES: Final = 64 * 1024
_SOCKET_LOGGER: Final = logging.getLogger("speech_client.testing.socket")
_SOCKET_LOGGER.setLevel(logging.CRITICAL + 1)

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


def _take[Answer](answers: deque[Answer]) -> Answer:
    """The next answer; the last one stays and answers every request after it."""
    return answers.popleft() if len(answers) > 1 else answers[0]


async def _let_accepts_settle() -> None:
    """Let a connection accepted a moment ago attach; a closed server leaks it."""
    for _ in range(2):
        await asyncio.sleep(0)


async def _send_nothing(_writer: asyncio.StreamWriter) -> None:
    """Answer nothing: the connection closes once the request is served."""


async def _pipe(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
    """Pass the bytes of `source` to `sink`, then close `sink`."""
    try:
        with contextlib.suppress(ConnectionError):
            while data := await source.read(_BUFFER_BYTES):
                sink.write(data)
                await sink.drain()
    finally:
        sink.close()


class FakeSpeechService:
    """The speech service on a loopback origin, for as long as the context holds."""

    origin: str

    def __init__(self) -> None:
        """Offer every voice of the catalogue as ready and answer a WAV."""
        self._lock = threading.Lock()
        self._serving = False
        self._health_answers = deque([health_offering(VOICES)])
        self._speech_answers: deque[AudioAnswer | RefusalAnswer] = deque(
            [AudioAnswer()]
        )
        self._upgrade_answers: deque[UpgradeAnswer] = deque([SessionAnswer()])
        self._health_requests: list[HealthAsked] = []
        self._speech_requests: list[SpeechAsked] = []
        self._upgrades: list[UpgradeAsked] = []
        self._sessions: list[Conversation] = []
        self._relayed: dict[int, Conversation] = {}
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
        first: UpgradeAnswer,
        *rest: UpgradeAnswer,
    ) -> None:
        """Answer the upgrades still to come with these, in order."""
        with self._lock:
            self._upgrade_answers = deque([first, *rest])

    def release(self) -> None:
        """Open the hold of every speak answer taken so far; later ones hold on.

        Outside the context no answer is held, so it opens nothing.
        """
        with self._lock:
            if not self._serving:
                return
            opened, self._gate = self._gate, asyncio.Event()
        self._loop.call_soon_threadsafe(opened.set)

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
        self._gate = asyncio.Event()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="fake-speech-service", daemon=True
        )
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._listen(), self._loop).result(
            timeout=_STOP_SECONDS
        )
        port = self._server.sockets[0].getsockname()[1]
        self.origin = urlunsplit(("http", f"{_LOOPBACK}:{port}", "", "", ""))
        with self._lock:
            self._serving = True
        return self

    def __exit__(self, *_error: object) -> None:
        """Stop, then raise what the fake took off the wire."""
        with self._lock:
            self._serving = False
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
                        await send_whole(writer, HTTPStatus.BAD_REQUEST, b"")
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
                return partial(send_health, _take(self._health_answers))
        if route == ("POST", SPEECH_PATH):
            speech = speech_request(request.body)
            with self._lock:
                self._speech_requests.append(SpeechAsked(request.headers, speech))
                answer = _take(self._speech_answers)
                gate = self._gate
            if isinstance(answer, RefusalAnswer):
                return partial(send_refusal, answer)
            return partial(send_audio, answer, speech, gate)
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
                conversation = Conversation(
                    asked, answer, self._lock, self._failures.append
                )
                self._sessions.append(conversation)
                return partial(self._relay, conversation, request.head, reader)
        if isinstance(answer, RefusalAnswer):
            return partial(send_refusal, answer)
        if isinstance(answer, NoAnswer):
            return _send_nothing
        return partial(send_whole, status=answer.status, body=b"")

    async def _relay(
        self,
        conversation: Conversation,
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
            with self._lock:
                self._sessions.remove(conversation)
            message = f"GET {REALTIME_PATH} is no WebSocket upgrade the server accepts"
            raise OffWireRequestError(message)

    async def _converse(self, connection: ServerConnection) -> None:
        conversation = self._relayed.pop(connection.remote_address[1])
        reading = self._start(conversation.take_frames(connection))
        playing = self._start(conversation.perform_steps(connection))
        await asyncio.wait({reading})
        playing.cancel()
