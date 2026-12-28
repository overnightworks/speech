"""The hearing session against scripted peers the real route cannot be made to play."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import gc
import json
import logging
import math
import sys
import time
import traceback
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.frames import CloseCode

from packages.client.tests.support.elapsed_support import (
    CLOSE_TIMEOUT_SECONDS,
    seconds_to_cancel_after_end,
    well_before,
)
from packages.client.tests.support.hearing_support import (
    CREATED_EVENT,
    DRAINS,
    ENDS_IN_ORDER,
    HEARD_DELTA,
    HEARD_TEXT,
    LOOPBACK,
    OPENING_MARGIN,
    PERSON_TOKEN,
    SAYS_NONSENSE,
    WORKLOAD_TOKEN,
    SessionScenario,
    fixed_tokens,
    held_open,
    leaves,
    outcome_at,
    outcome_of,
    passes_the_limit,
    serving,
    session_on_port,
    session_to,
    silent_peer,
    stalled_service,
    takes_every_event,
)
from speech_client._failures import settled
from speech_client.hearing import (
    OPENING_SECONDS,
    CallerTokens,
    Closed,
    HearingSession,
    TokenSource,
)
from speech_client.outcomes import (
    Busy,
    BusyWait,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Refused,
)
from speech_client.realtime_wire import TranscriptDelta
from speech_client.wire import RefusalCode, refusal

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    import socket
    from collections.abc import Iterator

    from websockets.asyncio.server import ServerConnection

    from speech_client.hearing import HearingOutcome
    from speech_client.testing import SessionAnswer

STALL_SECONDS = 1.2
CLOSE_NORMAL = CloseCode.NORMAL_CLOSURE


async def _says_bytes(connection: ServerConnection) -> None:
    await connection.send(b"\0")
    await connection.wait_closed()


async def _drops_the_connection(connection: ServerConnection) -> None:
    connection.transport.abort()


async def _hears(connection: ServerConnection) -> None:
    delta = TranscriptDelta(item_id="i", delta=HEARD_TEXT)
    await connection.send(delta.model_dump_json())
    await connection.close()


async def _outcome_against(handler: object) -> HearingOutcome | None:
    async with serve(handler, LOOPBACK, 0) as server:
        return await outcome_at(server.sockets[0].getsockname()[1])


async def _outcome_against_fake(answer: SessionAnswer) -> HearingOutcome | None:
    with serving(answer) as fake:
        return await outcome_of(fake.origin)


def _http_answer(status_line: str, *headers: str, body: bytes = b"") -> bytes:
    head = [status_line, *headers, f"Content-Length: {len(body)}", "Connection: close"]
    return ("\r\n".join(head) + "\r\n\r\n").encode() + body


def _refusal_body(code: RefusalCode) -> bytes:
    return refusal(code).model_dump_json().encode()


def _upgrade_answered(answer: bytes) -> Callable[..., object]:
    async def peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(answer)
        await writer.drain()
        writer.close()

    return peer


async def _outcome_against_raw(peer: Callable[..., object]) -> HearingOutcome | None:
    server = await asyncio.start_server(peer, LOOPBACK, 0)
    async with server:
        return await outcome_at(server.sockets[0].getsockname()[1])


@pytest.mark.parametrize(
    ("scenario", "outcome"),
    [
        (functools.partial(_outcome_against_fake, SAYS_NONSENSE), Malformed()),
        (functools.partial(_outcome_against, _says_bytes), Malformed()),
        (functools.partial(_outcome_against, _drops_the_connection), Cut()),
    ],
)
def test_a_server_that_breaks_the_wire_or_drops_ends_the_session_with_its_outcome(
    scenario: Callable[[], Awaitable[HearingOutcome | None]], outcome: HearingOutcome
) -> None:
    assert asyncio.run(scenario()) == outcome


@pytest.mark.parametrize(
    ("answer", "outcome"),
    [
        (b"", Cut()),
        (b"HELLO\r\n\r\n", Malformed()),
        (_http_answer("HTTP/1.1 200 OK"), Malformed()),
        (_http_answer("HTTP/1.1 101 Switching Protocols"), Malformed()),
        (
            _http_answer("HTTP/1.1 302 Found", "Location: ws://127.0.0.1:1/"),
            Malformed(),
        ),
        (
            _http_answer("HTTP/1.1 503 Service Unavailable", body=b"no"),
            Malformed(),
        ),
        (
            _http_answer(
                "HTTP/1.1 429 Too Many Requests",
                "Retry-After: 7",
                body=_refusal_body(RefusalCode.BUSY),
            ),
            Busy(BusyWait(retry_after_seconds=7)),
        ),
        (
            _http_answer(
                "HTTP/1.1 429 Too Many Requests", body=_refusal_body(RefusalCode.BUSY)
            ),
            Malformed(),
        ),
        (
            _http_answer(
                "HTTP/1.1 429 Too Many Requests",
                "Retry-After: soon",
                body=_refusal_body(RefusalCode.BUSY),
            ),
            Malformed(),
        ),
        (
            _http_answer(
                "HTTP/1.1 401 Unauthorized", body=_refusal_body(RefusalCode.UNAVAILABLE)
            ),
            Malformed(),
        ),
    ],
)
def test_an_upgrade_answered_off_the_wire_ends_the_session_with_its_outcome_at_once(
    answer: bytes, outcome: HearingOutcome
) -> None:
    ended = asyncio.run(_outcome_against_raw(_upgrade_answered(answer)))

    assert ended == outcome


def test_a_refused_upgrade_with_the_contract_body_gives_its_code() -> None:
    body = _refusal_body(RefusalCode.UNAVAILABLE)
    answer = _http_answer("HTTP/1.1 503 Service Unavailable", body=body)

    ended = asyncio.run(_outcome_against_raw(_upgrade_answered(answer)))

    assert ended == Refused(refusal(RefusalCode.UNAVAILABLE))


def test_a_hearing_asks_for_the_transcription_socket_of_its_origin() -> None:
    async def scenario() -> list[str]:
        with serving(ENDS_IN_ORDER) as fake:
            await outcome_of(fake.origin)
            return [asked.target for asked in fake.upgrades]

    assert asyncio.run(scenario()) == ["/v1/realtime?intent=transcription"]


def test_a_redirect_is_not_followed() -> None:
    async def scenario() -> tuple[HearingOutcome | None, list[bytes]]:
        arrivals: list[bytes] = []

        async def target(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            arrivals.append(await reader.read(1))
            writer.close()

        async with await asyncio.start_server(target, LOOPBACK, 0) as elsewhere:
            port = elsewhere.sockets[0].getsockname()[1]
            redirect = _http_answer(
                "HTTP/1.1 302 Found", f"Location: ws://{LOOPBACK}:{port}/"
            )
            ended = await _outcome_against_raw(_upgrade_answered(redirect))
        return ended, arrivals

    ended, arrivals = asyncio.run(scenario())

    assert ended == Malformed()
    assert arrivals == []


@pytest.mark.parametrize(
    "named",
    [
        pytest.param("http://{listener}", id="a-proxy-that-listens"),
        pytest.param("made-up-scheme://{listener}", id="an-unusable-value"),
    ],
)
def test_a_hearing_and_its_reconnect_go_straight_to_the_origin_past_a_named_proxy(
    monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    async def scenario() -> tuple[HearingOutcome | None, int, int]:
        arrivals: list[None] = []

        async def proxy(_: object, writer: asyncio.StreamWriter) -> None:
            arrivals.append(None)
            writer.close()

        async with await asyncio.start_server(proxy, LOOPBACK, 0) as listener:
            address = f"{LOOPBACK}:{listener.sockets[0].getsockname()[1]}"
            for kind in ("ws", "socks", "https", "http", "all"):
                for name in (f"{kind}_proxy", f"{kind.upper()}_PROXY"):
                    monkeypatch.setenv(name, named.format(listener=address))
            # A host these list is reached directly by any client.
            monkeypatch.delenv("no_proxy", raising=False)
            monkeypatch.delenv("NO_PROXY", raising=False)
            with serving(DRAINS, ENDS_IN_ORDER) as fake:
                ended = await outcome_of(fake.origin)
                return ended, len(fake.sessions), len(arrivals)

    assert asyncio.run(scenario()) == (Closed(), 2, 0)


def test_a_finished_session_ends_every_further_events_call_at_once() -> None:
    async def scenario() -> None:
        with serving(SAYS_NONSENSE) as fake:
            async with session_to(fake.origin) as session:
                async for _ in session.events():
                    pass
                async with asyncio.timeout(1):
                    async for _ in session.events():
                        pass

    asyncio.run(scenario())


def test_a_deadline_below_the_opening_bound_ends_a_stalled_opening_past_deadline() -> (
    None
):
    """WIRE-179: the caller's own deadline ends the call `PastDeadline`."""

    async def scenario() -> float:
        async with await asyncio.start_server(silent_peer, LOOPBACK, 0) as server:
            started = time.monotonic()
            ended = await outcome_at(server.sockets[0].getsockname()[1], 1.5)
            assert ended == PastDeadline()
            return time.monotonic() - started

    with pytest.MonkeyPatch.context() as patch:
        # The socket's own open timeout must not end the opening before the deadline.
        patch.setitem(connect.__init__.__kwdefaults__, "open_timeout", 0.2)
        elapsed = asyncio.run(scenario())

    assert elapsed > STALL_SECONDS


def test_the_sockets_log_at_debug_carries_no_token_and_no_heard_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    asyncio.run(_outcome_against(_hears))

    client_log = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name != "websockets.server"
    )
    for secret in (WORKLOAD_TOKEN, PERSON_TOKEN, HEARD_TEXT):
        assert secret not in client_log


def test_a_service_that_ignores_the_close_does_not_swallow_the_callers_timeout() -> (
    None
):
    async def scenario() -> None:
        async with stalled_service() as (port, opened):
            async with asyncio.timeout(1):
                async with session_on_port(port):
                    await opened.wait()

    stalled = scenario()
    with pytest.raises(TimeoutError):
        asyncio.run(stalled)


@pytest.mark.parametrize(
    ("says_first", "end", "outcome", "deadline_seconds", "opening_seconds"),
    [
        pytest.param((), leaves, Closed(), 1, OPENING_SECONDS, id="leave"),
        pytest.param(
            (), passes_the_limit, OverCap(), 1, OPENING_SECONDS, id="over-limit"
        ),
        pytest.param(
            ("not json",),
            takes_every_event,
            Malformed(),
            1,
            OPENING_SECONDS,
            id="nonsense",
        ),
        pytest.param((), leaves, Closed(), 30, OPENING_MARGIN, id="leave-by-opening"),
        pytest.param(
            (), passes_the_limit, OverCap(), 30, OPENING_MARGIN, id="limit-by-opening"
        ),
    ],
)
def test_the_session_bounds_free_a_caller_leaving_a_service_ignoring_the_close(
    says_first: tuple[str, ...],
    end: Callable[[HearingSession], Awaitable[None]],
    outcome: HearingOutcome,
    deadline_seconds: float,
    opening_seconds: float,
) -> None:
    async def scenario() -> tuple[HearingOutcome | None, float]:
        async with stalled_service(says_first) as (port, opened):
            session = session_on_port(
                port,
                SessionScenario(
                    deadline_seconds=deadline_seconds, opening_seconds=opening_seconds
                ),
            )
            async with session:
                await opened.wait()
                started = time.monotonic()
                await end(session)
            return session.outcome, time.monotonic() - started

    ended, elapsed = asyncio.run(scenario())

    assert ended == outcome
    assert elapsed < well_before(CLOSE_TIMEOUT_SECONDS)


def test_a_caller_cancelled_while_leaving_a_stalled_service_is_not_held_by_it() -> None:
    async def scenario() -> float:
        async with stalled_service() as (port, opened):
            started = time.monotonic()
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(0.3):
                    async with session_on_port(
                        port, SessionScenario(deadline_seconds=30, opening_seconds=30)
                    ):
                        await opened.wait()
            return time.monotonic() - started

    assert asyncio.run(scenario()) < well_before(CLOSE_TIMEOUT_SECONDS)


def test_a_send_after_the_held_limit_is_passed_never_reaches_the_peer() -> None:
    async def scenario() -> tuple[HearingOutcome | None, list[bytes]]:
        received: list[bytes] = []
        first_audio = asyncio.Event()
        closed = asyncio.Event()

        async def records(connection: ServerConnection) -> None:
            try:
                await connection.recv()
                await connection.send(CREATED_EVENT)
                async for message in connection:
                    received.append(base64.b64decode(json.loads(message)["audio"]))
                    first_audio.set()
            finally:
                closed.set()

        async with serve(records, LOOPBACK, 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with session_on_port(
                port, SessionScenario(held_limit_bytes=2)
            ) as session:
                session.send(b"a")
                async with asyncio.timeout(5):
                    await first_audio.wait()
                for pcm in (b"bcd", b"e"):
                    session.send(pcm)
                async with asyncio.timeout(5):
                    async for _ in session.events():
                        pass
                outcome = session.outcome
            async with asyncio.timeout(5):
                await closed.wait()
        return outcome, received

    outcome, received = asyncio.run(scenario())

    assert outcome == OverCap()
    assert received == [b"a"]


def test_a_peer_that_stops_reading_does_not_hold_the_session_past_its_deadline() -> (
    None
):
    async def scenario() -> tuple[HearingOutcome | None, float]:
        async with stalled_service() as (port, _):
            started = time.monotonic()
            outcome = await outcome_at(port, 1)
            return outcome, time.monotonic() - started

    outcome, elapsed = asyncio.run(scenario())

    assert outcome == PastDeadline()
    assert elapsed < well_before(CLOSE_TIMEOUT_SECONDS)


@pytest.mark.parametrize(
    ("says", "end", "outcome"),
    [
        pytest.param([], leaves, Closed(), id="leave-after-open"),
        pytest.param([], passes_the_limit, OverCap(), id="over-limit-left-at-once"),
        pytest.param(
            [HEARD_DELTA, HEARD_DELTA], leaves, Closed(), id="two-events-untaken"
        ),
        pytest.param(["not json"], takes_every_event, Malformed(), id="nonsense"),
    ],
)
def test_every_orderly_end_closes_the_connection_with_the_normal_code(
    says: list[str],
    end: Callable[[HearingSession], Awaitable[None]],
    outcome: HearingOutcome,
) -> None:
    async def scenario() -> tuple[HearingOutcome | None, list[int | None]]:
        codes: list[int | None] = []
        opened = asyncio.Event()

        async def records(connection: ServerConnection) -> None:
            await connection.recv()
            await connection.send(CREATED_EVENT)
            for message in says:
                await connection.send(message)
            opened.set()
            await connection.wait_closed()
            codes.append(connection.close_code)

        async with serve(records, LOOPBACK, 0) as server:
            session = session_on_port(server.sockets[0].getsockname()[1])
            async with session:
                await opened.wait()
                await end(session)
        return session.outcome, codes

    assert asyncio.run(scenario()) == (outcome, [CLOSE_NORMAL])


@pytest.mark.parametrize(
    "end",
    [
        pytest.param(leaves, id="leave"),
        pytest.param(passes_the_limit, id="over-limit"),
    ],
)
@pytest.mark.parametrize("yields_before_cancel", range(31))
def test_a_cancel_at_any_moment_after_an_orderly_end_returns_at_once(
    end: Callable[[HearingSession], Awaitable[None]], yields_before_cancel: int
) -> None:
    async def hearing(port: int, ended: asyncio.Event) -> None:
        async with session_on_port(
            port, SessionScenario(deadline_seconds=30)
        ) as session:
            await ended.wait()
            await end(session)

    elapsed = asyncio.run(
        seconds_to_cancel_after_end(stalled_service(), hearing, yields_before_cancel)
    )

    assert elapsed < well_before(CLOSE_TIMEOUT_SECONDS)


def test_a_cancel_during_the_close_of_a_service_ignoring_it_ends_the_connection() -> (
    None
):
    async def reaches_the_end_of_the_stream(stream: socket.socket) -> None:
        loop = asyncio.get_running_loop()
        while await loop.sock_recv(stream, 4096):
            pass

    async def scenario() -> None:
        peers: list[socket.socket] = []

        async def hearing(port: int, ended: asyncio.Event) -> None:
            async with session_on_port(port, SessionScenario(deadline_seconds=30)):
                await ended.wait()

        async with stalled_service(peers=peers) as (port, opened):
            ended = asyncio.Event()
            call = asyncio.ensure_future(hearing(port, ended))
            loop = asyncio.get_running_loop()
            try:
                async with asyncio.timeout(CLOSE_TIMEOUT_SECONDS):
                    await opened.wait()
                    ended.set()
                    assert await loop.sock_recv(peers[0], 4096)
                    call.cancel()
                    await asyncio.wait({call})
                async with asyncio.timeout(well_before(CLOSE_TIMEOUT_SECONDS)):
                    await reaches_the_end_of_the_stream(peers[0])
            finally:
                for peer in peers:
                    peer.close()

    asyncio.run(scenario())


def _fails_the_writer(session: HearingSession) -> None:
    # A str is the one input through the public surface that the writer cannot encode.
    session.send(cast("bytes", "x"))


@pytest.mark.parametrize(
    "says_first",
    [(CREATED_EVENT,), (CREATED_EVENT, HEARD_DELTA, HEARD_DELTA)],
    ids=["quiet", "reader-blocked-on-full-queue"],
)
def test_a_failing_writer_ends_the_session_at_once_and_is_raised_from_leaving(
    says_first: tuple[str, ...],
) -> None:
    async def scenario() -> tuple[bool, HearingOutcome | None]:
        events_ran_out = False

        async def hearing(session: HearingSession, opened: asyncio.Event) -> None:
            nonlocal events_ran_out
            before = asyncio.all_tasks()
            async with session:
                session_tasks = asyncio.all_tasks() - before
                await opened.wait()
                _fails_the_writer(session)
                # The session ends while the caller has taken no event yet.
                await asyncio.wait(session_tasks)
                async with asyncio.timeout(well_before(CLOSE_TIMEOUT_SECONDS)):
                    await takes_every_event(session)
                events_ran_out = True

        async with stalled_service(says_first) as (port, opened):
            session = session_on_port(port)
            with pytest.raises(TypeError):
                await hearing(session, opened)
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return events_ran_out, session.outcome

    assert asyncio.run(scenario()) == (True, None)


# From 1: at 0 the writer has not taken the chunk, so leaving the context drops it.
@pytest.mark.parametrize("yields_before_cancel", range(1, 9))
def test_an_unexpected_failure_beats_a_cancel_landing_with_it(
    yields_before_cancel: int,
) -> None:
    async def hearing(
        session: HearingSession, opened: asyncio.Event, failed: asyncio.Event
    ) -> None:
        async with session:
            await opened.wait()
            _fails_the_writer(session)
            failed.set()
            await asyncio.Event().wait()

    async def scenario() -> HearingOutcome | None:
        async with stalled_service() as (port, opened):
            session = session_on_port(port)
            failed = asyncio.Event()
            caller = asyncio.create_task(hearing(session, opened, failed))
            await failed.wait()
            for _ in range(yields_before_cancel):
                await asyncio.sleep(0)
            caller.cancel()
            await asyncio.wait({caller}, timeout=CLOSE_TIMEOUT_SECONDS)
            with pytest.raises(TypeError):
                caller.result()
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return session.outcome

    assert asyncio.run(scenario()) is None


def test_a_session_settling_under_many_cancels_raises_a_short_traceback() -> None:
    cancels_to_answer = sys.getrecursionlimit() + 100

    async def scenario() -> int:
        started = asyncio.Event()
        answered = asyncio.Event()

        async def token_source_slow_to_cancel() -> NoReturn:
            started.set()
            for _ in range(cancels_to_answer):
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    answered.set()
            raise asyncio.CancelledError

        async with stalled_service() as (port, _):
            session = session_on_port(
                port, SessionScenario(token_source=token_source_slow_to_cancel)
            )
            caller = asyncio.create_task(held_open(session))
            await started.wait()
            caller.cancel()
            await answered.wait()
            for _ in range(cancels_to_answer - 1):
                answered.clear()
                caller.cancel()
                await answered.wait()
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await caller
        return sum(1 for _ in traceback.walk_tb(cancelled.value.__traceback__))

    traceback_frames = asyncio.run(scenario())

    assert traceback_frames < cancels_to_answer // 10


def test_a_session_left_under_a_cancel_landing_on_every_turn_ends_at_once() -> None:
    # A cancel scope of a framework cancels its task again on every loop turn.
    async def scenario() -> asyncio.Task[None]:
        async with stalled_service() as (port, opened):
            session = session_on_port(port)
            caller = asyncio.create_task(held_open(session))
            await opened.wait()
            async with asyncio.timeout(well_before(CLOSE_TIMEOUT_SECONDS)):
                while not caller.done():
                    caller.cancel()
                    await asyncio.sleep(0)
        return caller

    assert asyncio.run(scenario()).cancelled()


def test_settling_retrieves_every_tasks_failure_though_it_raises_the_first() -> None:
    async def scenario() -> tuple[str, list[str]]:
        unretrieved: list[str] = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: unretrieved.append(context["message"]),
        )

        async def fails_on_cancel(error: Exception) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                raise error from None

        first = asyncio.create_task(fails_on_cancel(ValueError("first")))
        second = asyncio.create_task(fails_on_cancel(KeyError("second")))
        await asyncio.sleep(0)
        with pytest.raises(ValueError, match="first") as raised:
            await settled(first, second)
        message = str(raised.value)
        del first, second, raised
        gc.collect()
        return message, unretrieved

    message, unretrieved = asyncio.run(scenario())

    assert (message, unretrieved) == ("first", [])


def _chain(error: BaseException | None) -> Iterator[BaseException]:
    while error is not None:
        yield error
        error = error.__cause__ or error.__context__


async def _fails_when_cancelled() -> None:
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        message = "the caller's own code failed"
        raise RuntimeError(message) from None


async def _a_task_group_whose_child_fails_when_cancelled() -> None:
    async with asyncio.TaskGroup() as group:
        group.create_task(_fails_when_cancelled())


@pytest.mark.parametrize(
    ("callers_code", "turned_into"),
    [
        pytest.param(_fails_when_cancelled, RuntimeError, id="absorbed"),
        pytest.param(
            _a_task_group_whose_child_fails_when_cancelled,
            ExceptionGroup,
            id="task-group",
        ),
    ],
)
def test_a_leave_whose_cancel_the_callers_code_turned_into_another_error_aborts(
    callers_code: Callable[[], Awaitable[None]], turned_into: type[BaseException]
) -> None:
    async def hearing(port: int, opened: asyncio.Event) -> None:
        async with (
            asyncio.timeout(0.3),
            session_on_port(
                port, SessionScenario(deadline_seconds=30, opening_seconds=30)
            ),
        ):
            await opened.wait()
            await callers_code()

    async def scenario() -> tuple[BaseException, float]:
        async with stalled_service() as (port, opened):
            started = time.monotonic()
            with pytest.raises(TimeoutError) as raised:
                await hearing(port, opened)
            elapsed = time.monotonic() - started
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return raised.value, elapsed

    timed_out, elapsed = asyncio.run(scenario())

    assert elapsed < well_before(CLOSE_TIMEOUT_SECONDS)
    assert any(isinstance(error, turned_into) for error in _chain(timed_out))


def test_audio_sent_before_the_session_is_entered_raises_runtime_error() -> None:
    session = session_on_port(1)
    with pytest.raises(RuntimeError, match="async with"):
        session.send(b"a")


def test_the_token_source_type_resolves_at_runtime() -> None:
    assert TokenSource.__value__ == Callable[[], Awaitable[CallerTokens | None]]


@pytest.mark.parametrize(
    ("origin", "bounds", "named"),
    [
        pytest.param("http://host/path", {}, "origin", id="path"),
        pytest.param("http://127.0.0.1:1#fragment", {}, "origin", id="fragment"),
        pytest.param("http://127.0.0.1:1?query=1", {}, "origin", id="query"),
        pytest.param("http://127.0.0.1:1?", {}, "origin", id="empty-query"),
        pytest.param("http://127.0.0.1:1#", {}, "origin", id="empty-fragment"),
        pytest.param(
            "http://made-up-user:made-up-password@127.0.0.1:1", {}, "origin", id="user"
        ),
        pytest.param("http://127.0.0.1\r\n:1", {}, "origin", id="line-break"),
        pytest.param("http://127.0.\t0.1:1", {}, "origin", id="tab"),
        pytest.param("http://127.0.0.1\x00.made-up:1", {}, "origin", id="nul"),
        pytest.param("http://127.0.0.1:made-up-port", {}, "origin", id="port"),
        pytest.param(
            "http://127.0.0.1\u200b:1",
            {},
            "origin",
            id="a-character-the-name-encoding-drops",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"deadline_seconds": 0},
            "deadline_seconds",
            id="deadline_seconds-0",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"deadline_seconds": math.nan},
            "deadline_seconds",
            id="deadline_seconds-nan",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"deadline_seconds": math.inf},
            "deadline_seconds",
            id="deadline_seconds-infinity",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"deadline_seconds": 1e12},
            "deadline_seconds",
            id="deadline_seconds-too-long",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"opening_seconds": 0},
            "opening_seconds",
            id="opening_seconds-0",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"opening_seconds": -1},
            "opening_seconds",
            id="opening_seconds-below-0",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"opening_seconds": math.nan},
            "opening_seconds",
            id="opening_seconds-nan",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"opening_seconds": math.inf},
            "opening_seconds",
            id="opening_seconds-infinity",
        ),
        pytest.param(
            "http://127.0.0.1:1",
            {"opening_seconds": 1e12},
            "opening_seconds",
            id="opening_seconds-too-long",
        ),
    ],
)
def test_a_refused_origin_or_bound_raises_before_the_token_source_is_called(
    origin: str, bounds: dict[str, float], named: str
) -> None:
    asked: list[None] = []

    async def tokens() -> CallerTokens | None:
        asked.append(None)
        return await fixed_tokens()

    async def scenario() -> None:
        async with session_to(origin, SessionScenario(token_source=tokens, **bounds)):
            pass

    attempt = scenario()

    with pytest.raises(ValueError, match=rf"{named} must be") as raised:
        asyncio.run(attempt)

    assert asked == []
    assert (raised.value.__cause__, raised.value.__context__) == (None, None)
