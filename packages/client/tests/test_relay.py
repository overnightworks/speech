"""The relay's hop rules against a scripted browser and a scripted session."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Self

import pytest
from websockets.asyncio.server import serve

from packages.client.tests.support.elapsed_support import (
    CLOSE_TIMEOUT_SECONDS,
    seconds_to_cancel_after_end,
    well_before,
)
from packages.client.tests.support.hearing_support import (
    DeafPeer,
    SessionScenario,
    fixed_tokens,
    flood_until_paused,
    serving_in_loop,
    session_to,
    tap_connections,
)
from packages.client.tests.support.reconnect_support import (
    HELD_CHUNKS,
    MARKED_CHUNK,
    audio_sent,
)
from speech_client.hearing import (
    OPENING_SECONDS,
    Closed,
    HearingBounds,
    HearingOpening,
    HearingSession,
)
from speech_client.outcomes import (
    Busy,
    BusyWait,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Refused,
    Unreachable,
)
from speech_client.realtime_wire import (
    DurationUsage,
    SessionCreated,
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptLanguage,
)
from speech_client.relay import (
    HOP_FRAME_BYTES,
    AppEnded,
    BrowserLeft,
    HopClose,
    RuleBroken,
    relay,
)
from speech_client.testing import wait_until
from speech_client.wire import Language, RefusalCode, refusal

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        Awaitable,
        Callable,
        Coroutine,
        Mapping,
    )

    from websockets.asyncio.client import ClientConnection
    from websockets.asyncio.server import ServerConnection

    from speech_client.hearing import CallerTokens, HearingOutcome, Reconnected
    from speech_client.realtime_wire import ServerEvent
    from speech_client.relay import RelayOutcome

# An opening bound a stalled service passes at once, far below the deadline.
STALLED_OPENING_SECONDS = 0.3
SECRET_WORDS = "heard-secret-words"
DISCONNECT = {"type": "websocket.disconnect", "code": 1001}


def _binary(size: int) -> dict[str, object]:
    return {"type": "websocket.receive", "bytes": b"\0" * size, "text": None}


def _text(text: str = "hello") -> dict[str, object]:
    return {"type": "websocket.receive", "bytes": None, "text": text}


class _Browser:
    """A browser socket that plays its messages, then waits for its peer.

    `ends_app` is set as the last message arrives: the app ends the hearing in
    the very pass the browser's frame is received.
    """

    def __init__(
        self,
        messages: list[Mapping[str, object]],
        ends_app: asyncio.Event | None = None,
    ) -> None:
        self._messages = list(messages)
        self._ends_app = ends_app
        self.closed_with: list[int] = []

    async def receive(self) -> Mapping[str, object]:
        if self._messages:
            if self._ends_app is not None and len(self._messages) == 1:
                self._ends_app.set()
            return self._messages.pop(0)
        await asyncio.Event().wait()
        raise AssertionError

    async def close(self, code: int) -> None:
        self.closed_with.append(code)


class _Session:
    """A hearing session that gives its events, then its outcome, or never ends.

    `ends_app` is set as the last event is yielded: the app ends the hearing in
    the very pass the session's event arrives.
    """

    def __init__(
        self,
        events: list[ServerEvent] | None = None,
        ends: HearingOutcome | None = None,
        ends_app: asyncio.Event | None = None,
    ) -> None:
        self._events = events or []
        self._ends = ends
        self._ends_app = ends_app
        self.outcome: HearingOutcome | None = None
        self.sent: list[bytes] = []
        self.left = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        self.left = True

    def send(self, pcm: bytes) -> None:
        self.sent.append(pcm)

    def end(self) -> None:
        """The hop has ended; nothing is held here to drop."""

    async def events(self) -> AsyncGenerator[ServerEvent]:
        for index, event in enumerate(self._events):
            if self._ends_app is not None and index == len(self._events) - 1:
                self._ends_app.set()
            yield event
        if self._ends is None:
            await asyncio.Event().wait()
        self.outcome = self._ends


async def _no_events(_: ServerEvent | Reconnected) -> None:
    return None


def _collector() -> tuple[
    list[ServerEvent | Reconnected],
    Callable[[ServerEvent | Reconnected], Awaitable[None]],
]:
    """The events an app handler took, and the handler that takes them."""
    seen: list[ServerEvent | Reconnected] = []

    async def take(event: ServerEvent | Reconnected) -> None:
        seen.append(event)

    return seen, take


async def _hop(
    browser: _Browser,
    session: _Session,
    *,
    app_ended: asyncio.Event | None = None,
    on_event: Callable[[ServerEvent | Reconnected], Awaitable[None]] = _no_events,
    on_text: Callable[[str], None] | None = None,
) -> RelayOutcome:
    return await asyncio.wait_for(
        relay(
            browser,
            session,
            app_ended=app_ended or asyncio.Event(),
            on_event=on_event,
            on_text=on_text,
        ),
        5,
    )


@pytest.mark.parametrize(
    ("messages", "outcome", "close"),
    [
        pytest.param(
            [_binary(1), DISCONNECT], BrowserLeft(), None, id="the-browser-leaves"
        ),
        pytest.param(
            [_text()],
            RuleBroken(HopClose.TEXT_FRAME),
            HopClose.TEXT_FRAME,
            id="a-text-frame",
        ),
        pytest.param(
            [_text("")],
            RuleBroken(HopClose.TEXT_FRAME),
            HopClose.TEXT_FRAME,
            id="an-empty-text-frame",
        ),
        pytest.param(
            [_binary(HOP_FRAME_BYTES + 1)],
            RuleBroken(HopClose.FRAME_TOO_LARGE),
            HopClose.FRAME_TOO_LARGE,
            id="a-frame-one-byte-over-the-limit",
        ),
    ],
)
def test_the_browsers_frames_end_the_hop_with_their_named_outcome(
    messages: list[Mapping[str, object]],
    outcome: RelayOutcome,
    close: HopClose | None,
) -> None:
    browser = _Browser(messages)

    ended = asyncio.run(_hop(browser, _Session()))

    assert ended == outcome
    assert browser.closed_with == ([] if close is None else [close])


def test_a_frame_exactly_the_limit_is_forwarded_unread_in_order() -> None:
    browser = _Browser([_binary(HOP_FRAME_BYTES), _binary(0), DISCONNECT])
    session = _Session()

    asyncio.run(_hop(browser, session))

    assert session.sent == [b"\0" * HOP_FRAME_BYTES, b""]


def test_with_on_text_each_text_reaches_it_between_the_frames_around_it() -> None:
    browser = _Browser([_text("é"), _binary(1), _text(""), _binary(2), DISCONNECT])
    session = _Session()
    taken: list[tuple[str, int]] = []

    ended = asyncio.run(
        _hop(
            browser,
            session,
            on_text=lambda text: taken.append((text, len(session.sent))),
        )
    )

    assert ended == BrowserLeft()
    assert taken == [("é", 0), ("", 1)]
    assert session.sent == [b"\0", b"\0\0"]


@pytest.mark.parametrize(
    ("text", "outcome"),
    [
        pytest.param("a" * HOP_FRAME_BYTES, BrowserLeft(), id="exactly-the-limit"),
        pytest.param(
            "é" * (HOP_FRAME_BYTES // 2) + "a",
            RuleBroken(HopClose.FRAME_TOO_LARGE),
            id="one-utf8-byte-over-the-limit-but-under-it-in-characters",
        ),
    ],
)
def test_a_text_is_bounded_by_the_frame_limit_in_utf8_bytes(
    text: str, outcome: RelayOutcome
) -> None:
    browser = _Browser([_text(text), DISCONNECT])
    taken: list[str] = []

    ended = asyncio.run(_hop(browser, _Session(), on_text=taken.append))

    assert ended == outcome
    assert taken == ([text] if outcome == BrowserLeft() else [])


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(
            {"type": "websocket.receive", "bytes": None, "text": None},
            id="neither-bytes-nor-text",
        ),
        pytest.param({"type": "websocket.receive"}, id="no-payload-key"),
    ],
)
def test_a_message_without_bytes_or_a_text_ends_the_hop_even_with_on_text(
    message: Mapping[str, object],
) -> None:
    browser = _Browser([message])
    taken: list[str] = []

    ended = asyncio.run(_hop(browser, _Session(), on_text=taken.append))

    assert ended == RuleBroken(HopClose.TEXT_FRAME)
    assert taken == []


@pytest.mark.parametrize(
    "before_the_call",
    [
        pytest.param(True, id="set-before-the-call"),
        pytest.param(False, id="set-as-the-text-arrives"),
    ],
)
def test_a_text_received_after_the_apps_end_reaches_no_one(
    *, before_the_call: bool
) -> None:
    app_ended = _app_ended(before_the_call=before_the_call)
    browser = _Browser([_text()], None if before_the_call else app_ended)
    taken: list[str] = []

    ended = asyncio.run(
        _hop(browser, _Session(), app_ended=app_ended, on_text=taken.append)
    )

    assert ended == AppEnded()
    assert taken == []


def test_a_failure_of_on_text_is_raised_and_leaves_nothing_behind() -> None:
    browser = _Browser([_text()])
    session = _Session()

    def refuse(_: str) -> None:
        message = "the app refused the text"
        raise RuntimeError(message)

    async def scenario() -> set[asyncio.Task[object]]:
        with pytest.raises(RuntimeError, match="the app refused the text"):
            await _hop(browser, session, on_text=refuse)
        return asyncio.all_tasks() - {asyncio.current_task()}

    assert not asyncio.run(scenario())
    assert session.left
    assert browser.closed_with == []


def test_a_rule_broken_frame_is_not_forwarded() -> None:
    browser = _Browser([_binary(1), _text()])
    session = _Session()

    asyncio.run(_hop(browser, session))

    assert session.sent == [b"\0"]


@pytest.mark.parametrize(
    ("ends", "close"),
    [
        (Closed(), HopClose.NORMAL),
        (Busy(BusyWait(1)), HopClose.BUSY),
        (OverCap(), HopClose.OVER_CAP),
        (PastDeadline(), HopClose.PAST_DEADLINE),
        (Refused(refusal(RefusalCode.UNAUTHORIZED)), HopClose.SERVICE_FAILED),
        (Malformed(), HopClose.SERVICE_FAILED),
        (Cut(), HopClose.SERVICE_FAILED),
        (Unreachable(), HopClose.SERVICE_FAILED),
    ],
)
def test_a_session_outcome_reaches_the_app_unchanged_and_the_browser_as_its_code(
    ends: HearingOutcome, close: HopClose
) -> None:
    browser = _Browser([])

    ended = asyncio.run(_hop(browser, _Session(ends=ends)))

    assert ended == ends
    assert browser.closed_with == [close]


def test_the_apps_end_signal_ends_the_hop_and_leaves_the_session() -> None:
    browser = _Browser([])
    session = _Session()
    app_ended = asyncio.Event()
    app_ended.set()

    ended = asyncio.run(_hop(browser, session, app_ended=app_ended))

    assert ended == AppEnded()
    assert session.left
    assert browser.closed_with == [HopClose.NORMAL]


def _app_ended(*, before_the_call: bool) -> asyncio.Event:
    app_ended = asyncio.Event()
    if before_the_call:
        app_ended.set()
    return app_ended


@pytest.mark.parametrize(
    "before_the_call",
    [
        pytest.param(True, id="set-before-the-call"),
        pytest.param(False, id="set-as-the-frame-arrives"),
    ],
)
@pytest.mark.parametrize(
    "frame",
    [
        pytest.param(_binary(1), id="a-frame"),
        pytest.param(_text(), id="a-text-frame"),
        pytest.param(_binary(HOP_FRAME_BYTES + 1), id="a-frame-over-the-limit"),
    ],
)
def test_a_frame_received_after_the_apps_end_is_not_handed_to_the_session(
    frame: Mapping[str, object], *, before_the_call: bool
) -> None:
    app_ended = _app_ended(before_the_call=before_the_call)
    browser = _Browser([frame], None if before_the_call else app_ended)
    session = _Session()

    ended = asyncio.run(_hop(browser, session, app_ended=app_ended))

    assert ended == AppEnded()
    assert session.sent == []
    assert browser.closed_with == [HopClose.NORMAL]


def test_a_frame_received_before_the_apps_end_is_still_handed_to_the_session() -> None:
    app_ended = asyncio.Event()
    browser = _Browser([_binary(1), _binary(2)], app_ended)
    session = _Session()

    ended = asyncio.run(_hop(browser, session, app_ended=app_ended))

    assert ended == AppEnded()
    assert session.sent == [b"\0"]


@pytest.mark.parametrize(
    "before_the_call",
    [
        pytest.param(True, id="set-before-the-call"),
        pytest.param(False, id="set-as-the-event-arrives"),
    ],
)
@pytest.mark.parametrize(
    "event",
    [
        pytest.param(TranscriptDelta(item_id="i", delta="a"), id="a-delta"),
        pytest.param(
            TranscriptCompleted(
                item_id="i",
                transcript=SECRET_WORDS,
                usage=DurationUsage(seconds=1),
                languages=(TranscriptLanguage(code=Language.EN),),
            ),
            id="a-transcript-finishing-late",
        ),
    ],
)
def test_an_event_yielded_after_the_apps_end_is_not_handed_to_the_app(
    event: ServerEvent, *, before_the_call: bool
) -> None:
    app_ended = _app_ended(before_the_call=before_the_call)
    session = _Session([event], ends_app=None if before_the_call else app_ended)
    browser = _Browser([])
    seen, take = _collector()

    async def scenario() -> tuple[RelayOutcome, set[asyncio.Task[object]]]:
        ended = await _hop(browser, session, app_ended=app_ended, on_event=take)
        return ended, asyncio.all_tasks() - {asyncio.current_task()}

    ended, tasks_left = asyncio.run(scenario())

    assert ended == AppEnded()
    assert seen == []
    assert browser.closed_with == [HopClose.NORMAL]
    assert not tasks_left


def test_an_event_yielded_before_the_apps_end_is_still_handed_to_the_app() -> None:
    first = TranscriptDelta(item_id="i", delta="a")
    app_ended = asyncio.Event()
    session = _Session(
        [first, TranscriptDelta(item_id="i", delta="b")], ends_app=app_ended
    )
    seen, take = _collector()
    ended = asyncio.run(_hop(_Browser([]), session, app_ended=app_ended, on_event=take))

    assert ended == AppEnded()
    assert seen == [first]


def test_a_disconnect_in_the_pass_of_the_apps_end_is_the_browser_leaving() -> None:
    app_ended = asyncio.Event()
    browser = _Browser([DISCONNECT], app_ended)

    ended = asyncio.run(_hop(browser, _Session(), app_ended=app_ended))

    assert ended == BrowserLeft()
    assert browser.closed_with == []


def test_the_session_events_go_to_the_app_in_order() -> None:
    events: list[ServerEvent] = [
        TranscriptDelta(item_id="i", delta="a"),
        TranscriptDelta(item_id="i", delta="b"),
    ]
    seen, take = _collector()
    asyncio.run(_hop(_Browser([]), _Session(events, ends=Closed()), on_event=take))

    assert seen == events


def test_a_failure_of_the_apps_event_handling_is_raised_and_leaves_nothing_behind() -> (
    None
):
    session = _Session([TranscriptDelta(item_id="i", delta="a")])

    async def refuse(_: ServerEvent | Reconnected) -> None:
        message = "the app failed"
        raise RuntimeError(message)

    async def scenario() -> set[asyncio.Task[object]]:
        hop = _hop(_Browser([]), session, on_event=refuse)
        with pytest.raises(RuntimeError, match="the app failed"):
            await hop
        return asyncio.all_tasks() - {asyncio.current_task()}

    assert not asyncio.run(scenario())
    assert session.left


def test_a_failure_of_the_token_source_is_raised_from_the_hop_as_it_was() -> None:
    failure = OSError("the source is down")

    async def raises() -> CallerTokens:
        raise failure

    async def scenario() -> None:
        session = HearingSession(
            HearingBounds(
                "http://127.0.0.1:1", deadline_seconds=30, held_limit_bytes=1
            ),
            HearingOpening(raises, (Language.EN,)),
        )
        hop = relay(
            _Browser([]),
            session,
            app_ended=asyncio.Event(),
            on_event=_no_events,
        )
        with pytest.raises(OSError, match="source is down") as raised:
            await hop
        assert raised.value is failure

    asyncio.run(scenario())


def test_a_finished_hop_leaves_no_task_behind() -> None:
    async def scenario() -> set[asyncio.Task[object]]:
        await _hop(_Browser([_text()]), _Session())
        return asyncio.all_tasks() - {asyncio.current_task()}

    assert not asyncio.run(scenario())


def test_no_log_and_no_outcome_carries_heard_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[ServerEvent] = [TranscriptDelta(item_id="i", delta=SECRET_WORDS)]
    caplog.set_level(logging.DEBUG)

    ended = asyncio.run(_hop(_Browser([_text(SECRET_WORDS)]), _Session(events)))

    assert SECRET_WORDS not in caplog.text
    assert SECRET_WORDS not in repr(ended)


def test_the_private_hop_codes_lie_in_the_private_range() -> None:
    private = [code for code in HopClose if code is not HopClose.NORMAL]

    assert private
    left_to_applications_by_rfc_6455 = range(4000, 5000)
    assert all(code in left_to_applications_by_rfc_6455 for code in private)


def test_the_relay_needs_no_starlette_to_be_imported() -> None:
    probe = (
        "import sys, speech_client.relay;"
        "sys.exit('starlette' in sys.modules or 'fastapi' in sys.modules)"
    )

    done = subprocess.run(  # noqa: S603 - a fixed probe of this interpreter
        [sys.executable, "-I", "-c", probe], check=False
    )

    assert done.returncode == 0


async def _never_answers(reader: asyncio.StreamReader, _: object) -> None:
    await reader.read()


@contextlib.asynccontextmanager
async def _stalled_service() -> AsyncGenerator[tuple[str, asyncio.Event]]:
    """A service that reads the first frame, then stops reading and never pings."""
    opened = asyncio.Event()
    released = asyncio.Event()

    async def stalls(connection: ServerConnection) -> None:
        await connection.recv()
        opened.set()
        connection.transport.pause_reading()
        await released.wait()

    async with serve(
        stalls, "127.0.0.1", 0, close_timeout=0.2, ping_interval=None
    ) as server:
        try:
            yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}", opened
        finally:
            released.set()


def _stalled_hop(
    service_url: str,
    app_ended: asyncio.Event,
    browser: _Browser | None = None,
    opening_seconds: float = OPENING_SECONDS,
) -> Coroutine[None, None, RelayOutcome]:
    session = HearingSession(
        HearingBounds(
            service_url,
            deadline_seconds=30,
            held_limit_bytes=1,
            opening_seconds=opening_seconds,
        ),
        HearingOpening(fixed_tokens, (Language.EN,)),
    )
    return relay(
        browser or _Browser([]),
        session,
        app_ended=app_ended,
        on_event=_no_events,
    )


def test_a_hop_cut_while_the_service_stalls_leaves_nothing_to_wait_for() -> None:
    async def scenario() -> None:
        async with _stalled_service() as (service_url, opened):
            app_ended = asyncio.Event()
            hop = asyncio.create_task(_stalled_hop(service_url, app_ended))
            await opened.wait()
            app_ended.set()
            await asyncio.wait({hop}, timeout=0.1)
            hop.cancel()
            await asyncio.wait({hop}, timeout=1)
            assert hop.done()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())


def test_a_caller_timeout_before_the_hop_ends_aborts_a_stalled_service() -> None:
    async def scenario() -> float:
        async with _stalled_service() as (service_url, opened):
            hop = asyncio.create_task(_stalled_hop(service_url, asyncio.Event()))
            await opened.wait()
            started = time.monotonic()
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.2):
                    await hop
            elapsed = time.monotonic() - started
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return elapsed

    assert asyncio.run(scenario()) < well_before(CLOSE_TIMEOUT_SECONDS)


@pytest.mark.parametrize("yields_before_cancel", range(31))
def test_a_cancel_at_any_moment_after_the_apps_end_signal_returns_at_once(
    yields_before_cancel: int,
) -> None:
    elapsed = asyncio.run(
        seconds_to_cancel_after_end(
            _stalled_service(), _stalled_hop, yields_before_cancel
        )
    )

    assert elapsed < well_before(CLOSE_TIMEOUT_SECONDS)


@pytest.mark.parametrize("stall", ["handshake", "first-event"])
def test_a_service_that_does_not_open_ends_the_hop_with_the_service_failed_close(
    stall: str,
) -> None:
    async def scenario() -> tuple[RelayOutcome, list[int], float]:
        browser = _Browser([])
        async with contextlib.AsyncExitStack() as stack:
            if stall == "handshake":
                server = await stack.enter_async_context(
                    await asyncio.start_server(_never_answers, "127.0.0.1", 0)
                )
                url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            else:
                url, _ = await stack.enter_async_context(_stalled_service())
            started = time.monotonic()
            outcome = await asyncio.wait_for(
                _stalled_hop(url, asyncio.Event(), browser, STALLED_OPENING_SECONDS),
                CLOSE_TIMEOUT_SECONDS,
            )
            return outcome, browser.closed_with, time.monotonic() - started

    outcome, closed_with, elapsed = asyncio.run(scenario())

    assert outcome == Unreachable()
    assert closed_with == [HopClose.SERVICE_FAILED]
    assert elapsed < well_before(CLOSE_TIMEOUT_SECONDS)


class _SlowClose(_Browser):
    """A browser whose close hangs until released.

    It records what the session's outcome was as it was handed its code.
    """

    def __init__(self, session: HearingSession) -> None:
        super().__init__([])
        self._session = session
        self.outcome_at_close: HearingOutcome | None = None
        self.closing = asyncio.Event()
        self.released = asyncio.Event()

    async def close(self, code: int) -> None:
        self.outcome_at_close = self._session.outcome
        await super().close(code)
        self.closing.set()
        await self.released.wait()


async def _hold_marked_audio(
    session: HearingSession, connections: list[ClientConnection]
) -> None:
    """Fill the session's transport, then leave marked chunks held behind it."""
    await flood_until_paused(session, connections)
    for _ in range(HELD_CHUNKS):
        session.send(MARKED_CHUNK)


async def _read_again(deaf: DeafPeer) -> None:
    """Let `deaf` read, until the connection ends or every marked chunk is there."""
    deaf.reads_again.set()
    await asyncio.to_thread(
        wait_until,
        lambda: (
            deaf.closed.is_set() or audio_sent(deaf).count(MARKED_CHUNK) == HELD_CHUNKS
        ),
    )


def test_audio_held_when_the_hop_ends_is_not_written_while_the_browser_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connections = tap_connections(monkeypatch)

    async def scenario() -> tuple[RelayOutcome, _SlowClose, int]:
        app_ended = asyncio.Event()
        opened = asyncio.Event()

        async def on_event(event: ServerEvent | Reconnected) -> None:
            if isinstance(event, SessionCreated):
                opened.set()

        deaf = DeafPeer()
        async with serving_in_loop(deaf) as (origin, _):
            session = session_to(
                origin,
                SessionScenario(deadline_seconds=30, held_limit_bytes=1024 * 1024),
            )
            browser = _SlowClose(session)
            async with asyncio.timeout(10):
                hop = asyncio.create_task(
                    relay(browser, session, app_ended=app_ended, on_event=on_event)
                )
                await opened.wait()
                await _hold_marked_audio(session, connections)
                app_ended.set()
                await browser.closing.wait()
                await _read_again(deaf)
                browser.released.set()
                ended = await hop
            return ended, browser, audio_sent(deaf).count(MARKED_CHUNK)

    ended, browser, arrived = asyncio.run(scenario())

    assert ended == AppEnded()
    assert browser.closed_with == [HopClose.NORMAL]
    assert browser.outcome_at_close is None
    assert arrived == 0


def test_audio_held_when_a_cancel_ends_the_hop_is_not_written_while_the_app_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connections = tap_connections(monkeypatch)

    async def scenario() -> tuple[bool, int]:
        opened = asyncio.Event()
        cleaning = asyncio.Event()
        cleaned = asyncio.Event()

        async def on_event(event: ServerEvent | Reconnected) -> None:
            if isinstance(event, SessionCreated):
                opened.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleaning.set()
                    await cleaned.wait()

        deaf = DeafPeer()
        async with serving_in_loop(deaf) as (origin, _):
            session = session_to(
                origin,
                SessionScenario(deadline_seconds=30, held_limit_bytes=1024 * 1024),
            )
            async with asyncio.timeout(10):
                hop = asyncio.create_task(
                    relay(
                        _Browser([]),
                        session,
                        app_ended=asyncio.Event(),
                        on_event=on_event,
                    )
                )
                await opened.wait()
                await _hold_marked_audio(session, connections)
                hop.cancel()
                await cleaning.wait()
                await _read_again(deaf)
                cleaned.set()
                await asyncio.wait({hop})
                await deaf.closed.wait()
            return hop.cancelled(), audio_sent(deaf).count(MARKED_CHUNK)

    assert asyncio.run(scenario()) == (True, 0)
