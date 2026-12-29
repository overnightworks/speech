"""The fake's own contract: a request the wire does not allow fails the exit.

The fake's answers are proven where they are used, through the speaking calls
(`test_voice_preference.py`, `test_speak.py`, `test_speak_events.py`) and the
hearing calls (`test_hearing*.py`, `test_utterances*.py`).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import socket
import threading
from http import HTTPStatus
from http.client import HTTPConnection
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest
from websockets.exceptions import (
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidStatus,
)
from websockets.frames import CloseCode
from websockets.sync.client import connect

from packages.client.tests.support.hearing_support import ENDS_IN_ORDER, session_to
from packages.client.tests.support.reconnect_support import (
    ANSWERS_THEN_DRAINS,
    outcome_from_answers,
    visits_and_outcome,
)
from speech_client.hearing import Closed
from speech_client.realtime_wire import (
    AudioAppend,
    ErrorEvent,
    parse_server_event,
    session_update,
)
from speech_client.speak import Cut, SpeakingBounds, speak_stream
from speech_client.testing import (
    AudioAnswer,
    FakeSpeechService,
    NoAnswer,
    OffWireRequestError,
    RefusalAnswer,
    SayText,
    ServedSession,
    SessionAnswer,
    TakeAudio,
    UpgradeAsked,
    health_offering,
    wait_until,
)
from speech_client.wire import (
    CONTENT_TYPE_HEADER,
    HEALTH_PATH,
    REALTIME_PATH,
    SPEECH_PATH,
    CallerTokens,
    Health,
    Language,
    RefusalCode,
    ResponseFormat,
    Speech,
    VoiceId,
    refusal,
    speech_request_body,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Collection

    from websockets.sync.client import ClientConnection

    from speech_client.hearing import HearingOutcome
    from speech_client.realtime_wire import ServerEvent

PLANTED_HEADER_VALUE = "a-value-the-fake-must-not-repeat"
SPEECH = Speech("Hallo", VoiceId.THORSTEN)
TOKENS = CallerTokens("workload-token", "person-token")
OTHER_LOOPBACK_ADDRESS = "127.0.0.2"


def _ask(origin: str, method: str, path: str, body: bytes | None) -> tuple[int, bytes]:
    """The status and body the fake answers `method` `path` with."""
    connection = HTTPConnection(urlsplit(origin).netloc)
    try:
        connection.request(
            method, path, body, headers={"X-Planted": PLANTED_HEADER_VALUE}
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("method", "path", "body", "named"),
    [
        pytest.param("GET", "/nowhere", None, {"GET /nowhere"}, id="unknown-route"),
        pytest.param(
            "POST",
            SPEECH_PATH,
            b"{}",
            {"model", "input", "voice", "response_format"},
            id="speech-body-that-is-no-request",
        ),
        pytest.param(
            "POST",
            SPEECH_PATH,
            b'{"%s": 1}' % PLANTED_HEADER_VALUE.encode(),
            {"extra_forbidden"},
            id="speech-body-with-an-undeclared-key",
        ),
    ],
)
def test_a_request_the_wire_does_not_allow_is_answered_400_and_fails_the_exit(
    method: str, path: str, body: bytes | None, named: Collection[str]
) -> None:
    fake = FakeSpeechService()

    answered: tuple[int, bytes] | None = None
    with pytest.raises(ExceptionGroup) as failed, fake:
        answered = _ask(fake.origin, method, path, body)

    assert answered == (HTTPStatus.BAD_REQUEST, b"")
    (defect,) = failed.value.exceptions
    assert isinstance(defect, OffWireRequestError)
    assert all(name in str(defect) for name in named)
    assert PLANTED_HEADER_VALUE not in str(defect)
    address = urlsplit(fake.origin)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection((address.hostname, address.port))


def test_an_off_wire_request_whose_client_has_left_still_fails_the_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def peer_gone(_writer: asyncio.StreamWriter) -> None:
        raise ConnectionResetError

    monkeypatch.setattr(asyncio.StreamWriter, "drain", peer_gone)
    fake = FakeSpeechService()

    with pytest.raises(ExceptionGroup) as failed, fake:
        _ask(fake.origin, "GET", "/nowhere", None)

    (defect,) = failed.value.exceptions
    assert isinstance(defect, OffWireRequestError)


def test_the_exit_stops_the_fake_while_a_client_holds_an_unfinished_request() -> None:
    fake = FakeSpeechService()

    with socket.socket() as silent, fake:
        address = urlsplit(fake.origin)
        silent.connect((address.hostname, address.port))
        silent.sendall(b"GET /health HTTP/1.1\r\n")
        _ask(fake.origin, "GET", HEALTH_PATH, None)


def test_the_fake_listens_on_the_loopback_address_only() -> None:
    with FakeSpeechService() as fake:
        port = urlsplit(fake.origin).port

        with (
            pytest.raises(ConnectionRefusedError),
            socket.create_connection((OTHER_LOOPBACK_ADDRESS, port)),
        ):
            pass


def test_records_and_queued_answers_carry_over_between_entries() -> None:
    fake = FakeSpeechService()
    fake.answer_health(
        health_offering((VoiceId.RYAN,)), health_offering((VoiceId.KERSTIN,))
    )

    with fake:
        first = _ask(fake.origin, "GET", HEALTH_PATH, None)
    with fake:
        second = _ask(fake.origin, "GET", HEALTH_PATH, None)

    assert [Health.model_validate_json(body) for _, body in (first, second)] == [
        health_offering((VoiceId.RYAN,)),
        health_offering((VoiceId.KERSTIN,)),
    ]
    assert len(fake.health_requests) == len((first, second))


def _raw_answer(origin: str, sent: bytes) -> bytes:
    """Everything the fake answers `sent` with, read to the end of the answer."""
    address = urlsplit(origin)
    with socket.create_connection((address.hostname, address.port)) as peer:
        peer.sendall(sent)
        peer.shutdown(socket.SHUT_WR)
        return peer.makefile("rb").read()


@pytest.mark.parametrize(
    "sent",
    [
        pytest.param(
            b"GET /health HTTP/1.1\r\nContent-Length: many\r\n\r\n",
            id="a-length-that-is-no-number",
        ),
        pytest.param(
            b"GET /health HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
            id="a-negative-length",
        ),
        pytest.param(
            b"GET /health HTTP/1.1\r\nX-Long: " + b"a" * (64 * 1024) + b"\r\n\r\n",
            id="a-head-over-64-kib",
        ),
    ],
)
def test_a_head_the_fake_cannot_read_is_answered_400_and_fails_the_exit(
    sent: bytes,
) -> None:
    fake = FakeSpeechService()

    answered: bytes | None = None
    with pytest.raises(ExceptionGroup) as failed, fake:
        answered = _raw_answer(fake.origin, sent)

    assert answered is not None
    assert answered.startswith(b"HTTP/1.1 400 ")
    (defect,) = failed.value.exceptions
    assert isinstance(defect, OffWireRequestError)


_REALTIME_GET = f"GET {REALTIME_PATH} HTTP/1.1\r\nHost: x\r\n".encode()
_REALTIME_TARGET = f"{REALTIME_PATH}?intent=transcription"


@pytest.mark.parametrize(
    "sent",
    [
        pytest.param(_REALTIME_GET + b"\r\n", id="no-upgrade-headers"),
        pytest.param(
            _REALTIME_GET
            + b"Connection: Upgrade\r\nUpgrade: websocket\r\n"
            + b"Sec-WebSocket-Key: "
            + base64.b64encode(bytes(16))
            + b"\r\n"
            + b"Sec-WebSocket-Version: 7\r\n\r\n",
            id="a-version-no-server-speaks",
        ),
    ],
)
def test_a_realtime_request_that_is_no_upgrade_fails_the_exit(sent: bytes) -> None:
    fake = FakeSpeechService()

    answered: bytes | None = None
    with pytest.raises(ExceptionGroup) as failed, fake:
        answered = _raw_answer(fake.origin, sent)

    assert answered is not None
    assert not answered.startswith(b"HTTP/1.1 101 ")
    assert fake.sessions == ()
    (defect,) = failed.value.exceptions
    assert isinstance(defect, OffWireRequestError)


def _client_to(fake: FakeSpeechService) -> ClientConnection:
    address = f"ws://{urlsplit(fake.origin).netloc}{_REALTIME_TARGET}"
    return connect(address, open_timeout=5)


def _close_code_after_sending(
    fake: FakeSpeechService, frame: str | bytes
) -> int | None:
    """The code the fake closes a session with when the client sends `frame`."""
    with _client_to(fake) as client:
        client.send(frame)
        with pytest.raises(ConnectionClosedError) as closed:
            client.recv(timeout=5)
    return closed.value.rcvd.code if closed.value.rcvd else None


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param(PLANTED_HEADER_VALUE, id="text-that-is-no-json"),
        pytest.param(
            f'{{"type": "input_audio_buffer.commit", "{PLANTED_HEADER_VALUE}": 1}}',
            id="an-undeclared-key",
        ),
        pytest.param(
            b'{"type": "input_audio_buffer.commit"}', id="a-binary-client-event"
        ),
        pytest.param(b"\xff\xfe", id="binary-that-is-no-utf-8"),
    ],
)
def test_a_frame_that_is_no_client_event_closes_the_session_and_fails_the_exit(
    frame: str | bytes,
) -> None:
    fake = FakeSpeechService()

    code: int | None = None
    with pytest.raises(ExceptionGroup) as failed, fake:
        code = _close_code_after_sending(fake, frame)

    assert code == CloseCode.POLICY_VIOLATION
    assert fake.sessions[0].frames == ((frame,) if isinstance(frame, str) else ())
    (defect,) = failed.value.exceptions
    assert isinstance(defect, OffWireRequestError)
    assert PLANTED_HEADER_VALUE not in str(defect)


def _answer_to_append(fake: FakeSpeechService, audio: str) -> tuple[ServerEvent, int]:
    """The event and the close code the fake answers an append of `audio` with."""
    append = AudioAppend(type="input_audio_buffer.append", audio=audio)
    with _client_to(fake) as client:
        client.send(session_update((Language.DE,)))
        client.recv(timeout=5)
        client.send(append.model_dump_json())
        said = parse_server_event(str(client.recv(timeout=5)))
        with pytest.raises(ConnectionClosedOK) as closed:
            client.recv(timeout=5)
    assert closed.value.rcvd is not None
    return said, closed.value.rcvd.code


@pytest.mark.parametrize(
    "audio",
    [
        pytest.param(PLANTED_HEADER_VALUE, id="invalid-base64"),
        pytest.param("\u00e4", id="non-ascii-text"),
        pytest.param(
            base64.b64encode(b"\x01\x00\x02").decode(), id="an-odd-byte-count"
        ),
    ],
)
def test_an_audio_append_that_is_no_pcm16_ends_the_session_and_fails_the_exit(
    audio: str,
) -> None:
    """WIRE-60: the service answers `error` for the audio and closes normally."""
    fake = FakeSpeechService()

    said: ServerEvent | None = None
    closed: int | None = None
    with pytest.raises(ExceptionGroup) as failed, fake:
        said, closed = _answer_to_append(fake, audio)

    assert isinstance(said, ErrorEvent)
    assert (said.error.code, said.error.param) == (RefusalCode.INVALID_REQUEST, "audio")
    assert closed == CloseCode.NORMAL_CLOSURE
    (defect,) = failed.value.exceptions
    assert isinstance(defect, OffWireRequestError)
    assert audio not in str(defect)


def test_a_hold_before_the_first_chunk_leaves_the_status_and_headers_out() -> None:
    """WIRE-90: the 200 and its headers leave while the body is held."""
    answer = AudioAnswer(held_before=0)
    body = speech_request_body(SPEECH, ResponseFormat.WAV)

    with FakeSpeechService() as fake:
        fake.answer_speech(answer)
        connection = HTTPConnection(urlsplit(fake.origin).netloc, timeout=5)
        try:
            connection.request("POST", SPEECH_PATH, body)
            response = connection.getresponse()
            head = (
                response.status,
                response.getheader("Transfer-Encoding"),
                response.getheader(CONTENT_TYPE_HEADER),
            )
            fake.release()
            sent = response.read()
        finally:
            connection.close()

    assert head == (HTTPStatus.OK, "chunked", ResponseFormat.WAV.media_type)
    assert sent == b"".join(answer.parts)


def test_release_outside_the_context_has_nothing_to_open() -> None:
    fake = FakeSpeechService()
    fake.release()
    with fake:
        pass
    fake.release()


def test_a_held_answer_still_held_at_the_exit_is_cancelled_without_a_defect() -> None:
    fake = FakeSpeechService()
    fake.answer_speech(AudioAnswer(held_before=1))

    with fake:
        stream = speak_stream(
            SpeakingBounds(fake.origin, deadline_seconds=5, cap_bytes=1024),
            SPEECH,
            TOKENS,
        )
        next(stream)

    assert list(stream) == [Cut()]


def test_an_upgrade_is_recorded_when_its_answer_arrives_and_a_session_with_it() -> None:
    with FakeSpeechService() as fake, _client_to(fake):
        assert [asked.target for asked in fake.upgrades] == [_REALTIME_TARGET]
        assert [session.asked for session in fake.sessions] == list(fake.upgrades)


def test_a_refused_upgrade_leaves_only_its_record() -> None:
    with FakeSpeechService() as fake:
        fake.answer_upgrades(RefusalAnswer(refusal(RefusalCode.UNAVAILABLE)))

        with pytest.raises(InvalidStatus):
            _client_to(fake)

        assert len(fake.upgrades) == 1
        assert fake.sessions == ()


def test_a_client_that_closes_mid_session_is_no_defect() -> None:
    with FakeSpeechService() as fake:
        with _client_to(fake) as client:
            client.send(session_update((Language.DE,)))
            wait_until(lambda: fake.sessions[0].frames)
        wait_until(lambda: fake.sessions[0].closed)


def test_say_text_sends_its_frames_verbatim_and_in_order() -> None:
    frames = ("not json", '{"type": "no.such.event"}', "")
    with FakeSpeechService() as fake:
        fake.answer_upgrades(SessionAnswer(SayText(*frames), opens=False))
        with _client_to(fake) as client:
            client.send(session_update((Language.DE,)))
            said = tuple(client.recv(timeout=5) for _ in frames)

    assert said == frames


def test_a_step_still_pending_at_the_exit_is_cancelled_without_a_defect() -> None:
    fake = FakeSpeechService()
    fake.answer_upgrades(SessionAnswer(TakeAudio(chunks=1)))

    with contextlib.ExitStack() as clients, fake:
        client = clients.enter_context(_client_to(fake))
        client.send(session_update((Language.DE,)))
        wait_until(lambda: fake.sessions[0].frames)

    assert fake.sessions[0].closed


def test_a_held_close_reply_finishes_the_apps_close_only_once_released() -> None:
    async def scenario() -> tuple[bool, HearingOutcome | None]:
        with FakeSpeechService() as fake:
            session = session_to(fake.origin)
            await session.__aenter__()
            await anext(session.events())
            fake.sessions[0].hold_close_reply()
            closing = asyncio.create_task(session.__aexit__(None, None, None))
            finished_while_held, _ = await asyncio.wait({closing}, timeout=0.3)
            fake.sessions[0].hold_close_reply(held=False)
            await closing
            return bool(finished_while_held), session.outcome

    finished_while_held, outcome = asyncio.run(scenario())

    assert not finished_while_held
    assert outcome == Closed()


def test_an_upgrade_answered_with_no_answer_ends_the_first_opening_cut() -> None:
    assert outcome_from_answers(NoAnswer()) == Cut()


def test_an_upgrade_answered_with_no_answer_spends_one_reconnect_attempt() -> None:
    visits, ended = visits_and_outcome(ANSWERS_THEN_DRAINS, NoAnswer(), ENDS_IN_ORDER)

    assert (visits, ended) == (3, Closed())


def test_a_close_reply_held_before_the_connection_arrives_fails_nothing() -> None:
    async def scenario() -> list[object]:
        failures: list[object] = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: failures.append(context)
        )
        session = ServedSession(UpgradeAsked({}, "/"), threading.Lock())
        session.hold_close_reply()
        await asyncio.sleep(0)
        return failures

    assert asyncio.run(scenario()) == []
