"""WS /v1/realtime?intent=transcription: who may upgrade, what is refused, a session."""

import asyncio
import json
import logging
import re
from dataclasses import replace
from typing import TYPE_CHECKING, Unpack

import pytest
from fastapi.testclient import TestClient
from logline.testing import configured
from starlette.status import (
    HTTP_200_OK,
    HTTP_400_BAD_REQUEST,
    HTTP_401_UNAUTHORIZED,
    HTTP_403_FORBIDDEN,
    HTTP_404_NOT_FOUND,
    HTTP_422_UNPROCESSABLE_CONTENT,
    HTTP_429_TOO_MANY_REQUESTS,
    HTTP_503_SERVICE_UNAVAILABLE,
)
from starlette.testclient import WebSocketDenialResponse, WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from proof_minting import PERSON_SECONDS, WORKLOAD_SECONDS
from speech_client.realtime_wire import (
    AudioCommitted,
    ErrorEvent,
    ItemCreated,
    ServerEvent,
    SessionCreated,
    SessionUpdated,
    SpeechStarted,
    SpeechSustained,
    SpeechSustainedFrom,
    SustainedSpeech,
    TranscriptCompleted,
    TranscriptFailed,
)
from speech_client.wire import (
    AUTHENTICATE_HEADER,
    REALTIME_PATH,
    RETRY_AFTER_HEADER,
    Language,
    RefusalCode,
    token_headers,
)
from speech_service.config import Settings
from speech_service.control import create_control_app
from tests.support.detector_support import end_of_window
from tests.support.hear_support import HEARD_TEXT, WAIT_SECONDS, FakeHearing
from tests.support.identity_support import (
    MINTING,
    OTHER_MINTING,
    Clocks,
    altered,
    callers_of_two_apps,
    callers_over,
    valid_headers,
    valid_tokens,
)
from tests.support.live_support import (
    append,
    audio,
    commit,
    read_event,
    samples,
    sustain_from,
    update,
    windows,
)
from tests.support.log_support import log_field
from tests.support.speak_support import app_over, assert_refusal_body
from tests.support.tone_support import recording
from tests.support.transcription_support import (
    hear_runtime,
    hearing_gate_is_free,
    multipart_body,
    post_recording,
)

if TYPE_CHECKING:
    from starlette.types import Message, Scope

    from tests.support.speak_support import WireSettings

pytestmark = pytest.mark.integration

URL = f"{REALTIME_PATH}?intent=transcription"


def _received(socket: WebSocketTestSession) -> ServerEvent:
    return read_event(socket.receive_text())


def _client(
    engine: FakeHearing | None = None, **settings: Unpack[WireSettings]
) -> TestClient:
    return TestClient(app_over(hear_runtime(engine or FakeHearing()), **settings))


def _denied(
    client: TestClient, url: str = URL, headers: dict[str, str] | None = None
) -> WebSocketDenialResponse:
    sent = valid_headers() if headers is None else headers
    connection = client.websocket_connect(url, headers=sent)
    with pytest.raises(WebSocketDenialResponse) as denial:
        connection.__enter__()
    return denial.value


def _assert_denied(
    denial: WebSocketDenialResponse, status: int, code: RefusalCode, param: str | None
) -> None:
    assert_refusal_body(denial.status_code, denial.json(), status, code, param)


def test_a_session_hears_a_committed_turn_and_ends_when_the_client_leaves() -> None:
    """WIRE-03, WIRE-48, WIRE-55, WIRE-56, WIRE-63: a session hears a committed turn."""
    with _client().websocket_connect(URL, headers=valid_headers()) as socket:
        assert isinstance(_received(socket), SessionCreated)
        socket.send_text(update("en"))
        assert isinstance(_received(socket), SessionUpdated)
        socket.send_text(append(audio(0.5)))
        socket.send_text(commit())
        events = [_received(socket) for _ in range(4)]

    assert [type(event) for event in events] == [
        SpeechStarted,
        AudioCommitted,
        ItemCreated,
        TranscriptCompleted,
    ]
    completed = events[-1]
    assert isinstance(completed, TranscriptCompleted)
    assert completed.transcript == HEARD_TEXT
    assert [spoken.code for spoken in completed.languages] == [Language.EN]


def test_the_ask_for_sustained_speech_its_echo_and_its_event_travel_the_route() -> None:
    """WIRE-171, WIRE-172, WIRE-174: a session that asks gets the event."""
    # The resampler holds back the last samples, so a silent window follows.
    thirteen_windows = windows(13) + windows(1, 0)
    with _client().websocket_connect(URL, headers=valid_headers()) as socket:
        assert isinstance(_received(socket), SessionCreated)
        socket.send_text(update(sustained_speech={"duration_ms": 400}))
        echo = _received(socket)
        socket.send_text(append(thirteen_windows))
        opened = _received(socket)
        sustained = _received(socket)

    assert isinstance(echo, SessionUpdated)
    assert echo.session.audio.input.sustained_speech == SustainedSpeech(duration_ms=400)
    assert isinstance(opened, SpeechStarted)
    assert isinstance(sustained, SpeechSustained)
    assert sustained.item_id == opened.item_id
    assert sustained.audio_end_ms == 13 * 32


# Odd chunks of the browser's 24 kHz audio: 3004 samples are 125 whole milliseconds
# and a sixth of one, the rest bring the voice to 1166 ms.
ODD_CHUNKS_BEFORE_THE_MOMENT = (1001, 2003)
ODD_CHUNKS_AFTER_THE_MOMENT = (7001, 9999, 8003)
APPENDED_MS = 125


def _asked_and_fed_odd_chunks(socket: WebSocketTestSession) -> None:
    assert isinstance(_received(socket), SessionCreated)
    socket.send_text(update(sustained_speech={"duration_ms": 200}))
    assert isinstance(_received(socket), SessionUpdated)
    for size in ODD_CHUNKS_BEFORE_THE_MOMENT:
        socket.send_text(append(samples(size)))


def test_a_moment_and_its_event_travel_the_route_over_odd_chunks() -> None:
    """WIRE-49, WIRE-59, WIRE-176, WIRE-177: a moment at the appended audio stands."""
    with _client().websocket_connect(URL, headers=valid_headers()) as socket:
        _asked_and_fed_odd_chunks(socket)
        socket.send_text(sustain_from(from_ms=APPENDED_MS))
        for size in ODD_CHUNKS_AFTER_THE_MOMENT:
            socket.send_text(append(samples(size)))
        socket.send_text(append(windows(1, 0)))
        opened, sustained, moment = (_received(socket) for _ in range(3))

    assert isinstance(opened, SpeechStarted)
    assert isinstance(sustained, SpeechSustained)
    assert isinstance(moment, SpeechSustainedFrom)
    assert moment.item_id == opened.item_id
    assert moment.from_ms == APPENDED_MS
    # Seven windows begin at or after 125 ms: the first at 128 ms, the last ends at 352.
    assert moment.audio_end_ms == end_of_window(10)


def test_a_session_runs_on_after_both_tokens_expire_and_a_new_upgrade_is_refused() -> (
    None
):
    """WIRE-97, WIRE-140: the tokens count at the upgrade only."""
    clocks = Clocks()
    client = TestClient(
        create_control_app(
            Settings(), hear_runtime(FakeHearing()), callers_over(clocks=clocks)
        )
    )
    headers = valid_headers(clocks.wall)

    with client.websocket_connect(URL, headers=headers) as socket:
        assert isinstance(_received(socket), SessionCreated)
        clocks.advance(max(WORKLOAD_SECONDS, PERSON_SECONDS) + 1)
        socket.send_text(append(audio(0.5)))
        socket.send_text(commit())
        events = [_received(socket) for _ in range(4)]

    completed = events[-1]
    assert isinstance(completed, TranscriptCompleted)
    assert completed.transcript == HEARD_TEXT
    _assert_denied(
        _denied(client, headers=headers),
        HTTP_401_UNAUTHORIZED,
        RefusalCode.UNAUTHORIZED,
        None,
    )


def test_a_session_with_a_set_echoes_it_and_names_the_language_of_each_item() -> None:
    """WIRE-57, WIRE-75, WIRE-135, WIRE-136: the set is echoed, each item names one."""
    engine = FakeHearing()
    engine.heard_in = Language.EN
    with _client(engine).websocket_connect(URL, headers=valid_headers()) as socket:
        _received(socket)
        socket.send_text(update(None, languages=["de", "en"]))
        updated = _received(socket)
        socket.send_text(append(audio(0.5)))
        socket.send_text(commit())
        events = [_received(socket) for _ in range(4)]

    assert isinstance(updated, SessionUpdated)
    transcription = updated.session.audio.input.transcription
    assert transcription.languages == (Language.DE, Language.EN)
    assert transcription.language is None
    completed = events[-1]
    assert isinstance(completed, TranscriptCompleted)
    assert [spoken.code for spoken in completed.languages] == [Language.EN]
    assert [languages for _, languages in engine.heard] == [(Language.DE, Language.EN)]


def _first_turn_bytes(**settings: Unpack[WireSettings]) -> int:
    """The audio the first heard turn holds for two bursts of speech 0.8 s apart."""
    engine = FakeHearing()
    with _client(engine, **settings).websocket_connect(
        URL, headers=valid_headers()
    ) as socket:
        _received(socket)
        for message in (audio(0.5), audio(0.8, 0), audio(0.5), audio(2.5, 0)):
            socket.send_text(append(message))
        while not isinstance(_received(socket), TranscriptCompleted):
            pass
    return engine.heard[0][0]


def test_a_live_turn_ends_after_the_configured_silence_and_not_the_default() -> None:
    """WIRE-148: the configured silence decides where a live turn ends."""
    ended_by_default = _first_turn_bytes()

    ended_by_setting = _first_turn_bytes(live_silence_seconds=2.0)

    assert ended_by_setting > ended_by_default


def _completed_per_turn(
    engine: FakeHearing, setup: str, *heard_in: Language | None
) -> list[TranscriptCompleted]:
    """The `completed` event of one committed turn for each entry of `heard_in`."""
    completed: list[TranscriptCompleted] = []
    with _client(engine).websocket_connect(URL, headers=valid_headers()) as socket:
        _received(socket)
        socket.send_text(setup)
        _received(socket)
        for language in heard_in:
            engine.heard_in = language
            socket.send_text(append(audio(0.5)))
            socket.send_text(commit())
            (*_, last) = (_received(socket) for _ in range(4))
            assert isinstance(last, TranscriptCompleted)
            completed.append(last)
    return completed


def test_two_turns_of_a_set_are_each_heard_in_their_own_language() -> None:
    """WIRE-135: each ended turn is heard in one language of the set."""
    setup = update(None, languages=["de", "en"])

    completed = _completed_per_turn(FakeHearing(), setup, Language.DE, Language.EN)

    assert [[spoken.code for spoken in event.languages] for event in completed] == [
        [Language.DE],
        [Language.EN],
    ]


def test_an_empty_transcript_still_names_the_one_language_it_was_decoded_in() -> None:
    """WIRE-136: `languages` is never empty, an empty transcript included."""
    setup = update(None, languages=["en", "de"])

    (completed,) = _completed_per_turn(FakeHearing(text=""), setup, None)

    assert completed.transcript == ""
    assert [spoken.code for spoken in completed.languages] == [Language.EN]


def test_a_failed_item_and_the_error_name_no_language() -> None:
    """WIRE-136: only a completed item carries `languages`."""
    engine = FakeHearing()
    engine.fail_transcription = True
    with _client(engine).websocket_connect(URL, headers=valid_headers()) as socket:
        _received(socket)
        socket.send_text(update(None, languages=["de", "en"]))
        _received(socket)
        socket.send_text(append(audio(0.5)))
        socket.send_text(commit())
        ended = [_received(socket) for _ in range(5)]

    assert [type(event) for event in ended[-2:]] == [TranscriptFailed, ErrorEvent]


def test_a_registered_app_with_no_hearing_key_opens_a_live_session() -> None:
    """WIRE-48, WIRE-114: every registered app opens a session without a hearing key."""
    callers = callers_of_two_apps()
    client = TestClient(
        create_control_app(Settings(), hear_runtime(FakeHearing()), callers)
    )

    with client.websocket_connect(
        URL, headers=valid_headers(minting=OTHER_MINTING)
    ) as socket:
        assert isinstance(_received(socket), SessionCreated)


def _with_null_languages(message: str) -> str:
    parsed = json.loads(message)
    parsed["session"]["audio"]["input"]["transcription"]["languages"] = None
    return json.dumps(parsed)


@pytest.mark.parametrize(
    ("setup", "param"),
    [
        pytest.param(update("fr"), "language", id="language-fr"),
        pytest.param(update("de", languages=["de"]), "languages", id="both"),
        pytest.param(update(None, languages=["de", "de"]), "languages", id="duplicate"),
        pytest.param(update(None, languages=[]), "languages", id="empty"),
        pytest.param(
            update(None, languages=["de", "fr"]), "languages.1", id="fr-in-set"
        ),
        pytest.param(
            _with_null_languages(update(None, languages=[])),
            "languages",
            id="null-languages",
        ),
        pytest.param(
            update(model="speech-runtime"), "model", id="model-speech-runtime"
        ),
    ],
)
def test_a_setup_outside_the_one_transcription_shape_ends_the_session_with_an_error(
    setup: str, param: str
) -> None:
    """WIRE-56, WIRE-57, WIRE-58, WIRE-77: a setup outside the shape is refused."""
    with _client().websocket_connect(URL, headers=valid_headers()) as socket:
        _received(socket)
        socket.send_text(setup)
        error = _received(socket)
        assert isinstance(error, ErrorEvent)
        with pytest.raises(WebSocketDisconnect):
            socket.receive_text()

    assert error.error.code == RefusalCode.INVALID_REQUEST
    assert error.error.param == f"session.audio.input.transcription.{param}"


def test_a_caller_without_tokens_is_told_so_before_anything_else() -> None:
    """WIRE-50, WIRE-51, WIRE-97: a caller without tokens is told so first."""
    runtime = hear_runtime(None)
    assert runtime.hearing.open_session(1)
    client = TestClient(app_over(runtime, max_hearing_sessions=1))

    denial = _denied(client, headers={})

    _assert_denied(denial, HTTP_401_UNAUTHORIZED, RefusalCode.UNAUTHORIZED, None)
    assert denial.headers[AUTHENTICATE_HEADER] == "Bearer"


def test_a_person_outside_the_service_group_is_forbidden() -> None:
    """WIRE-51, WIRE-98: a person outside the service group is forbidden."""
    tokens = valid_tokens()
    headers = token_headers(
        replace(
            tokens,
            person_token=altered(tokens.person_token, {"groups": [MINTING.app_group]}),
        )
    )

    denial = _denied(_client(), headers=headers)

    _assert_denied(denial, HTTP_403_FORBIDDEN, RefusalCode.FORBIDDEN, None)


@pytest.mark.parametrize(
    ("url", "status", "code", "param"),
    [
        (
            "/v2/realtime?intent=transcription",
            HTTP_400_BAD_REQUEST,
            RefusalCode.UNSUPPORTED_VERSION,
            None,
        ),
        ("/v1/elsewhere", HTTP_404_NOT_FOUND, RefusalCode.NOT_FOUND, None),
        (
            REALTIME_PATH,
            HTTP_422_UNPROCESSABLE_CONTENT,
            RefusalCode.INVALID_REQUEST,
            "intent",
        ),
        (
            f"{REALTIME_PATH}?intent=conversation",
            HTTP_422_UNPROCESSABLE_CONTENT,
            RefusalCode.INVALID_REQUEST,
            "intent",
        ),
    ],
    ids=["wrong-version", "no-such-path", "no-intent", "other-intent"],
)
def test_an_upgrade_that_is_not_the_one_route_is_denied(
    url: str, status: int, code: RefusalCode, param: str | None
) -> None:
    """WIRE-51, WIRE-53, WIRE-96: an upgrade that is not the one route is denied."""
    _assert_denied(_denied(_client(), url), status, code, param)


def test_hearing_that_is_unavailable_denies_the_upgrade() -> None:
    """WIRE-51, WIRE-103: hearing that is unavailable denies the upgrade."""
    client = TestClient(app_over(hear_runtime(None)))

    _assert_denied(
        _denied(client),
        HTTP_503_SERVICE_UNAVAILABLE,
        RefusalCode.UNAVAILABLE,
        None,
    )


def test_a_session_beyond_the_bound_is_denied_as_busy_until_one_leaves() -> None:
    """WIRE-52, WIRE-119: a session beyond the bound is denied as busy."""
    client = _client(max_hearing_sessions=1)

    with client.websocket_connect(URL, headers=valid_headers()) as first:
        _received(first)
        denial = _denied(client)
    with client.websocket_connect(URL, headers=valid_headers()) as again:
        reopened = _received(again)

    _assert_denied(denial, HTTP_429_TOO_MANY_REQUESTS, RefusalCode.BUSY, None)
    assert int(denial.headers[RETRY_AFTER_HEADER]) >= 1
    assert isinstance(reopened, SessionCreated)


def test_a_recording_is_heard_while_a_live_session_sits_idle() -> None:
    """WIRE-54: an idle session holds its place only, never the decode."""
    engine = FakeHearing()
    client = _client(engine, hearing_busy_wait_seconds=0)

    with client.websocket_connect(URL, headers=valid_headers()) as idle:
        _received(idle)
        response = post_recording(client, multipart_body(file=recording()))

    assert response.status_code == HTTP_200_OK
    assert response.json() == {"text": HEARD_TEXT}
    assert len(engine.heard) == 1


def _upgrade_scope() -> Scope:
    return {
        "type": "websocket",
        "path": REALTIME_PATH,
        "query_string": b"intent=transcription",
        "headers": [
            (name.lower().encode(), value.encode())
            for name, value in valid_headers().items()
        ],
        "subprotocols": [],
    }


def test_a_session_cancelled_twice_frees_its_place_and_hears_no_final() -> None:
    engine = FakeHearing()
    runtime = hear_runtime(engine)
    app = app_over(runtime, max_hearing_sessions=1)
    messages = [
        {"type": "websocket.connect"},
        {"type": "websocket.receive", "text": append(audio(0.5))},
        {"type": "websocket.receive", "text": commit()},
    ]

    async def scenario() -> bool:
        inbox: asyncio.Queue[Message] = asyncio.Queue()
        for message in messages:
            inbox.put_nowait(message)
        accepted = asyncio.Event()
        waiting_for_the_client = asyncio.Event()
        serving: asyncio.Task[None] | None = None

        async def receive() -> Message:
            if inbox.empty():
                waiting_for_the_client.set()
            try:
                return await inbox.get()
            except asyncio.CancelledError:
                assert serving is not None
                asyncio.get_running_loop().call_soon(serving.cancel)
                raise

        async def send(message: Message) -> None:
            if message["type"] == "websocket.accept":
                accepted.set()

        running_decode = runtime.hearing.gate.try_acquire()
        assert running_decode is not None
        serving = asyncio.create_task(app(_upgrade_scope(), receive, send))
        async with asyncio.timeout(WAIT_SECONDS):
            await accepted.wait()
            await waiting_for_the_client.wait()
        serving.cancel()
        with pytest.raises(asyncio.CancelledError):
            await serving
        running_decode.close()
        return hearing_gate_is_free(runtime)

    gate_was_free_for_the_next_job = asyncio.run(scenario())

    assert runtime.hearing.open_session(1) is not None
    assert gate_was_free_for_the_next_job


def test_a_refused_upgrade_writes_a_session_line_with_its_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)

    _denied(_client(), headers={})

    (line,) = [r for r in caplog.records if r.getMessage() == "session.refused"]
    assert log_field(line, "reason", str) == RefusalCode.UNAUTHORIZED.value


_CALLERS_TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
_CALLERS_TRACEPARENT = f"00-{_CALLERS_TRACE_ID}-00f067aa0ba902b7-01"
_MALFORMED_TRACEPARENT = "00-not-a-traceparent-01"
_FRESH_TRACE_ID = f"(?!{_CALLERS_TRACE_ID})[0-9a-f]{{32}}"


def _written_lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _session_lines(written: list[dict[str, object]]) -> list[dict[str, object]]:
    return [line for line in written if line["event"] == "session.refused"]


def test_a_refused_upgrade_writes_its_session_line_in_the_callers_trace(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """WIRE-149: a refused upgrade joins the caller's trace."""
    with configured("speech"):
        _denied(_client(), headers={"traceparent": _CALLERS_TRACEPARENT})

    (line,) = _session_lines(_written_lines(capsys))
    assert line["trace_id"] == _CALLERS_TRACE_ID


@pytest.mark.parametrize(
    ("sent", "expected_trace_id"),
    [
        (_CALLERS_TRACEPARENT, re.escape(_CALLERS_TRACE_ID)),
        (_MALFORMED_TRACEPARENT, _FRESH_TRACE_ID),
    ],
    ids=["a-valid-value", "a-malformed-value"],
)
def test_a_session_writes_its_own_line_in_the_upgrades_trace_or_a_fresh_one(
    sent: str, expected_trace_id: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """WIRE-149: a session joins the upgrade's trace; a malformed value starts one."""
    headers = {**valid_headers(), "traceparent": sent}
    with (
        configured("speech"),
        _client().websocket_connect(URL, headers=headers) as socket,
    ):
        assert isinstance(_received(socket), SessionCreated)
        socket.send_text("not an event")
        assert isinstance(_received(socket), ErrorEvent)

    (line,) = _session_lines(_written_lines(capsys))
    assert re.fullmatch(expected_trace_id, str(line["trace_id"]))


def test_a_malformed_traceparent_on_the_upgrade_logs_no_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """WIRE-149: a malformed value starts a fresh trace and logs no error."""
    headers = {**valid_headers(), "traceparent": _MALFORMED_TRACEPARENT}
    with (
        configured("speech"),
        _client().websocket_connect(URL, headers=headers) as socket,
    ):
        assert isinstance(_received(socket), SessionCreated)

    levels = {line["level"] for line in _written_lines(capsys)}
    assert levels.isdisjoint({"error", "critical"})


def test_a_runtime_that_began_to_shut_down_reports_not_ready_and_refuses_new_work() -> (
    None
):
    """WIRE-103, WIRE-124, WIRE-129, WIRE-144: the drain refuses new work."""
    runtime = hear_runtime(FakeHearing())
    client = TestClient(app_over(runtime))
    runtime.begin_shutdown()

    health = client.get("/health").json()
    denial = _denied(client)
    transcription = post_recording(client, multipart_body(file=recording()))

    assert health["speaking"]["ready"] is False
    assert health["hearing"]["ready"] is False
    assert denial.status_code == HTTP_503_SERVICE_UNAVAILABLE
    assert_refusal_body(
        transcription.status_code,
        transcription.json(),
        HTTP_503_SERVICE_UNAVAILABLE,
        RefusalCode.UNAVAILABLE,
        None,
    )
