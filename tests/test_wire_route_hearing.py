"""POST /v1/audio/transcriptions: who may hear, what is refused, the bounded decode."""

import asyncio
import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Unpack

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.status import (
    HTTP_200_OK,
    HTTP_400_BAD_REQUEST,
    HTTP_401_UNAUTHORIZED,
    HTTP_403_FORBIDDEN,
    HTTP_413_CONTENT_TOO_LARGE,
    HTTP_422_UNPROCESSABLE_CONTENT,
    HTTP_429_TOO_MANY_REQUESTS,
    HTTP_503_SERVICE_UNAVAILABLE,
)

from speech_client.wire import (
    AUTHENTICATE_HEADER,
    MODEL,
    RETRY_AFTER_HEADER,
    TRANSCRIPTIONS_PATH,
    Language,
    RefusalCode,
    VoiceId,
    token_headers,
)
from speech_service.config import Settings
from speech_service.control import create_control_app
from tests.support.elapsed_support import well_before
from tests.support.hear_support import (
    HEARD_TEXT,
    WAIT_SECONDS,
    CountedLease,
    FakeHearing,
    transcribe,
)
from tests.support.identity_support import (
    MINTING,
    OTHER_MINTING,
    altered,
    callers_of_two_apps,
    valid_headers,
    valid_tokens,
)
from tests.support.log_support import log_field
from tests.support.speak_support import (
    app_over,
    assert_call_refusal,
    assert_refusal,
    gate_is_free,
    post_speech,
    speak_body,
    synthesis_gate,
)
from tests.support.tone_support import recording
from tests.support.transcription_support import (
    MULTIPART,
    hear_call,
    hear_runtime,
    hearing_gate_is_free,
    hearing_gate_is_taken,
    multipart_body,
    post_recording,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from speech_service.admission_gate import Lease
    from speech_service.service import Runtime
    from tests.support.speak_support import SpeakCall, WireSettings

SHORT_WAIT_SECONDS = 0.2
UNREADABLE_FORM = "the form cannot be read"
ENGLISH = {"model": MODEL, "language": Language.EN.value}


def _client(
    engine: FakeHearing | None = None, **settings: Unpack[WireSettings]
) -> TestClient:
    return TestClient(app_over(hear_runtime(engine or FakeHearing()), **settings))


def _valid() -> bytes:
    return multipart_body(file=recording())


def test_a_recording_is_answered_with_its_text() -> None:
    """WIRE-02, WIRE-37: a recording is answered with its text."""
    response = post_recording(_client(), _valid())

    assert response.status_code == HTTP_200_OK
    assert response.json() == {"text": HEARD_TEXT}


def test_a_registered_app_with_no_hearing_key_hears_a_recording() -> None:
    """WIRE-29, WIRE-114: every registered app hears; its table holds no hearing key."""
    callers = callers_of_two_apps()
    app = create_control_app(Settings(), hear_runtime(FakeHearing()), callers)

    response = post_recording(
        TestClient(app), _valid(), valid_headers(minting=OTHER_MINTING)
    )

    assert response.status_code == HTTP_200_OK
    assert response.json() == {"text": HEARD_TEXT}


def test_a_recording_without_a_language_is_heard_as_german() -> None:
    """WIRE-34: a recording without a language is heard as german."""
    engine = FakeHearing()

    post_recording(_client(engine), _valid())

    assert [languages for _, languages in engine.heard] == [(Language.DE,)]


def test_a_recording_is_heard_in_the_language_asked_for() -> None:
    """WIRE-34: a recording is heard in the language asked for."""
    engine = FakeHearing()

    post_recording(_client(engine), multipart_body(ENGLISH, recording()))

    assert [languages for _, languages in engine.heard] == [(Language.EN,)]


@pytest.mark.parametrize(
    ("fields", "param"),
    [
        ({"model": MODEL, "language": "fr"}, "language"),
        ({"model": MODEL, "response_format": "text"}, "response_format"),
        ({"model": MODEL, "temperature": "0"}, None),
        ({"model": "whisper-1"}, "model"),
        ({"model": "speech-runtime"}, "model"),
        ({}, "model"),
    ],
    ids=[
        "other-language",
        "other-format",
        "unknown-field",
        "other-model",
        "model-speech-runtime",
        "no-model",
    ],
)
def test_a_form_that_is_not_the_one_shape_is_refused_without_a_decode(
    fields: dict[str, str], param: str | None
) -> None:
    """WIRE-31, WIRE-33, WIRE-34, WIRE-35, WIRE-36: another form shape is refused."""
    engine = FakeHearing()

    response = post_recording(_client(engine), multipart_body(fields, recording()))

    assert_refusal(
        response, HTTP_422_UNPROCESSABLE_CONTENT, RefusalCode.INVALID_REQUEST, param
    )
    assert engine.heard == []


@pytest.mark.parametrize(
    ("body", "param"),
    [
        (multipart_body(), "file"),
        (b"not a multipart body", "file"),
        (b"", "file"),
    ],
    ids=["no-file", "malformed", "empty"],
)
def test_a_request_without_a_recording_is_refused_as_the_file(
    body: bytes, param: str
) -> None:
    """WIRE-32, WIRE-46: a request without a recording is refused as the file."""
    response = post_recording(_client(), body)

    assert_refusal(
        response, HTTP_422_UNPROCESSABLE_CONTENT, RefusalCode.INVALID_REQUEST, param
    )


def test_a_recording_that_is_not_audio_is_refused_as_the_file() -> None:
    """WIRE-45: a recording that is not audio is refused as the file."""
    engine = FakeHearing()

    response = post_recording(_client(engine), multipart_body(file=b"not sound" * 99))

    assert_refusal(
        response, HTTP_422_UNPROCESSABLE_CONTENT, RefusalCode.INVALID_REQUEST, "file"
    )
    assert engine.heard == []


def test_a_recording_longer_than_the_length_cap_is_too_large_and_never_heard() -> None:
    """WIRE-42: a recording longer than the length cap is too large and never heard."""
    engine = FakeHearing()
    client = _client(engine, max_recording_seconds=0.25)

    response = post_recording(client, multipart_body(file=recording(seconds=0.5)))

    assert_refusal(response, HTTP_413_CONTENT_TOO_LARGE, RefusalCode.TOO_LARGE, "file")
    assert engine.heard == []


def _hold_the_decode(runtime: Runtime) -> None:
    assert runtime.hearing.gate.try_acquire() is not None


@pytest.mark.parametrize(
    ("body", "engine", "settings", "arrange"),
    [
        pytest.param(b"not a multipart body", FakeHearing(), {}, None, id="malformed"),
        pytest.param(_valid(), None, {}, None, id="hearing-unavailable"),
        pytest.param(
            _valid(),
            FakeHearing(),
            {"hearing_max_waiting_requests": 0},
            _hold_the_decode,
            id="capacity-full",
        ),
        pytest.param(
            _valid(), FakeHearing(), {"max_recording_bytes": 1}, None, id="too-large"
        ),
    ],
)
def test_a_caller_without_tokens_is_told_so_before_anything_else(
    body: bytes,
    engine: FakeHearing | None,
    settings: WireSettings,
    arrange: Callable[[Runtime], None] | None,
) -> None:
    """WIRE-29, WIRE-30, WIRE-97: a caller without tokens is told so first."""
    runtime = hear_runtime(engine)
    if arrange is not None:
        arrange(runtime)
    client = TestClient(app_over(runtime, **settings))

    response = post_recording(client, body, headers={})

    assert_refusal(response, HTTP_401_UNAUTHORIZED, RefusalCode.UNAUTHORIZED, None)
    assert response.headers[AUTHENTICATE_HEADER] == "Bearer"


@pytest.mark.parametrize(
    ("engine", "headers", "reason"),
    [
        (FakeHearing(), {}, RefusalCode.UNAUTHORIZED),
        (None, None, RefusalCode.UNAVAILABLE),
    ],
    ids=["unauthorized", "unavailable"],
)
def test_a_refused_transcription_writes_a_line_with_its_reason(
    caplog: pytest.LogCaptureFixture,
    engine: FakeHearing | None,
    headers: dict[str, str] | None,
    reason: RefusalCode,
) -> None:
    caplog.set_level(logging.INFO)
    client = TestClient(app_over(hear_runtime(engine)))

    post_recording(client, multipart_body(), headers=headers)

    (line,) = (r for r in caplog.records if r.getMessage() == "transcription.refused")
    assert log_field(line, "reason", str) == reason.value


def test_a_person_outside_the_service_group_is_forbidden() -> None:
    """WIRE-15, WIRE-98: a person outside the service group is forbidden."""
    tokens = valid_tokens()
    headers = token_headers(
        replace(
            tokens,
            person_token=altered(tokens.person_token, {"groups": [MINTING.app_group]}),
        )
    )

    response = post_recording(_client(), _valid(), headers)

    assert_refusal(response, HTTP_403_FORBIDDEN, RefusalCode.FORBIDDEN, None)


@pytest.mark.parametrize("chunked", [False, True], ids=["declared", "chunked"])
def test_a_body_over_the_byte_cap_is_too_large_before_it_is_parsed(
    *, chunked: bool
) -> None:
    """WIRE-41: a body over the byte cap is too large before it is parsed."""
    engine = FakeHearing()
    unparseable = b"x" * 4096
    content: bytes | Iterator[bytes] = (
        iter([unparseable[:2048], unparseable[2048:]]) if chunked else unparseable
    )

    response = _client(engine, max_recording_bytes=1024).post(
        TRANSCRIPTIONS_PATH,
        content=content,
        headers={"content-type": MULTIPART, **valid_headers()},
    )

    assert_refusal(response, HTTP_413_CONTENT_TOO_LARGE, RefusalCode.TOO_LARGE, None)
    assert engine.heard == []


@pytest.mark.parametrize(
    ("cap_beyond_body", "status"),
    [(0, HTTP_200_OK), (-1, HTTP_413_CONTENT_TOO_LARGE)],
    ids=["at-the-cap", "one-byte-over"],
)
def test_a_body_of_exactly_the_byte_cap_is_read_and_one_byte_more_is_not(
    cap_beyond_body: int, status: int
) -> None:
    """WIRE-41: a body of exactly the byte cap is read and one byte more is not."""
    body = _valid()

    response = post_recording(
        _client(max_recording_bytes=len(body) + cap_beyond_body), body
    )

    assert response.status_code == status


def test_the_route_answers_the_wrong_version_before_anything_else() -> None:
    """WIRE-95: the route answers the wrong version before anything else."""
    response = _client().post("/v2/audio/transcriptions", content=_valid())

    assert_refusal(
        response, HTTP_400_BAD_REQUEST, RefusalCode.UNSUPPORTED_VERSION, None
    )


def test_without_a_hearing_model_hearing_is_unavailable_and_speaking_works() -> None:
    """WIRE-40, WIRE-103: without a hearing model hearing is unavailable."""
    runtime = hear_runtime(None)
    client = TestClient(app_over(runtime))

    transcription = post_recording(client, _valid())
    speech = post_speech(client, speak_body(VoiceId.THORSTEN))

    assert_refusal(
        transcription, HTTP_503_SERVICE_UNAVAILABLE, RefusalCode.UNAVAILABLE, None
    )
    assert speech.status_code == HTTP_200_OK


def test_a_request_that_finds_the_decode_taken_waits_then_is_told_to_retry_after() -> (
    None
):
    """WIRE-43, WIRE-102: a request finding the decode taken waits, then busy."""
    runtime = hear_runtime(FakeHearing())
    client = TestClient(app_over(runtime, hearing_busy_wait_seconds=SHORT_WAIT_SECONDS))
    _hold_the_decode(runtime)

    response = post_recording(client, _valid())

    assert_refusal(response, HTTP_429_TOO_MANY_REQUESTS, RefusalCode.BUSY, None)
    assert int(response.headers[RETRY_AFTER_HEADER]) >= 1


def test_a_request_beyond_the_waiting_places_is_told_busy_at_once() -> None:
    """WIRE-43, WIRE-102: a request beyond the waiting places is told busy at once."""

    async def scenario() -> tuple[FakeHearing, SpeakCall, float]:
        engine = FakeHearing(hold=True)
        app = app_over(
            hear_runtime(engine),
            hearing_busy_wait_seconds=WAIT_SECONDS,
            hearing_max_waiting_requests=0,
        )
        running = hear_call(app)
        await asyncio.to_thread(engine.entered.wait, WAIT_SECONDS)
        beyond = hear_call(app)
        await beyond.status()
        engine.release.set()
        await asyncio.gather(running.finish(), beyond.finish())
        return engine, beyond, beyond.started_after

    engine, beyond, answered_after = asyncio.run(scenario())

    assert_call_refusal(beyond, HTTP_429_TOO_MANY_REQUESTS, RefusalCode.BUSY, None)
    assert answered_after < well_before(WAIT_SECONDS)
    assert engine.most_concurrent == 1


def test_a_malformed_form_waits_for_the_decode_and_frees_it_for_the_one_behind() -> (
    None
):
    """WIRE-47: a malformed form waits for the decode like any request."""

    async def scenario() -> tuple[bool, int, int]:
        runtime = hear_runtime(FakeHearing())
        app = app_over(runtime, hearing_busy_wait_seconds=WAIT_SECONDS)
        held = runtime.hearing.gate.try_acquire()
        assert held is not None
        malformed = hear_call(app, b"not a multipart body")
        behind = hear_call(app)
        await asyncio.sleep(SHORT_WAIT_SECONDS)
        answered_while_held = malformed.status_code != 0
        held.close()
        await asyncio.gather(malformed.finish(), behind.finish())
        return answered_while_held, malformed.status_code, behind.status_code

    answered_while_held, malformed_status, behind_status = asyncio.run(scenario())

    assert not answered_while_held
    assert malformed_status == HTTP_422_UNPROCESSABLE_CONTENT
    assert behind_status == HTTP_200_OK


def test_an_error_in_the_parse_frees_the_decode_for_the_next_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable_form(*_args: object, **_kwargs: object) -> None:
        raise OSError(UNREADABLE_FORM)

    async def scenario() -> tuple[bool, int]:
        runtime = hear_runtime(FakeHearing())
        app = app_over(runtime)
        with monkeypatch.context() as broken:
            broken.setattr(Request, "form", unreadable_form)
            failing = hear_call(app)
            with pytest.raises(OSError, match=UNREADABLE_FORM):
                await failing.finish()
        free_again = hearing_gate_is_free(runtime)
        next_one = hear_call(app)
        await next_one.finish()
        return free_again, next_one.status_code

    free_again, next_status = asyncio.run(scenario())

    assert free_again
    assert next_status == HTTP_200_OK


def test_speaking_and_hearing_run_side_by_side_each_under_its_own_bound() -> None:
    """WIRE-21: speaking and hearing run side by side each under its own bound."""

    async def scenario() -> tuple[int, int]:
        engine = FakeHearing(hold=True)
        runtime = hear_runtime(engine)
        app = app_over(runtime, hearing_max_waiting_requests=0, max_waiting_requests=0)
        hearing = hear_call(app)
        await asyncio.to_thread(engine.entered.wait, WAIT_SECONDS)
        speaking = await asyncio.to_thread(
            post_speech, TestClient(app), speak_body(VoiceId.THORSTEN)
        )
        engine.release.set()
        await hearing.finish()
        return speaking.status_code, hearing.status_code

    speaking_status, hearing_status = asyncio.run(scenario())

    assert (speaking_status, hearing_status) == (HTTP_200_OK, HTTP_200_OK)


def test_a_held_synthesis_does_not_refuse_a_recording() -> None:
    """WIRE-21: a held synthesis does not refuse a recording."""
    runtime = hear_runtime(FakeHearing())
    held = synthesis_gate(runtime).try_acquire()
    assert held is not None
    client = TestClient(app_over(runtime, max_waiting_requests=0))

    response = post_recording(client, _valid())

    assert response.status_code == HTTP_200_OK


def test_a_held_decode_does_not_refuse_speaking() -> None:
    """WIRE-21: a held decode does not refuse speaking."""
    runtime = hear_runtime(FakeHearing())
    _hold_the_decode(runtime)
    client = TestClient(app_over(runtime, hearing_max_waiting_requests=0))

    response = post_speech(client, speak_body(VoiceId.THORSTEN))

    assert response.status_code == HTTP_200_OK


@pytest.mark.parametrize(
    "fail_transcription",
    [
        pytest.param(True, id="failed-decode"),
        pytest.param(False, id="served"),
    ],
)
def test_a_finished_request_leaves_the_decode_free(*, fail_transcription: bool) -> None:
    """WIRE-44: a finished request leaves the decode free."""
    engine = FakeHearing()
    engine.fail_transcription = fail_transcription
    runtime = hear_runtime(engine)

    post_recording(TestClient(app_over(runtime)), _valid())

    assert hearing_gate_is_free(runtime)
    assert gate_is_free(runtime)


def test_a_failed_decode_is_unavailable() -> None:
    """WIRE-40, WIRE-103: a failed decode is unavailable."""
    engine = FakeHearing()
    engine.fail_transcription = True

    response = post_recording(_client(engine), _valid())

    assert_refusal(
        response, HTTP_503_SERVICE_UNAVAILABLE, RefusalCode.UNAVAILABLE, None
    )


def test_the_decode_is_held_until_the_engine_returns_though_the_caller_left() -> None:
    """WIRE-44: the decode is held until the engine returns though the caller left."""

    async def scenario() -> tuple[bool, Lease | None]:
        engine = FakeHearing(hold=True)
        runtime = hear_runtime(engine)
        call = hear_call(app_over(runtime))
        await asyncio.to_thread(engine.entered.wait, WAIT_SECONDS)
        call.task.cancel()
        await asyncio.gather(call.task, return_exceptions=True)
        held_after_leaving = runtime.hearing.gate.try_acquire() is None
        engine.release.set()
        deadline = time.monotonic() + WAIT_SECONDS
        return held_after_leaving, await runtime.hearing.gate.acquire(deadline, 1)

    held_after_leaving, served_after_return = asyncio.run(scenario())

    assert held_after_leaving
    assert served_after_return is not None


@pytest.mark.parametrize("fails", [False, True], ids=["heard", "failed"])
def test_no_log_record_holds_the_heard_text(
    caplog: pytest.LogCaptureFixture, *, fails: bool
) -> None:
    engine = FakeHearing()
    engine.fail_transcription = fails
    caplog.set_level(logging.DEBUG)

    post_recording(_client(engine), _valid())

    assert HEARD_TEXT not in caplog.text


def test_a_file_request_cancelled_before_its_decode_starts_frees_the_gate() -> None:
    async def scenario() -> tuple[bool, bool]:
        engine = FakeHearing(hold=True)
        runtime = hear_runtime(engine)
        blocking = runtime.hearing.submit(CountedLease().lease, transcribe)
        await asyncio.to_thread(engine.entered.wait, WAIT_SECONDS)
        call = hear_call(app_over(runtime))
        await hearing_gate_is_taken(runtime)
        call.task.cancel()
        await asyncio.gather(call.task, return_exceptions=True)
        engine.release.set()
        await asyncio.wrap_future(blocking)
        return hearing_gate_is_free(runtime), len(engine.heard) == 1

    gate_is_free, decoded_only_the_blocker = asyncio.run(scenario())

    assert gate_is_free
    assert decoded_only_the_blocker
