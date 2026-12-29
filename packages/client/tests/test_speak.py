"""The speaking call against the fake service and a raw listener.

The fake answers what the wire allows: a refusal, a busy with its wait, the
request recorded, audio in any chunking and a stream cut after audio. Every other
case is a raw listener's: an answer the real service never sends.
"""

from __future__ import annotations

import math
import socket
import struct
import time
from contextlib import nullcontext
from dataclasses import replace
from itertools import repeat
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from logline import current_traceparent, unit_trace
from logline.testing import configured
from pydantic import ValidationError

from packages.client.tests.support.chunk_support import spoken
from packages.client.tests.support.elapsed_support import well_before
from packages.client.tests.support.http_support import chunk, head
from packages.client.tests.support.kernel_support import (
    address_of,
    connect_times_out,
    reads_time_out,
    resolves_to,
)
from speech_client import hearing as hearing_module
from speech_client import speak as speak_module
from speech_client import utterances as utterances_module
from speech_client import voice_preference as voice_preference_module
from speech_client._speech_stream import request_headers, speech_chunks
from speech_client._transport import body_pieces, exchange_stream
from speech_client.origin import origin_of
from speech_client.speak import (
    Busy,
    Cut,
    Finished,
    Malformed,
    OverCap,
    PastDeadline,
    Refused,
    SpeakingBounds,
    Spoken,
    SpokenChunk,
    Unreachable,
    speak,
    speak_stream,
)
from speech_client.testing import (
    SAMPLE_RATE,
    AudioAnswer,
    FakeSpeechService,
    RefusalAnswer,
    Sentence,
)
from speech_client.voice_preference import (
    SpeechWithPreference,
    speak_stream_with_preference,
)
from speech_client.wav_framing import (
    DATA_TAG,
    FMT_TAG,
    RIFF_TAG,
    STREAMING_DATA_SIZE,
    WAVE_TAG,
)
from speech_client.wav_head import wav_header
from speech_client.wire import (
    RETRY_AFTER_HEADER,
    SPEECH_PATH,
    TRACEPARENT_HEADER,
    VOICES,
    CallerTokens,
    Language,
    RefusalCode,
    ResponseFormat,
    Speech,
    VoiceId,
    refusal,
    speech_request_body,
    speech_request_headers,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    import threading
    from collections.abc import Callable, Iterator
    from http.client import HTTPConnection
    from types import ModuleType

    from packages.client.tests.support.kernel_support import Address
    from speech_client.speak import SpeakOutcome, SpeakStreamItem
    from speech_client.wire import RequestField
    from support.listener_support import Answer, RawListener

VOICE = VoiceId.THORSTEN
WORKLOAD_TOKEN = "workload-token"
PERSON_TOKEN = "person-token"
DEADLINE_SECONDS = 0.5
# How long a dripping server holds the call: the long wait a deadline must cut short.
HOLD_SECONDS = 30.0
GENEROUS_DEADLINE_SECONDS = 30.0
CAP_BYTES = 1024 * 1024
DRIP_SECONDS = 0.02
# A wav `POST /v1/audio/speech` of image v2026.11.14.6 over fake engines, one voice.
RELEASED_SPEAK_WAV = (
    Path(__file__).parent
    / "fixtures"
    / "released_answers"
    / "v2026.11.14.6"
    / "speak.wav"
)


# An address reserved for documentation, which no network routes.
_DOCUMENTATION_HOST = "192.0.2.1"

SPEECH = Speech("Hallo", VOICE)
TOKENS = CallerTokens(WORKLOAD_TOKEN, PERSON_TOKEN)


def _bounds(
    base_url: str,
    *,
    deadline_seconds: float = GENEROUS_DEADLINE_SECONDS,
    cap_bytes: int = CAP_BYTES,
) -> SpeakingBounds:
    return SpeakingBounds(base_url, deadline_seconds, cap_bytes)


def _speak(
    service: SpeakingBounds,
    speech: Speech = SPEECH,
    *,
    response_format: ResponseFormat = ResponseFormat.WAV,
    traceparent: str | None = None,
) -> SpeakOutcome:
    return speak(
        service,
        speech,
        TOKENS,
        response_format=response_format,
        traceparent=traceparent,
    )


def test_a_port_nothing_listens_on_is_unreachable(refused_url: str) -> None:
    assert _speak(_bounds(refused_url)) == Unreachable()


@pytest.mark.parametrize(
    "options",
    [
        {"deadline_seconds": 0},
        {"deadline_seconds": -1},
        {"deadline_seconds": math.nan},
        {"deadline_seconds": math.inf},
        {"deadline_seconds": 1e12},
        {"cap_bytes": 0},
        {"cap_bytes": -1},
        {"cap_bytes": math.nan},
    ],
    ids=str,
)
def test_a_defect_of_the_caller_raises(options: dict[str, float]) -> None:
    bounds = replace(_bounds("http://127.0.0.1:1"), **options)
    (name,) = options

    with pytest.raises(ValueError, match=rf"{name} must be above 0"):
        _speak(bounds)
    with pytest.raises(ValueError, match=rf"{name} must be above 0"):
        speak_stream(bounds, SPEECH, TOKENS)


@pytest.mark.parametrize(
    "origin",
    [
        "https://127.0.0.1:1",
        "http://127.0.0.1:1/v1",
        "127.0.0.1:1",
        "http://:1",
        "http://made-up-user:made-up-password@127.0.0.1:1",
        "http://127.0.0.1\r\n:1",
        "http://127.0.0.1:made-up-port",
        "http://127.0.0.1\u200b:1",
    ],
)
def test_an_origin_that_is_not_plain_http_without_a_path_raises(
    origin: str,
) -> None:
    bounds = _bounds(origin)

    with pytest.raises(ValueError, match=r"origin must be"):
        _speak(bounds)
    with pytest.raises(ValueError, match=r"origin must be"):
        speak_stream(bounds, SPEECH, TOKENS)


# What the raw listener answers.


_WAV_HEAD = head("200 OK", "Content-Type: audio/wav", "Transfer-Encoding: chunked")
_OGG_HEAD = head("200 OK", "Content-Type: audio/ogg", "Transfer-Encoding: chunked")
_WAV_BODY = b"".join(AudioAnswer().parts)
_OGG_BODY = b"OggS\0\0\0\0"
_HEADER = wav_header(SAMPLE_RATE)


def _refusal_response(
    status: str,
    code: RefusalCode,
    *headers: str,
    padding: int = 0,
    param: RequestField | None = None,
) -> bytes:
    body = refusal(code, param).model_dump_json().encode() + b" " * padding
    return head(status, f"Content-Length: {len(body)}", *headers) + body


def _sends_then_drips(raw: bytes, drip: bytes) -> Answer:
    def answer(connection: socket.socket, stopped: threading.Event) -> None:
        connection.sendall(raw)
        for _ in range(round(HOLD_SECONDS / DRIP_SECONDS)):
            if stopped.wait(DRIP_SECONDS):
                return
            connection.sendall(drip)

    return answer


def _resets(connection: socket.socket, stopped: threading.Event) -> None:
    del stopped
    connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))


def _closes(connection: socket.socket, stopped: threading.Event) -> None:
    del connection, stopped


@pytest.mark.parametrize(
    ("raw", "drip"),
    [
        pytest.param(b"HTTP/1.1 200 OK\r\n", b"X", id="inside-a-header-line"),
        pytest.param(_WAV_HEAD, b"1", id="inside-a-chunk-size-line"),
        pytest.param(_WAV_HEAD + b"ffff\r\n" + _WAV_BODY, b"\0", id="inside-a-chunk"),
    ],
)
def test_a_server_that_drips_cannot_hold_the_call_past_the_deadline(
    raw: bytes, drip: bytes, raw_listener: RawListener
) -> None:
    """WIRE-179: the deadline bounds the whole call, not each read."""
    with raw_listener(_sends_then_drips(raw, drip)) as (base_url, _):
        began = time.monotonic()
        outcome = _speak(_bounds(base_url, deadline_seconds=DEADLINE_SECONDS))

    assert outcome == PastDeadline()
    assert time.monotonic() - began < well_before(HOLD_SECONDS)


@pytest.mark.parametrize(
    ("module", "exported"),
    [
        pytest.param(
            speak_module,
            {
                "Spoken",
                "SpokenChunk",
                "Finished",
                "SpeakStreamItem",
                "speak_stream",
                "Refused",
                "Busy",
                "Cut",
                "PastDeadline",
                "OverCap",
                "Malformed",
                "Unreachable",
                "SpeakOutcome",
                "StreamFailure",
                "speak",
                "CallerTokens",
                "SpeakingBounds",
                "Speech",
            },
            id="speak",
        ),
        pytest.param(
            voice_preference_module,
            {
                "CallerTokens",
                "SpeakingBounds",
                "SpeechWithPreference",
                "SpokenChunk",
                "speak_stream_with_preference",
            },
            id="voice-preference",
        ),
        pytest.param(
            hearing_module,
            {
                "CallerTokens",
                "HearingBounds",
                "HearingOpening",
                "HearingSession",
                "TokenSource",
            },
            id="hearing",
        ),
        pytest.param(
            utterances_module,
            {
                "CallerTokens",
                "HearingBounds",
                "HearingCallbacks",
                "HearingOpening",
                "hear_utterances",
            },
            id="utterances",
        ),
    ],
)
def test_every_public_name_is_exported_from_its_module(
    module: ModuleType, exported: set[str]
) -> None:
    """A type-checked consumer imports the outcomes and records publicly."""
    assert exported <= set(module.__all__)


def test_a_deadline_that_has_passed_before_the_connect_is_past_the_deadline(
    raw_listener: RawListener,
) -> None:
    with raw_listener(_closes) as (base_url, _):
        outcome = _speak(_bounds(base_url, deadline_seconds=1e-9))

    assert outcome == PastDeadline()


@pytest.mark.parametrize(
    ("times_out", "expected"),
    [
        pytest.param(connect_times_out, Unreachable(), id="at-connect-is-unreachable"),
        pytest.param(reads_time_out, Cut(), id="once-connected-is-cut"),
    ],
)
def test_a_timeout_the_network_reports_is_not_the_callers_deadline(
    times_out: Callable[[pytest.MonkeyPatch, Address], None],
    expected: Unreachable | Cut,
    raw_listener: RawListener,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WIRE-179, WIRE-180: a kernel timeout is `Unreachable` at connect, else `Cut`."""
    with raw_listener(_closes) as (base_url, _):
        times_out(monkeypatch, address_of(base_url))
        outcome = _speak(_bounds(base_url))

    assert outcome == expected


def test_a_timeout_the_network_reports_at_connect_tries_the_next_address(
    raw_listener: RawListener, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kernel connect timeout on one address tries the next address."""
    with raw_listener(_WAV_HEAD + chunk(_WAV_BODY) + chunk(b"")) as (base_url, _):
        listener = address_of(base_url)
        silent = (_DOCUMENTATION_HOST, listener[1])
        resolves_to(monkeypatch, silent, listener)
        connect_times_out(monkeypatch, silent)
        outcome = _speak(_bounds(base_url))

    assert outcome == Spoken(_WAV_BODY)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(_resets, id="reset-before-the-status-line"),
        pytest.param(_closes, id="close-before-the-status-line"),
        pytest.param(_WAV_HEAD + chunk(_WAV_BODY), id="close-without-the-end"),
        pytest.param(
            _WAV_HEAD + chunk(_WAV_BODY) + b"0",
            id="close-inside-the-last-chunk-line",
        ),
        pytest.param(
            _WAV_HEAD + chunk(_WAV_BODY) + b"0\r\n",
            id="close-before-the-final-blank-line",
        ),
        pytest.param(
            head("422 Unprocessable Entity", "Content-Length: 500") + b"{",
            id="refusal-shorter-than-its-length",
        ),
    ],
)
def test_an_answer_that_ends_before_it_is_whole_is_cut(
    answer: Answer, raw_listener: RawListener
) -> None:
    """WIRE-90: a missing end is a failed request."""
    with raw_listener(answer) as (base_url, _):
        outcome = _speak(_bounds(base_url))

    assert outcome == Cut()


_CANONICAL = refusal(RefusalCode.INVALID_REQUEST)
_ECHOED = (
    _CANONICAL.model_copy(
        update={
            "error": _CANONICAL.error.model_copy(update={"message": PERSON_TOKEN}),
        },
    )
    .model_dump_json()
    .encode()
)
_BUSY_WITHOUT_WAIT = _refusal_response("429 Too Many Requests", RefusalCode.BUSY)


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(b"not http at all\r\n\r\n", id="bad-status-line"),
        pytest.param(b"HTTP/1.1 200 " + b"a" * 70_000 + b"\r\n", id="line-too-long"),
        pytest.param(
            head("200 OK", *("X-Header: 1",) * 101), id="more-than-100-headers"
        ),
        pytest.param(
            head(
                "200 OK", "Content-Type: application/json", "Transfer-Encoding: chunked"
            )
            + chunk(b"{}")
            + chunk(b""),
            id="200-that-is-not-audio-wav",
        ),
        pytest.param(
            head("200 OK", "Content-Type: audio/wav", "Content-Length: 4") + b"RIFF",
            id="200-that-is-not-chunked",
        ),
        pytest.param(
            head("422 Unprocessable Entity", "Content-Length: 15") + b'{"detail":"no"}',
            id="refusal-outside-the-error-form",
        ),
        pytest.param(
            _refusal_response("401 Unauthorized", RefusalCode.NOT_FOUND),
            id="refusal-whose-code-has-another-status",
        ),
        pytest.param(
            head("422 Unprocessable Entity", f"Content-Length: {len(_ECHOED)}")
            + _ECHOED,
            id="refusal-with-a-message-that-is-not-the-canonical-one",
        ),
        pytest.param(_BUSY_WITHOUT_WAIT, id="429-without-retry-after"),
        pytest.param(
            _refusal_response(
                "429 Too Many Requests", RefusalCode.BUSY, f"{RETRY_AFTER_HEADER}: soon"
            ),
            id="429-with-a-retry-after-that-is-no-number",
        ),
        pytest.param(
            _refusal_response("500 Internal Server Error", RefusalCode.UNAVAILABLE),
            id="a-status-the-wire-does-not-name",
        ),
        pytest.param(
            _refusal_response(
                "422 Unprocessable Entity",
                RefusalCode.INVALID_REQUEST,
                padding=64 * 1024,
            ),
            id="refusal-body-over-64-kib",
        ),
        pytest.param(
            _WAV_HEAD
            + chunk(_WAV_BODY)
            + b"0\r\n"
            + b"X-Trailer: "
            + b"a" * 70_000
            + b"\r\n\r\n",
            id="trailer-line-too-long",
        ),
    ],
)
def test_an_answer_that_breaks_the_wire_is_malformed(
    raw: bytes, raw_listener: RawListener
) -> None:
    """WIRE-88: only a chunked audio/wav 200 and the wire's refusals are answers."""
    with raw_listener(raw) as (base_url, _):
        outcome = _speak(_bounds(base_url))

    assert outcome == Malformed()


@pytest.mark.parametrize(
    ("code", "param"),
    [
        pytest.param(
            RefusalCode.INVALID_REQUEST,
            "voice",
            id="refusal-naming-the-field-at-fault",
        ),
        pytest.param(RefusalCode.UNAUTHORIZED, None, id="refusal-of-no-field"),
    ],
)
def test_a_refusal_of_the_wire_tells_its_status_code_and_field(
    code: RefusalCode, param: RequestField | None
) -> None:
    with FakeSpeechService() as fake:
        fake.answer_speech(RefusalAnswer(refusal(code, param)))
        outcome = _speak(_bounds(fake.origin))

    assert isinstance(outcome, Refused)
    assert (outcome.status, outcome.code, outcome.param) == (
        refusal(code).status,
        code,
        param,
    )


def test_a_chunked_wav_with_a_trailer_is_spoken(raw_listener: RawListener) -> None:
    raw = _WAV_HEAD + chunk(_WAV_BODY) + b"0\r\nX-Trailer: 1\r\n\r\n"
    with raw_listener(raw) as (base_url, _):
        outcome = _speak(_bounds(base_url))

    assert outcome == Spoken(_WAV_BODY)


def test_the_speak_answer_of_the_last_released_image_is_spoken(
    raw_listener: RawListener,
) -> None:
    audio = RELEASED_SPEAK_WAV.read_bytes()
    with raw_listener(_WAV_HEAD + chunk(audio) + chunk(b"")) as (base_url, _):
        outcome = _speak(_bounds(base_url))

    assert outcome == Spoken(audio)


@pytest.mark.parametrize(
    ("ordered", "raw"),
    [
        pytest.param(
            ResponseFormat.OPUS,
            _WAV_HEAD + chunk(_WAV_BODY) + chunk(b""),
            id="wav-media-type-for-an-opus-order",
        ),
        pytest.param(
            ResponseFormat.WAV,
            _OGG_HEAD + chunk(_OGG_BODY) + chunk(b""),
            id="ogg-media-type-for-a-wav-order",
        ),
        pytest.param(
            ResponseFormat.WAV,
            _WAV_HEAD + chunk(b"not audio at all") + chunk(b""),
            id="wav-media-type-over-a-body-of-text",
        ),
        pytest.param(
            ResponseFormat.WAV,
            _WAV_HEAD + chunk(b"RIFF\0\0\0\0AVI ") + chunk(b""),
            id="riff-that-is-not-wave",
        ),
        pytest.param(
            ResponseFormat.OPUS,
            _OGG_HEAD + chunk(_WAV_BODY) + chunk(b""),
            id="ogg-media-type-over-a-wav-body",
        ),
        pytest.param(
            ResponseFormat.OPUS,
            _OGG_HEAD + chunk(b""),
            id="ogg-media-type-over-an-empty-body",
        ),
    ],
)
def test_a_200_that_is_not_the_ordered_format_is_malformed(
    ordered: ResponseFormat, raw: bytes, raw_listener: RawListener
) -> None:
    """WIRE-88, WIRE-133: the media type and the container signature must match."""
    with raw_listener(raw) as (base_url, _):
        outcome = _speak(_bounds(base_url), response_format=ordered)

    assert outcome == Malformed()


def test_a_chunked_ogg_with_the_ogg_signature_is_spoken_when_opus_is_ordered(
    raw_listener: RawListener,
) -> None:
    """WIRE-133: an audio/ogg body that begins with OggS is the answer."""
    with raw_listener(_OGG_HEAD + chunk(_OGG_BODY) + chunk(b"")) as (
        base_url,
        _,
    ):
        outcome = _speak(_bounds(base_url), response_format=ResponseFormat.OPUS)

    assert outcome == Spoken(_OGG_BODY)


def _sends_then_stalls(raw: bytes) -> Answer:
    def answer(connection: socket.socket, stopped: threading.Event) -> None:
        connection.sendall(raw)
        stopped.wait(HOLD_SECONDS)

    return answer


def test_an_opus_answer_is_judged_after_its_four_signature_bytes(
    raw_listener: RawListener,
) -> None:
    """An answer that begins `OggS` is audio before the rest of its head arrives."""
    begun = _OGG_BODY[:7]
    raw = _OGG_HEAD + chunk(begun)
    with raw_listener(_sends_then_stalls(raw)) as (base_url, _):
        chunks = speech_chunks(
            _bounds(base_url, deadline_seconds=DEADLINE_SECONDS),
            SPEECH,
            request_headers(TOKENS, None),
            ResponseFormat.OPUS,
        )
        first = next(chunks)
        chunks.close()

    assert first == begun


@pytest.mark.parametrize("ordered", list(ResponseFormat))
def test_the_request_orders_the_format_it_was_given(
    ordered: ResponseFormat, raw_listener: RawListener
) -> None:
    with raw_listener(_WAV_HEAD + chunk(_WAV_BODY) + chunk(b"")) as (
        base_url,
        requests,
    ):
        _speak(_bounds(base_url), response_format=ordered)

    (request,) = requests
    assert request.partition(b"\r\n\r\n")[2] == speech_request_body(SPEECH, ordered)


_VOICE_AND_ITS_LANGUAGE = [(v, lang) for v in VoiceId for lang in VOICES[v].languages]
_VOICES_OF_SEVERAL_LANGUAGES = [v for v in VoiceId if len(VOICES[v].languages) > 1]


@pytest.mark.parametrize(("voice", "language"), _VOICE_AND_ITS_LANGUAGE)
def test_the_request_names_the_language_it_was_given(
    voice: VoiceId, language: Language, raw_listener: RawListener
) -> None:
    with raw_listener(_WAV_HEAD + chunk(_WAV_BODY) + chunk(b"")) as (
        base_url,
        requests,
    ):
        _speak(_bounds(base_url), Speech("Hallo", voice, language))

    (request,) = requests
    assert request.partition(b"\r\n\r\n")[2] == speech_request_body(
        Speech("Hallo", voice, language), ResponseFormat.WAV
    )


def test_the_request_names_the_instructions_it_was_given(
    raw_listener: RawListener,
) -> None:
    voice = next(v for v in VoiceId if VOICES[v].takes_instructions)
    language = VOICES[voice].languages[0]
    with raw_listener(_WAV_HEAD + chunk(_WAV_BODY) + chunk(b"")) as (
        base_url,
        requests,
    ):
        _speak(_bounds(base_url), Speech("Hallo", voice, language, "Speak angrily"))

    (request,) = requests
    assert request.partition(b"\r\n\r\n")[2] == speech_request_body(
        Speech("Hallo", voice, language, "Speak angrily"), ResponseFormat.WAV
    )


_VOICES_WITHOUT_INSTRUCTIONS = [v for v in VoiceId if not VOICES[v].takes_instructions]


@pytest.mark.parametrize(
    ("speech", "field"),
    [
        *(
            pytest.param(
                Speech("Hallo", voice), "language", id=f"no-language-for-{voice}"
            )
            for voice in _VOICES_OF_SEVERAL_LANGUAGES
        ),
        *(
            pytest.param(
                Speech("Hallo", voice, VOICES[voice].languages[0], "Speak angrily"),
                "instructions",
                id=f"instructions-to-{voice}",
            )
            for voice in _VOICES_WITHOUT_INSTRUCTIONS
        ),
    ],
)
def test_a_request_the_voice_refuses_fails_before_the_network(
    speech: Speech, field: str, raw_listener: RawListener
) -> None:
    with raw_listener(_WAV_HEAD + chunk(_WAV_BODY) + chunk(b"")) as (
        base_url,
        requests,
    ):
        bounds = _bounds(base_url)
        with pytest.raises(ValidationError) as refused:
            _speak(bounds, speech)

    assert [error["loc"] for error in refused.value.errors()] == [(field,)]
    assert requests == []


def test_the_request_is_the_wires_body_and_headers() -> None:
    with FakeSpeechService() as fake:
        outcome = _speak(_bounds(fake.origin))

    assert outcome == Spoken(_WAV_BODY)
    (asked,) = fake.speech_requests
    assert asked.request.model_dump_json().encode() == speech_request_body(
        SPEECH, ResponseFormat.WAV
    )
    expected = speech_request_headers(TOKENS)
    assert all(asked.headers[name.lower()] == value for name, value in expected.items())


def _stream_spoken(base_url: str, traceparent: str | None) -> object:
    return list(
        speak_stream(_bounds(base_url), SPEECH, TOKENS, traceparent=traceparent)
    )


def _speak_sent(base_url: str, traceparent: str | None) -> object:
    return _speak(_bounds(base_url), traceparent=traceparent)


def _sent_header_values(request: bytes, header: str) -> list[str]:
    head, _, _ = request.partition(b"\r\n\r\n")
    pairs = (line.partition(": ") for line in head.decode().split("\r\n")[1:])
    return [value for name, _, value in pairs if name.lower() == header]


@pytest.mark.parametrize(
    "call",
    [
        _speak_sent,
        _stream_spoken,
    ],
    ids=["speak", "speak-stream"],
)
@pytest.mark.parametrize(
    "trace", ["caller's", "ambient", "ambient-unconfigured", "none"]
)
def test_a_speaking_call_sends_the_callers_traceparent_over_the_ambient_one_or_none(
    call: Callable[[str, str | None], object], trace: str, raw_listener: RawListener
) -> None:
    """WIRE-149: the header is the caller's, else the running trace's, else absent.

    The caller's is given inside a running trace, which it must win over; the
    running trace reaches the request through the host's configured logline, so
    a host that never configured it sends none.
    """
    given = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    with (
        nullcontext() if trace == "ambient-unconfigured" else configured("speech"),
        raw_listener(_WAV_HEAD + chunk(_WAV_BODY) + chunk(b"")) as (
            base_url,
            requests,
        ),
    ):
        if trace == "none":
            call(base_url, None)
            expected = []
        else:
            with unit_trace(None):
                ambient = current_traceparent()
                call(base_url, given if trace == "caller's" else None)
            expected = {"caller's": [given], "ambient": [ambient]}.get(trace, [])

    (request,) = requests
    assert _sent_header_values(request, TRACEPARENT_HEADER) == expected
    assert _sent_header_values(request, "tracestate") == []


def test_a_429_with_a_whole_second_wait_is_busy() -> None:
    busy = RefusalAnswer(refusal(RefusalCode.BUSY), retry_after_seconds=7)

    with FakeSpeechService() as fake:
        fake.answer_speech(busy)
        outcome = _speak(_bounds(fake.origin))

    assert isinstance(outcome, Busy)
    assert outcome.wait.retry_after_seconds == busy.retry_after_seconds


def _streamed_from(base_url: str) -> list[SpeakStreamItem]:
    return list(speak_stream(_bounds(base_url), SPEECH, TOKENS))


def _streamed(raw: bytes, raw_listener: RawListener) -> list[SpeakStreamItem]:
    with raw_listener(raw) as (base_url, _):
        return _streamed_from(base_url)


@pytest.mark.parametrize("piece_bytes", [1, 7, 1000])
def test_the_chunks_hold_the_body_and_its_audio_whatever_the_chunking(
    piece_bytes: int,
) -> None:
    """The header is read once and the rate it names is on every chunk."""
    rate = 24_000
    pcm = bytes(range(256)) * 9 + b"\x07"
    header = wav_header(rate)
    wav = header + pcm
    parts = tuple(wav[at : at + piece_bytes] for at in range(0, len(wav), piece_bytes))

    with FakeSpeechService() as fake:
        fake.answer_speech(AudioAnswer(Sentence(parts)))
        *chunks, end = _streamed_from(fake.origin)

    heard = spoken(chunks)
    assert b"".join(chunk.wav for chunk in heard) == wav
    assert b"".join(chunk.pcm for chunk in heard) == pcm[:-1]
    assert heard[0].wav.startswith(header)
    assert {chunk.sample_rate for chunk in heard} == {rate}
    assert end == Finished(len(pcm) // 2 / rate)
    assert isinstance(end, Finished)
    assert sum(chunk.seconds for chunk in heard) == pytest.approx(end.seconds)


@pytest.mark.parametrize(
    ("parts", "completed", "samples"),
    [
        pytest.param(
            (_HEADER, b"\x01\x00\x02\x00"),
            (b"", b"\x01\x00\x02\x00"),
            (0, 2),
            id="header-alone",
        ),
        pytest.param(
            (_HEADER + b"\x01", b"\x00\x02\x00"),
            (b"", b"\x01\x00\x02\x00"),
            (0, 2),
            id="sample-split-between-two-pieces",
        ),
        pytest.param(
            (_HEADER + b"\x01\x00", b"\x02"),
            (b"\x01\x00", b""),
            (1, 0),
            id="odd-last-byte",
        ),
    ],
)
def test_each_chunk_holds_its_bytes_and_the_samples_they_complete(
    parts: tuple[bytes, ...], completed: tuple[bytes, ...], samples: tuple[int, ...]
) -> None:
    with FakeSpeechService() as fake:
        fake.answer_speech(AudioAnswer(Sentence(parts)))
        *chunks, end = _streamed_from(fake.origin)

    assert chunks == list(map(SpokenChunk, parts, completed, repeat(SAMPLE_RATE)))
    assert [chunk.seconds for chunk in spoken(chunks)] == [
        n / SAMPLE_RATE for n in samples
    ]
    assert end == Finished(sum(samples) / SAMPLE_RATE)


def test_a_chunk_is_shown_without_its_sound() -> None:
    shown = repr(SpokenChunk(b"RIFF", b"\x01\x00", SAMPLE_RATE))

    assert "RIFF" not in shown
    assert "x01" not in shown


def test_a_format_chunk_after_another_chunk_still_gives_the_exact_seconds() -> None:
    pcm = b"\x01\x00" * 4410
    header = wav_header(SAMPLE_RATE)
    junk = struct.pack("<4sI", b"junk", 4) + b"abcd"
    wav = header[:12] + junk + header[12:] + pcm
    parts = tuple(wav[at : at + 1] for at in range(len(wav)))

    with FakeSpeechService() as fake:
        fake.answer_speech(AudioAnswer(Sentence(parts)))
        *chunks, end = _streamed_from(fake.origin)

    assert b"".join(chunk.wav for chunk in spoken(chunks)) == wav
    assert end == Finished(len(pcm) // 2 / SAMPLE_RATE)


def _by_stream(service: SpeakingBounds) -> list[object]:
    return list(speak_stream(service, SPEECH, TOKENS))


def _by_preference(service: SpeakingBounds) -> list[object]:
    speech = SpeechWithPreference(SPEECH.text, (VOICE,))
    return list(speak_stream_with_preference(service, speech, TOKENS))


def _by_speak(service: SpeakingBounds) -> list[object]:
    return [_speak(service)]


# A header that names no usable format, and pieces of one that never gets whole.
_HALF_HEADER = _HEADER[:20]
_NO_DATA = _HEADER[: _HEADER.rindex(DATA_TAG)]
_NO_FORMAT = struct.pack(
    "<4sI4s4sI", RIFF_TAG, STREAMING_DATA_SIZE, WAVE_TAG, DATA_TAG, STREAMING_DATA_SIZE
)
_SHORT_FORMAT = struct.pack(
    "<4sI4s4sI4sI",
    RIFF_TAG,
    STREAMING_DATA_SIZE,
    WAVE_TAG,
    FMT_TAG,
    0,
    DATA_TAG,
    STREAMING_DATA_SIZE,
)
_ZERO_RATE = wav_header(0)


@pytest.mark.parametrize("call", [_by_stream, _by_preference, _by_speak])
@pytest.mark.parametrize(
    ("answer", "deadline_seconds", "cap_bytes", "failure"),
    [
        pytest.param(
            AudioAnswer(Sentence((_HALF_HEADER,)), cut=True),
            GENEROUS_DEADLINE_SECONDS,
            CAP_BYTES,
            Cut(),
            id="cut-inside-the-header",
        ),
        pytest.param(
            AudioAnswer(Sentence((_HALF_HEADER,)), held_before=1),
            DEADLINE_SECONDS,
            CAP_BYTES,
            PastDeadline(),
            id="stall-inside-the-header",
        ),
        pytest.param(
            AudioAnswer(Sentence((_HALF_HEADER, _HEADER[20:]))),
            GENEROUS_DEADLINE_SECONDS,
            len(_HALF_HEADER),
            OverCap(),
            id="cap-inside-the-header",
        ),
        pytest.param(
            AudioAnswer(Sentence((_NO_DATA,))),
            GENEROUS_DEADLINE_SECONDS,
            CAP_BYTES,
            Malformed(),
            id="no-data",
        ),
        pytest.param(
            AudioAnswer(Sentence((_NO_FORMAT + b"\x01\x00",))),
            GENEROUS_DEADLINE_SECONDS,
            CAP_BYTES,
            Malformed(),
            id="no-format-before-data",
        ),
        pytest.param(
            AudioAnswer(Sentence((_SHORT_FORMAT,))),
            GENEROUS_DEADLINE_SECONDS,
            CAP_BYTES,
            Malformed(),
            id="format-shorter-than-its-fields",
        ),
        pytest.param(
            AudioAnswer(Sentence((_ZERO_RATE, b"\x01\x00"))),
            GENEROUS_DEADLINE_SECONDS,
            CAP_BYTES,
            Malformed(),
            id="rate-of-zero",
        ),
        pytest.param(
            AudioAnswer(Sentence((_ZERO_RATE,)), held_before=1),
            GENEROUS_DEADLINE_SECONDS,
            CAP_BYTES,
            Malformed(),
            id="unusable-header-then-a-stall",
        ),
        pytest.param(
            AudioAnswer(Sentence((_ZERO_RATE,)), cut=True),
            GENEROUS_DEADLINE_SECONDS,
            CAP_BYTES,
            Malformed(),
            id="unusable-header-then-a-cut",
        ),
        pytest.param(
            AudioAnswer(Sentence((_ZERO_RATE, b"\x01\x00"))),
            GENEROUS_DEADLINE_SECONDS,
            len(_ZERO_RATE),
            Malformed(),
            id="unusable-header-then-the-cap",
        ),
    ],
)
def test_a_failure_before_the_first_chunk_is_the_only_item(
    call: Callable[[SpeakingBounds], list[object]],
    answer: AudioAnswer,
    deadline_seconds: float,
    cap_bytes: int,
    failure: object,
) -> None:
    """No voice is named and no audio leaves; an unusable header ends at once."""
    with FakeSpeechService() as fake:
        fake.answer_speech(answer)
        items = call(
            _bounds(fake.origin, deadline_seconds=deadline_seconds, cap_bytes=cap_bytes)
        )

    assert items == [failure]


@pytest.mark.parametrize("body", [b"OggS" + bytes(64), b"OggS"], ids=["long", "short"])
def test_a_body_that_is_no_wav_container_leaves_no_audio_before_it_is_malformed(
    body: bytes, raw_listener: RawListener
) -> None:
    """The signature is judged on the first bytes, before any audio leaves."""
    raw = _WAV_HEAD + chunk(body) + chunk(b"")

    assert _streamed(raw, raw_listener) == [Malformed()]


def test_a_deadline_that_passes_while_the_stream_is_held_ends_it_past_the_deadline(
    raw_listener: RawListener,
) -> None:
    """The rest is buffered and needs no socket read, yet the stream does not finish."""
    now = 0.0
    wav = wav_header(SAMPLE_RATE) + b"\x01\x00" * 100
    raw = _WAV_HEAD + chunk(wav) + chunk(b"\x01\x00" * 100) + chunk(b"")

    def pieces(connection: HTTPConnection) -> Iterator[bytes]:
        connection.request("POST", SPEECH_PATH)
        return body_pieces(connection.getresponse())

    with raw_listener(raw) as (base_url, _):
        stream = exchange_stream(
            origin_of(base_url),
            GENEROUS_DEADLINE_SECONDS,
            pieces,
            clock=lambda: now,
        )
        first = next(stream)
        now += GENEROUS_DEADLINE_SECONDS
        rest = list(stream)

    assert first == wav
    assert rest == [PastDeadline()]


def test_a_stream_cut_off_after_audio_ends_cut_not_finished() -> None:
    """WIRE-90: the chunks that came stay, and the end is the failure."""
    wav = wav_header(SAMPLE_RATE) + b"\x01\x00" * 100

    with FakeSpeechService() as fake:
        fake.answer_speech(AudioAnswer(Sentence((wav,)), cut=True))
        items = _streamed_from(fake.origin)

    header = wav_header(SAMPLE_RATE)
    assert items == [SpokenChunk(wav, wav[len(header) :], SAMPLE_RATE), Cut()]
