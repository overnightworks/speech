"""The speaking transport `speak` and the voice preference share."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from speech_client._traceparent import given_traceparent_headers
from speech_client._transport import (
    body_pieces,
    checked_origin,
    exchange_stream,
    read_within,
)
from speech_client.outcomes import (
    Busy,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    RetryAfterError,
    Unreachable,
    busy_wait,
)
from speech_client.realtime_wire import PcmFormat
from speech_client.wire import (
    EVENT_END,
    SPEECH_PATH,
    Language,
    Refusal,
    RefusalCode,
    RequestField,
    ResponseFormat,
    SentenceMarks,
    StreamFormat,
    VoiceId,
    answer_media_type,
    read_audio_event,
    refusal,
    speech_request_body,
    speech_request_headers,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from http.client import HTTPConnection, HTTPResponse

_REFUSAL_BODY_LIMIT: Final = 64 * 1024
# The longest container signature: `RIFF`, a size and `WAVE`.
_SIGNATURE_BYTES: Final = 12
_CHUNK_HEADER_BYTES: Final = 8
_RIFF_HEADER_BYTES: Final = 12
_SAMPLE_RATE_AT: Final = slice(24, 28)
_EVENT_END_BYTES: Final = EVENT_END.encode()
# What an event may carry beyond its audio: the envelope and one sentence's marks.
_EVENT_EXTRA_BYTES: Final = 64 * 1024


@dataclass(frozen=True, slots=True)
class Spoken:
    """The audio, exactly as the service sent it."""

    audio: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class Refused:
    """A refusal of the wire."""

    refusal: Refusal

    @property
    def status(self) -> HTTPStatus:
        """The HTTP status the service answered."""
        return self.refusal.status

    @property
    def code(self) -> RefusalCode:
        """Why the service refused."""
        return self.refusal.error.code

    @property
    def param(self) -> RequestField | None:
        """The request field at fault, if any."""
        return self.refusal.error.param


type StreamFailure = (
    Refused | Busy | Cut | PastDeadline | OverCap | Malformed | Unreachable
)
type SpeakOutcome = Spoken | StreamFailure
type SpeakStreamItem = bytes | Finished | StreamFailure
type MarkedStreamItem = SpeakStreamItem | SentenceMarks
type _Content = bytes | SentenceMarks | OverCap | Malformed | Cut


@dataclass(frozen=True, slots=True)
class Finished:
    """The body ended whole, and the audio it carried lasted exactly `seconds`."""

    seconds: float


def _judged_head(head: bytearray, response_format: ResponseFormat) -> bytes | Malformed:
    signature = bytes(head)
    if response_format.begins_like_container(signature):
        return signature
    return Malformed()


def _event_limit(cap_bytes: int) -> int:
    """The most one event holds: `cap_bytes` of audio in base64 and its marks."""
    return (cap_bytes + 2) // 3 * 4 + _EVENT_EXTRA_BYTES


def _frames(
    response: HTTPResponse, limit_bytes: int
) -> Generator[bytes | OverCap | Malformed]:
    """The events of the body, each without its blank line."""
    pending = bytearray()
    for piece in body_pieces(response):
        pending += piece
        while (end := pending.find(_EVENT_END_BYTES)) >= 0:
            yield OverCap() if end > limit_bytes else bytes(pending[:end])
            del pending[: end + len(_EVENT_END_BYTES)]
        if len(pending) > limit_bytes:
            yield OverCap()
    if pending:
        yield Malformed()


def _events(frames: Iterable[bytes | OverCap | Malformed]) -> Generator[_Content]:
    """The audio and marks the events carry, ended by `done` or by a failure."""
    done = False
    for frame in frames:
        if not isinstance(frame, bytes):
            yield frame
        elif done:
            yield Malformed()
        else:
            try:
                content = read_audio_event(frame)
            except ValueError:
                yield Malformed()
            else:
                if content is None:
                    done = True
                else:
                    yield content
    if not done:
        yield Cut()


def _within_cap(items: Iterable[_Content], cap_bytes: int) -> Generator[_Content]:
    received = 0
    for item in items:
        if isinstance(item, bytes):
            received += len(item)
        yield OverCap() if received > cap_bytes else item


def _signed(
    items: Iterable[_Content], response_format: ResponseFormat
) -> Generator[_Content]:
    """`items`, once the first audio bytes begin like the ordered container.

    Marks that come before a whole signature make the answer `Malformed`: no
    container signature is shorter than that.
    """
    remaining = iter(items)
    head = bytearray()
    for item in remaining:
        if isinstance(item, bytes):
            head += item
        if isinstance(item, OverCap | Malformed | Cut):
            yield item
        elif not isinstance(item, bytes) or len(head) >= _SIGNATURE_BYTES:
            yield _judged_head(head, response_format)
            yield from remaining
            return
    yield _judged_head(head, response_format)


def _delivered(
    response: HTTPResponse,
    cap_bytes: int,
    response_format: ResponseFormat,
    stream_format: StreamFormat,
) -> Generator[_Content]:
    """The answer's content; a failure is the last item taken, and the caller closes."""
    marked = stream_format is StreamFormat.SSE
    media_type = answer_media_type(response_format, stream_format)
    if response.headers.get_content_type() != media_type or not response.chunked:
        yield Malformed()
    else:
        items = (
            _events(_frames(response, _event_limit(cap_bytes)))
            if marked
            else body_pieces(response)
        )
        yield from _signed(_within_cap(items, cap_bytes), response_format)


def _refusal(response: HTTPResponse) -> SpeakOutcome:
    body = read_within(response, _REFUSAL_BODY_LIMIT)
    if body is None:
        return Malformed()
    try:
        parsed = Refusal.model_validate_json(body)
        wait = busy_wait(response.status, dict(response.getheaders()))
    except ValidationError, RetryAfterError:
        return Malformed()
    if parsed.status != response.status:
        return Malformed()
    if parsed != refusal(parsed.error.code, parsed.error.param):
        return Malformed()
    return Refused(parsed) if wait is None else Busy(wait)


def _answer(
    connection: HTTPConnection,
    body: bytes,
    headers: dict[str, str],
    delivered: Callable[[HTTPResponse], Generator[_Content]],
) -> Generator[bytes | SentenceMarks | StreamFailure]:
    connection.request("POST", SPEECH_PATH, body, headers)
    response = connection.getresponse()
    if response.status == HTTPStatus.OK:
        yield from delivered(response)
    else:
        yield _refusal(response)


def _data_offset(head: bytes) -> int | None:
    """Where the PCM begins in `head`, or `None` while the `data` header is partial."""
    position = _RIFF_HEADER_BYTES
    formatted = False
    while position + _CHUNK_HEADER_BYTES <= len(head):
        chunk_id = head[position : position + 4]
        size = int.from_bytes(
            head[position + 4 : position + _CHUNK_HEADER_BYTES], "little"
        )
        if chunk_id == b"data":
            return position + _CHUNK_HEADER_BYTES if formatted else None
        formatted = formatted or chunk_id == b"fmt "
        # RIFF chunks are padded to an even size.
        position += _CHUNK_HEADER_BYTES + size + size % 2
    return None


class _WavLength:
    """The audio length of a WAV that arrives in pieces, counted from its PCM bytes."""

    def __init__(self) -> None:
        self._head = bytearray()
        self._pcm_bytes = 0
        self._sample_rate = 0
        self._in_data = False

    def feed(self, piece: bytes) -> None:
        if self._in_data:
            self._pcm_bytes += len(piece)
            return
        self._head += piece
        pcm_at = _data_offset(bytes(self._head))
        if pcm_at is not None:
            self._in_data = True
            self._pcm_bytes = len(self._head) - pcm_at
            self._sample_rate = int.from_bytes(self._head[_SAMPLE_RATE_AT], "little")
            self._head.clear()

    def seconds(self) -> float | None:
        """The exact seconds fed, or `None` if the body holds no usable `data`."""
        if not self._in_data or self._sample_rate == 0:
            return None
        return self._pcm_bytes // PcmFormat.sample_bytes / self._sample_rate


def speech_chunks(  # noqa: PLR0913 - each wire option is its own argument
    base_url: str,
    text: str,
    voice: VoiceId,
    *,
    language: Language | None,
    instructions: str | None,
    response_format: ResponseFormat,
    workload_token: str,
    person_token: str,
    deadline_seconds: float,
    cap_bytes: int,
    traceparent: str | None = None,
    stream_format: StreamFormat = StreamFormat.AUDIO,
) -> Generator[bytes | SentenceMarks | StreamFailure]:
    """The one transport: the body's chunks, or the failure that ends them."""
    origin = checked_origin(base_url, deadline_seconds, cap_bytes)
    body = speech_request_body(
        text,
        voice,
        response_format,
        language,
        instructions,
        stream_format=stream_format,
    )
    headers = {
        **speech_request_headers(
            workload_token=workload_token, person_token=person_token
        ),
        **given_traceparent_headers(traceparent),
    }
    return exchange_stream(
        origin,
        deadline_seconds,
        lambda connection: _answer(
            connection,
            body,
            headers,
            lambda response: _delivered(
                response, cap_bytes, response_format, stream_format
            ),
        ),
    )


def with_length(
    chunks: Generator[bytes | SentenceMarks | StreamFailure],
) -> Generator[MarkedStreamItem]:
    length = _WavLength()
    with closing(chunks):
        for item in chunks:
            yield item
            if isinstance(item, SentenceMarks):
                continue
            if not isinstance(item, bytes):
                return
            length.feed(item)
    seconds = length.seconds()
    yield Malformed() if seconds is None else Finished(seconds)


# Every input comes from the call site; only `language`, `instructions` and
