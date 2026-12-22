"""The speaking transport `speak` and the voice preference share."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import TYPE_CHECKING, Final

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
    Refused,
    Unreachable,
    refusal_outcome,
)
from speech_client.realtime_wire import PcmFormat
from speech_client.wav_framing import (
    CHUNK_HEADER_BYTES,
    DATA_TAG,
    riff_chunks,
    wav_format,
)
from speech_client.wire import (
    EVENT_END,
    SPEECH_PATH,
    CallerTokens,
    ResponseFormat,
    SentenceMarks,
    Speech,
    StreamFormat,
    answer_media_type,
    read_audio_event,
    speech_request_body,
    speech_request_headers,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from http.client import HTTPConnection, HTTPResponse

_REFUSAL_BODY_LIMIT: Final = 64 * 1024
_EVENT_END_BYTES: Final = EVENT_END.encode()
# What an event may carry beyond its audio: the envelope and one sentence's marks.
_EVENT_EXTRA_BYTES: Final = 64 * 1024


@dataclass(frozen=True, slots=True)
class SpeakingBounds:
    """The service and what bounds a call: where it listens, how long, how much."""

    origin: str
    deadline_seconds: float
    cap_bytes: int


@dataclass(frozen=True, slots=True)
class Spoken:
    """The audio, exactly as the service sent it."""

    audio: bytes = field(repr=False)


type StreamFailure = (
    Refused | Busy | Cut | PastDeadline | OverCap | Malformed | Unreachable
)
type SpeakOutcome = Spoken | StreamFailure
type SpeakStreamItem = SpokenChunk | Finished | StreamFailure
type MarkedStreamItem = SpeakStreamItem | SentenceMarks
type _Content = bytes | SentenceMarks | OverCap | Malformed | Cut


@dataclass(frozen=True, slots=True)
class SpokenChunk:
    """One piece of the WAV: the bytes as received and the samples they complete."""

    wav: bytes = field(repr=False)
    pcm: bytes = field(repr=False)
    sample_rate: int

    @property
    def seconds(self) -> float:
        """How long `pcm` plays."""
        return _pcm_seconds(len(self.pcm), self.sample_rate)


@dataclass(frozen=True, slots=True)
class Finished:
    """The body ended whole, and the audio it carried lasted exactly `seconds`."""

    seconds: float


def _pcm_seconds(pcm_bytes: int, sample_rate: int) -> float:
    """How long the whole samples of `pcm_bytes` play at `sample_rate`."""
    return pcm_bytes // PcmFormat.sample_bytes / sample_rate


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
        elif (
            not isinstance(item, bytes) or len(head) >= response_format.signature_bytes
        ):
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
    return refusal_outcome(response.status, dict(response.getheaders()), body)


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


def _wav_start(head: bytes) -> tuple[int, int] | Malformed | None:
    """The PCM offset and rate of `head`, or `None` until it reaches `data`.

    A `data` without a usable `fmt ` before it is `Malformed`: nothing after it
    can repair the header.
    """
    for chunk in riff_chunks(head):
        if chunk.tag == DATA_TAG:
            format_chunk = wav_format(head[: chunk.start])
            if format_chunk is None or format_chunk.rate == 0:
                return Malformed()
            return chunk.start + CHUNK_HEADER_BYTES, format_chunk.rate
    return None


class _Samples:
    """The whole PCM16 samples of a WAV's audio, cut from pieces that may split one."""

    def __init__(self, sample_rate: int) -> None:
        self._sample_rate = sample_rate
        self._split = b""
        self._pcm_bytes = 0

    def chunk(self, wav: bytes, audio: bytes) -> SpokenChunk:
        """The item of `wav`, whose part `audio` is PCM."""
        pending = self._split + audio
        whole = len(pending) - len(pending) % PcmFormat.sample_bytes
        self._split = pending[whole:]
        self._pcm_bytes += whole
        return SpokenChunk(wav, pending[:whole], self._sample_rate)

    def finished(self) -> Finished:
        """The end of a body whose samples were all cut."""
        return Finished(_pcm_seconds(self._pcm_bytes, self._sample_rate))


@dataclass(frozen=True, slots=True)
class OpenedWav:
    """A stream whose WAV header is whole: its first chunk and the items after it."""

    first: SpokenChunk
    rest: Generator[MarkedStreamItem]


def request_headers(tokens: CallerTokens, traceparent: str | None) -> dict[str, str]:
    """The headers of one speak request: the content type, both tokens and the trace."""
    return {
        **speech_request_headers(tokens),
        **given_traceparent_headers(traceparent),
    }


def speech_chunks(
    service: SpeakingBounds,
    speech: Speech,
    headers: dict[str, str],
    response_format: ResponseFormat,
    stream_format: StreamFormat = StreamFormat.AUDIO,
) -> Generator[bytes | SentenceMarks | StreamFailure]:
    """The one transport: the body's chunks, or the failure that ends them."""
    origin = checked_origin(service.origin, service.deadline_seconds, service.cap_bytes)
    body = speech_request_body(speech, response_format, stream_format=stream_format)
    return exchange_stream(
        origin,
        service.deadline_seconds,
        lambda connection: _answer(
            connection,
            body,
            headers,
            lambda response: _delivered(
                response, service.cap_bytes, response_format, stream_format
            ),
        ),
    )


def _after_header(
    samples: _Samples, chunks: Generator[bytes | SentenceMarks | StreamFailure]
) -> Generator[MarkedStreamItem]:
    for item in chunks:
        if isinstance(item, bytes):
            yield samples.chunk(item, item)
        else:
            yield item
            if not isinstance(item, SentenceMarks):
                return
    yield samples.finished()


def open_wav(
    chunks: Generator[bytes | SentenceMarks | StreamFailure],
) -> OpenedWav | StreamFailure:
    """Read `chunks` until the WAV header is whole, or to the failure before that.

    The caller closes `chunks`.
    """
    head = bytearray()
    for item in chunks:
        if isinstance(item, SentenceMarks):
            return Malformed()
        if not isinstance(item, bytes):
            return item
        head += item
        start = _wav_start(bytes(head))
        if isinstance(start, Malformed):
            return start
        if start is not None:
            pcm_at, sample_rate = start
            samples = _Samples(sample_rate)
            first = samples.chunk(bytes(head), bytes(head[pcm_at:]))
            return OpenedWav(first, _after_header(samples, chunks))
    return Malformed()


def with_length(
    chunks: Generator[bytes | SentenceMarks | StreamFailure],
) -> Generator[MarkedStreamItem]:
    """The WAV's `chunks` as items that say how long they play, then `Finished`."""
    with closing(chunks):
        opened = open_wav(chunks)
        if isinstance(opened, OpenedWav):
            yield opened.first
            yield from opened.rest
        else:
            yield opened
