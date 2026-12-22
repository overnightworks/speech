"""The speak and health routes of the fake: what they were asked and how they answer."""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from speech_client.wav_head import wav_header
from speech_client.wire import (
    CONTENT_TYPE_HEADER,
    JSON_MEDIA_TYPE,
    RETRY_AFTER_HEADER,
    SPEECH_PATH,
    VOICES,
    AudioEventType,
    CatalogueVoice,
    Health,
    HearingHealth,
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
    import asyncio
    from collections.abc import Iterable, Mapping

    from pydantic_core import ErrorDetails

SAMPLE_RATE: Final = 22_050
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
class Sentence:
    """One voice sentence: its audio `parts`, then its `marks` (WIRE-152).

    A voice that marks nothing gives one sentence, with the default marks.
    """

    parts: tuple[bytes, ...]
    marks: SentenceMarks = field(default_factory=SentenceMarks)


_WAV_SENTENCE: Final = Sentence((wav_header(SAMPLE_RATE), _FOUR_SAMPLES))


@dataclass(frozen=True, slots=True, init=False)
class AudioAnswer:
    """A chunked 200 of its sentences in order, one chunk or event per part.

    A raw request is answered with the parts, verbatim, under its
    `response_format`'s media type. An `sse` request is answered, sentence by
    sentence, with one audio event per part and one marks event, then `done`.
    `cut` ends the answer without its end: no `done` and no last chunk.
    `held_before` holds the answer after the status and headers have left,
    before the chunk or event of that index, counted over the whole answer,
    until the fake's `release()`; an index at or past the last holds before the
    end. The default sentence is a WAV, right only for `wav`.
    """

    sentences: tuple[Sentence, ...]
    cut: bool
    held_before: int | None

    def __init__(
        self,
        first: Sentence = _WAV_SENTENCE,
        *rest: Sentence,
        cut: bool = False,
        held_before: int | None = None,
    ) -> None:
        object.__setattr__(self, "sentences", (first, *rest))
        object.__setattr__(self, "cut", cut)
        object.__setattr__(self, "held_before", held_before)

    @property
    def parts(self) -> tuple[bytes, ...]:
        """The audio of all sentences, in order."""
        return tuple(part for sentence in self.sentences for part in sentence.parts)


@dataclass(frozen=True, slots=True)
class RefusalAnswer:
    """The wire's refusal, with its status and, when given, `Retry-After`."""

    refusal: Refusal
    retry_after_seconds: int | None = None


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


def _fault(problem: ErrorDetails) -> str:
    """The field at fault and its error type; an undeclared key stays unnamed."""
    location = problem["loc"]
    if problem["type"] == "extra_forbidden":
        location = location[:-1]
    return f"{'.'.join(map(str, location))} {problem['type']}"


def speech_request(body: bytes) -> SpeechRequest:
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


async def send_whole(
    writer: asyncio.StreamWriter,
    status: HTTPStatus,
    body: bytes,
    *headers: tuple[str, str],
) -> None:
    writer.write(_head(status, ("Content-Length", str(len(body))), *headers) + body)
    await writer.drain()


async def send_health(health: Health, writer: asyncio.StreamWriter) -> None:
    await send_whole(
        writer,
        HTTPStatus.OK,
        health.model_dump_json().encode(),
        (CONTENT_TYPE_HEADER, JSON_MEDIA_TYPE),
    )


async def send_refusal(answer: RefusalAnswer, writer: asyncio.StreamWriter) -> None:
    retry_after = (
        ()
        if answer.retry_after_seconds is None
        else ((RETRY_AFTER_HEADER, str(answer.retry_after_seconds)),)
    )
    await send_whole(
        writer,
        answer.refusal.status,
        answer.refusal.model_dump_json().encode(),
        (CONTENT_TYPE_HEADER, JSON_MEDIA_TYPE),
        *retry_after,
    )


def _pieces(answer: AudioAnswer, speech: SpeechRequest) -> tuple[bytes, ...]:
    if speech.stream_format is StreamFormat.AUDIO:
        return answer.parts
    events = tuple(
        event
        for sentence in answer.sentences
        for event in (
            *map(audio_delta_event, sentence.parts),
            marks_event(sentence.marks),
        )
    )
    return events if answer.cut else (*events, audio_event(AudioEventType.DONE))


async def send_audio(
    answer: AudioAnswer,
    speech: SpeechRequest,
    gate: asyncio.Event,
    writer: asyncio.StreamWriter,
) -> None:
    """Answer with `answer`, held at `held_before` until `gate` is set."""
    pieces = _pieces(answer, speech)
    held_at = (
        None if answer.held_before is None else min(answer.held_before, len(pieces))
    )
    writer.write(
        _head(
            HTTPStatus.OK,
            (CONTENT_TYPE_HEADER, speech.media_type),
            ("Transfer-Encoding", "chunked"),
        )
    )
    await writer.drain()
    for index, piece in enumerate(pieces):
        if index == held_at:
            await gate.wait()
        writer.write(b"%x\r\n%b\r\n" % (len(piece), piece))
        await writer.drain()
    if held_at == len(pieces):
        await gate.wait()
    if not answer.cut:
        writer.write(_LAST_CHUNK)
        await writer.drain()
