"""The speaking call with an ordered voice preference.

`speak_stream_with_preference` takes a `SpeechWithPreference`, the text with the
voices an app would speak it with, best first, and speaks with the first one that
health (WIRE-125) offers as ready in the requested language, so an app keeps
speaking when the service offers fewer voices, for example after a switch from
the GPU image to the small one. It streams the WAV as `speak_stream` does
(`speech_client.speak`) and yields, in this order:

- `VoiceChosen`: the voice that speaks. The `instructions` go only to a voice
  that takes them (WIRE-142); for any other voice they are left out. It comes
  just before the first chunk, so a consumer knows the voice before any audio.
- the audio: each piece is a `SpokenChunk`, the WAV bytes as received, the PCM16
  samples they complete, the sample rate and how long they play; the first comes
  once the WAV header is whole. With `stream_format` `StreamFormat.SSE` each
  sentence's `SentenceMarks` follows its audio (`speech_client.speak`).
- `Finished` with the exact seconds of audio, or a failure: `Refused`, `Busy`,
  `Cut`, `PastDeadline`, `OverCap`, `Malformed` or `Unreachable`, as for `speak`
  (`speech_client.outcomes`). A failure before any chunk is the only item,
  except that a consumer holding the stream at `VoiceChosen` past the deadline
  gets `PastDeadline` after it and no chunk.
  `Refused` is `unavailable` for the field `voice` when no voice of the
  preference is offered, or when every offered one answered `unavailable`. A
  health fetch that breaks the wire (a status other than 200, a body that is no
  health or is over 64 KiB) is `Malformed`.

A voice that answers `unavailable` to its speak before any chunk, for example
because the runtime switched mid-call, hands over to the next voice of the
preference: the stream reads health again and speaks with the first later voice
offered. Once a chunk came, a failure ends the stream as that failure and no
other voice is tried. The `deadline_seconds` of the `SpeakingBounds` bound the
health reads and the speaks together and start with the first item asked for.

A defect of the caller raises at the call and is no outcome: an empty
preference, an input the request refuses for any voice of the preference
(`pydantic.ValidationError`), and what `speak` raises.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Final, Literal, overload

from speech_client._speech_stream import (
    Finished,
    OpenedWav,
    SpokenChunk,
    open_wav,
    request_headers,
    speech_chunks,
)
from speech_client._transport import checked_origin
from speech_client.health import UnexpectedStatus, fetch_health
from speech_client.outcomes import (
    Busy,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Refused,
    Unreachable,
)
from speech_client.speak import SpeakingBounds
from speech_client.wire import (
    VOICES,
    CallerTokens,
    Health,
    Language,
    RefusalCode,
    ResponseFormat,
    SentenceMarks,
    Speech,
    StreamFormat,
    VoiceId,
    refusal,
    speech_request_body,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Sequence

    from speech_client.speak import StreamFailure

__all__ = [
    "Busy",
    "CallerTokens",
    "Cut",
    "Finished",
    "Malformed",
    "MarkedPreferenceStreamItem",
    "OverCap",
    "PastDeadline",
    "PreferenceStreamItem",
    "Refused",
    "SpeakingBounds",
    "SpeechWithPreference",
    "SpokenChunk",
    "Unreachable",
    "VoiceChosen",
    "speak_stream_with_preference",
]

_HEALTH_BODY_LIMIT: Final = 64 * 1024
# The stream is one WAV: `open_wav` reads its header.
_AUDIO_FORMAT: Final = ResponseFormat.WAV


@dataclass(frozen=True, slots=True)
class SpeechWithPreference:
    """One text and the voices it would be spoken with, best first.

    `language` and `instructions` are as for `Speech`.
    """

    text: str
    preference: tuple[VoiceId, ...]
    language: Language | None = None
    instructions: str | None = None


@dataclass(frozen=True, slots=True)
class VoiceChosen:
    """The voice that speaks."""

    voice: VoiceId


type PreferenceStreamItem = VoiceChosen | SpokenChunk | Finished | StreamFailure
type MarkedPreferenceStreamItem = PreferenceStreamItem | SentenceMarks


def _unhealthy(
    health: UnexpectedStatus | Malformed | OverCap | PastDeadline | Cut | Unreachable,
) -> StreamFailure:
    if isinstance(health, UnexpectedStatus | OverCap):
        return Malformed()
    return health


def _is_unavailable(failure: StreamFailure) -> bool:
    return isinstance(failure, Refused) and failure.refusal == refusal(
        RefusalCode.UNAVAILABLE, "voice"
    )


def _speaks(languages: Collection[Language], language: Language | None) -> bool:
    """Whether a voice with `languages` speaks `language`; the one decider.

    The catalogue answers it before the network, health answers it for the
    voices the service offers now.
    """
    return language is None or language in languages


def _next_voice(
    service: SpeakingBounds,
    remaining: Sequence[VoiceId],
    language: Language | None,
    seconds_left: float,
) -> VoiceId | StreamFailure:
    health = fetch_health(
        service.origin, deadline_seconds=seconds_left, cap_bytes=_HEALTH_BODY_LIMIT
    )
    if not isinstance(health, Health):
        return _unhealthy(health)
    voice = _first_offered(health, remaining, language)
    if voice is None:
        return Refused(refusal(RefusalCode.UNAVAILABLE, "voice"))
    return voice


def _seconds_left(deadline_seconds: float, began: float) -> float:
    return deadline_seconds - (monotonic() - began)


def _first_offered(
    health: Health, preference: Sequence[VoiceId], language: Language | None
) -> VoiceId | None:
    voices = health.speaking.voices
    return next(
        (
            voice
            for voice in preference
            if (offered := voices.get(voice.value)) is not None
            and offered.ready
            and _speaks(offered.languages, language)
        ),
        None,
    )


def _spoken_by(voice: VoiceId, speech: SpeechWithPreference) -> Speech:
    """What `voice` is asked to speak: the instructions only if it takes them."""
    return Speech(
        speech.text,
        voice,
        speech.language,
        speech.instructions if VOICES[voice].takes_instructions else None,
    )


def _checked_speakers(
    service: SpeakingBounds, speech: SpeechWithPreference, stream_format: StreamFormat
) -> tuple[VoiceId, ...]:
    """Check every bound and request, then keep the voices that speak the language."""
    if not speech.preference:
        message = "preference must name at least one voice"
        raise ValueError(message)
    checked_origin(service.origin, service.deadline_seconds, service.cap_bytes)
    speakers = tuple(
        voice
        for voice in speech.preference
        if _speaks(VOICES[voice].languages, speech.language)
    )
    for voice in speakers:
        speech_request_body(
            _spoken_by(voice, speech), _AUDIO_FORMAT, stream_format=stream_format
        )
    return speakers


@dataclass(frozen=True, slots=True)
class _Speaking:
    """The voice that answered with audio and its stream, opened on its chunks."""

    chosen: VoiceChosen
    opened: OpenedWav
    chunks: Generator[bytes | SentenceMarks | StreamFailure]
    seconds_left: Callable[[], float]

    def resumed(self) -> Generator[MarkedPreferenceStreamItem]:
        """The first chunk and the items after it, unless the deadline passed.

        The first chunk is already read, so no socket read ends it at the
        deadline; the consumer may have held the stream past it.
        """
        if self.seconds_left() <= 0:
            yield PastDeadline()
        else:
            yield self.opened.first
            yield from self.opened.rest


def _choose(
    service: SpeakingBounds,
    speech: SpeechWithPreference,
    speakers: Sequence[VoiceId],
    headers: dict[str, str],
    stream_format: StreamFormat,
) -> _Speaking | StreamFailure:
    """The first voice that does not answer `unavailable` before its first chunk."""
    remaining = speakers
    began = monotonic()
    while True:
        seconds_left = _seconds_left(service.deadline_seconds, began)
        if seconds_left <= 0:
            return PastDeadline()
        voice = _next_voice(service, remaining, speech.language, seconds_left)
        if not isinstance(voice, VoiceId):
            return voice
        seconds_left = _seconds_left(service.deadline_seconds, began)
        if seconds_left <= 0:
            return PastDeadline()
        voice_speech = _spoken_by(voice, speech)
        chunks = speech_chunks(
            SpeakingBounds(service.origin, seconds_left, service.cap_bytes),
            voice_speech,
            headers,
            _AUDIO_FORMAT,
            stream_format,
        )
        opened = open_wav(chunks, voice_speech.text)
        if isinstance(opened, OpenedWav):
            return _Speaking(
                VoiceChosen(voice),
                opened,
                chunks,
                lambda: _seconds_left(service.deadline_seconds, began),
            )
        chunks.close()
        if not _is_unavailable(opened):
            return opened
        remaining = remaining[remaining.index(voice) + 1 :]


def _stream(
    service: SpeakingBounds,
    speech: SpeechWithPreference,
    speakers: Sequence[VoiceId],
    headers: dict[str, str],
    stream_format: StreamFormat,
) -> Generator[MarkedPreferenceStreamItem]:
    """The one stream: the voice, its chunks and the end a WAV carries."""
    speaking = _choose(service, speech, speakers, headers, stream_format)
    if not isinstance(speaking, _Speaking):
        yield speaking
    else:
        with closing(speaking.chunks):
            yield speaking.chosen
            yield from speaking.resumed()


@overload
def speak_stream_with_preference(
    service: SpeakingBounds,
    speech: SpeechWithPreference,
    tokens: CallerTokens,
    *,
    stream_format: Literal[StreamFormat.AUDIO] = StreamFormat.AUDIO,
) -> Generator[PreferenceStreamItem]: ...


@overload
def speak_stream_with_preference(
    service: SpeakingBounds,
    speech: SpeechWithPreference,
    tokens: CallerTokens,
    *,
    stream_format: Literal[StreamFormat.SSE],
) -> Generator[MarkedPreferenceStreamItem]: ...


def speak_stream_with_preference(
    service: SpeakingBounds,
    speech: SpeechWithPreference,
    tokens: CallerTokens,
    *,
    stream_format: StreamFormat = StreamFormat.AUDIO,
) -> Generator[MarkedPreferenceStreamItem]:
    """Speak `speech` with the first voice of its preference the service offers.

    `speech.language` narrows the voices to those that speak it and is required
    when a voice of the preference speaks several; a voice that does not speak it
    is skipped. `speech.instructions` name the tone, for a voice that takes them.
    `stream_format` `sse` adds each sentence's `SentenceMarks` to the items.
    `service.deadline_seconds` bounds the whole stream, `service.cap_bytes` the
    audio. See the module for the items and for what raises, which happens at the
    call.
    """
    return _stream(
        service,
        speech,
        _checked_speakers(service, speech, stream_format),
        request_headers(tokens, None),
        stream_format,
    )
