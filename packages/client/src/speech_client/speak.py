"""The speaking calls: one `POST /v1/audio/speech`, bounded in time and size.

`speak_stream` hands the WAV's chunks over as they arrive; `speak` is that
stream read to its end, so both share one transport and one set of refusals.
Both take every input from their call site.

`speak_stream` yields the `bytes` chunks of the WAV (WIRE-88, WIRE-90) and then
exactly one last item, which is never missing:

- `Finished`: the body ended whole; it names the exact seconds of audio it
  carried, counted from the PCM bytes at the sample rate in the WAV header. The
  stream promises no length before then.
- a failure, any outcome below but `Spoken`; it is the only item when it comes
  before any audio, as every refusal does. A body that broke off is a failure,
  never `Finished`.

With `stream_format` `StreamFormat.SSE` the same stream carries the event
stream (WIRE-158): the audio chunks in order, each sentence's `SentenceMarks`
(WIRE-152) after the audio of that sentence, then `Finished` once `done` came.
A body that ends without `done` is `Cut`, as one that broke off is; an event the
wire does not know, one after `done` and audio that is no WAV are `Malformed`.
Without it every item is as above, and no `SentenceMarks` comes.

The deadline starts with the first item asked for. Close the stream
(`contextlib.closing`) to end the call early.

`speak` returns one `SpeakOutcome`, a closed union a caller matches with
`assert_never`:

- `Spoken`: the audio bytes exactly as received, in the ordered format, read to
  the end of the chunked body (WIRE-90).
- `Refused`: a refusal of the wire, with its status, code and param.
- `Busy`: the 429 and the wait the service asks for; the app decides to retry.
- `Malformed`: the answer breaks the wire, for example a 200 that is not
  chunked, is not the ordered format's media type or does not begin with its
  container signature (WIRE-88, WIRE-133), a WAV with no `data` audio or a zero
  sample rate, a refusal outside the error form, a 429 without a whole-second
  `Retry-After`, or a refusal body over 64 KiB.
- `Cut`, `PastDeadline`, `OverCap` and `Unreachable`, shared with the health
  fetch (`speech_client.outcomes`); here `OverCap` is the audio.

A defect of the caller raises and is no outcome: an input the request refuses
(`pydantic.ValidationError`), a deadline or cap of 0 or below, and a base URL
that is not `http`, has no host or carries a path, query or fragment
(`ValueError`). The service
is plain HTTP on internal networks.

The calls block and hold no process-global state, so they run in a worker
thread (`asyncio.to_thread`); the thread ends by the deadline. They log nothing,
and no outcome carries the text or a token. The name lookup is bounded by the
system resolver, not by the deadline.
"""

from __future__ import annotations

from contextlib import closing
from typing import TYPE_CHECKING, Literal, overload

from speech_client._speech_stream import (
    Finished,
    MarkedStreamItem,
    Refused,
    SpeakOutcome,
    SpeakStreamItem,
    Spoken,
    StreamFailure,
    speech_chunks,
    with_length,
)
from speech_client.outcomes import (
    Busy,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Unreachable,
)
from speech_client.wire import (
    Language,
    ResponseFormat,
    SentenceMarks,
    Sound,
    StreamFormat,
    VoiceId,
    Word,
)

if TYPE_CHECKING:
    from collections.abc import Generator

__all__ = [
    "Busy",
    "Cut",
    "Finished",
    "Malformed",
    "MarkedStreamItem",
    "OverCap",
    "PastDeadline",
    "Refused",
    "SentenceMarks",
    "Sound",
    "SpeakOutcome",
    "SpeakStreamItem",
    "Spoken",
    "Unreachable",
    "Word",
    "speak",
    "speak_stream",
]


# `stream_format` default.
@overload
def speak_stream(
    base_url: str,
    text: str,
    voice: VoiceId,
    *,
    language: Language | None = None,
    instructions: str | None = None,
    stream_format: Literal[StreamFormat.AUDIO] = StreamFormat.AUDIO,
    workload_token: str,
    person_token: str,
    deadline_seconds: float,
    cap_bytes: int,
    traceparent: str | None = None,
) -> Generator[SpeakStreamItem]: ...


@overload
def speak_stream(
    base_url: str,
    text: str,
    voice: VoiceId,
    *,
    language: Language | None = None,
    instructions: str | None = None,
    stream_format: Literal[StreamFormat.SSE],
    workload_token: str,
    person_token: str,
    deadline_seconds: float,
    cap_bytes: int,
    traceparent: str | None = None,
) -> Generator[MarkedStreamItem]: ...


def speak_stream(  # noqa: PLR0913 - each wire option is its own argument
    base_url: str,
    text: str,
    voice: VoiceId,
    *,
    language: Language | None = None,
    instructions: str | None = None,
    stream_format: StreamFormat = StreamFormat.AUDIO,
    workload_token: str,
    person_token: str,
    deadline_seconds: float,
    cap_bytes: int,
    traceparent: str | None = None,
) -> Generator[MarkedStreamItem]:
    """Speak `text` with `voice` as a WAV, its chunks yielded as they arrive.

    `language` is required for a voice of several languages. `instructions` name
    the tone, for a voice that takes them. `stream_format` `sse` adds each
    sentence's `SentenceMarks` to the items. `deadline_seconds` bounds the whole
    stream, `cap_bytes` the audio. `traceparent` joins the service's lines to a
    trace. Without it the request carries the trace running at the call when the
    host has called `logline.configure`. See the module for the
    last item and for what raises, which happens at the call.
    """
    return with_length(
        speech_chunks(
            base_url,
            text,
            voice,
            language=language,
            instructions=instructions,
            response_format=ResponseFormat.WAV,
            workload_token=workload_token,
            person_token=person_token,
            deadline_seconds=deadline_seconds,
            cap_bytes=cap_bytes,
            traceparent=traceparent,
            stream_format=stream_format,
        )
    )


# Every input comes from the call site; only `language` and `instructions` default.
def speak(  # noqa: PLR0913 - each wire option is its own argument
    base_url: str,
    text: str,
    voice: VoiceId,
    *,
    language: Language | None = None,
    instructions: str | None = None,
    response_format: ResponseFormat,
    workload_token: str,
    person_token: str,
    deadline_seconds: float,
    cap_bytes: int,
    traceparent: str | None = None,
) -> SpeakOutcome:
    """Speak `text` with `voice` at the service on `base_url`, within the bounds.

    `language` is required for a voice of several languages. `instructions` name
    the tone, for a voice that takes them. `deadline_seconds` bounds the whole
    call, `cap_bytes` the audio. `traceparent` joins the service's lines to a
    trace. Without it the request carries the trace running at the call when the
    host has called `logline.configure`. See the module for the
    outcomes and for what raises.
    """
    chunks = speech_chunks(
        base_url,
        text,
        voice,
        language=language,
        instructions=instructions,
        response_format=response_format,
        workload_token=workload_token,
        person_token=person_token,
        deadline_seconds=deadline_seconds,
        cap_bytes=cap_bytes,
        traceparent=traceparent,
    )
    # Only a WAV carries a length to check; Ogg is judged by its signature.
    items = with_length(chunks) if response_format is ResponseFormat.WAV else chunks
    audio = bytearray()
    failure: StreamFailure | None = None
    with closing(items):
        for item in items:
            if isinstance(item, bytes):
                audio += item
            elif not isinstance(item, Finished):
                failure = item
                break
    return Spoken(bytes(audio)) if failure is None else failure
