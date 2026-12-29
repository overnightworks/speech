"""The speaking calls: one `POST /v1/audio/speech`, bounded in time and size.

`speak_stream` hands the WAV's pieces over as they arrive; `speak` is that
stream read to its end, so both share one transport and one set of refusals.
Both take the service with its bounds (`SpeakingBounds`), what is spoken
(`Speech`) and the caller's two tokens (`CallerTokens`).

`speak_stream` yields the WAV (WIRE-88, WIRE-90) and then exactly one last
item, which is never missing. Each piece of audio is a `SpokenChunk`: the WAV
bytes as received, the PCM16 samples they complete, the sample rate and how long
they play; the first comes once the WAV header is whole.

- `Finished`: the body ended whole; it names the exact seconds of audio it
  carried, counted from the PCM bytes at the sample rate in the WAV header. The
  stream promises no length before then.
- a failure, any outcome below but `Spoken`; it is the only item when it comes
  before the first chunk, as every refusal does. A body that broke off is a
  failure, never `Finished`.

With `stream_format` `StreamFormat.SSE` the same stream carries the event
stream (WIRE-158): the audio chunks in order, each sentence's `SentenceMarks`
(WIRE-152) after the audio of that sentence, then `Finished` once `done` came.
A body that ends without `done` is `Cut`, as one that broke off is; an event the
wire does not know, one after `done`, marks before the header is whole and audio
that is no WAV are `Malformed`.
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
  container signature (WIRE-88, WIRE-133), a WAV with no `data` audio or with
  no `fmt ` naming a sample rate above 0 before it (known at `data`, so the call
  ends there), a refusal outside the error form, a 429 without a whole-second
  `Retry-After`, or a refusal body over 64 KiB.
- `Cut`, `PastDeadline`, `OverCap` and `Unreachable`, shared with the health
  fetch (`speech_client.outcomes`); here `OverCap` is the audio.

A defect of the caller raises at the call and is no outcome: an input the request
refuses (`pydantic.ValidationError`), and with `ValueError` an origin that is not
`http://host[:port]`, a `deadline_seconds` that is not above 0 and at most
`threading.TIMEOUT_MAX`, and a `cap_bytes` that is not above 0 and finite. The
service is plain HTTP on internal networks.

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
    SpeakingBounds,
    SpeakOutcome,
    SpeakStreamItem,
    Spoken,
    SpokenChunk,
    StreamFailure,
    request_headers,
    speech_chunks,
    with_length,
)
from speech_client.outcomes import (
    Busy,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Refused,
    Unreachable,
)
from speech_client.wire import (
    CallerTokens,
    ResponseFormat,
    SentenceMarks,
    Sound,
    Speech,
    StreamFormat,
    Word,
)

if TYPE_CHECKING:
    from collections.abc import Generator


__all__ = [
    "Busy",
    "CallerTokens",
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
    "SpeakingBounds",
    "Speech",
    "Spoken",
    "SpokenChunk",
    "StreamFailure",
    "Unreachable",
    "Word",
    "speak",
    "speak_stream",
]


@overload
def speak_stream(
    service: SpeakingBounds,
    speech: Speech,
    tokens: CallerTokens,
    *,
    stream_format: Literal[StreamFormat.AUDIO] = StreamFormat.AUDIO,
    traceparent: str | None = None,
) -> Generator[SpeakStreamItem]: ...


@overload
def speak_stream(
    service: SpeakingBounds,
    speech: Speech,
    tokens: CallerTokens,
    *,
    stream_format: Literal[StreamFormat.SSE],
    traceparent: str | None = None,
) -> Generator[MarkedStreamItem]: ...


def speak_stream(
    service: SpeakingBounds,
    speech: Speech,
    tokens: CallerTokens,
    *,
    stream_format: StreamFormat = StreamFormat.AUDIO,
    traceparent: str | None = None,
) -> Generator[MarkedStreamItem]:
    """Speak `speech` at `service` as a WAV, its pieces yielded as they arrive.

    `stream_format` `sse` adds each sentence's `SentenceMarks` to the items.
    `service.deadline_seconds` bounds the whole stream, `service.cap_bytes` the
    audio. `traceparent` joins the service's lines to a trace. Without it the
    request carries the trace running at the call when the host has called
    `logline.configure`. See the module for the last item and for what raises,
    which happens at the call.
    """
    return with_length(
        speech_chunks(
            service,
            speech,
            request_headers(tokens, traceparent),
            ResponseFormat.WAV,
            stream_format,
        ),
        speech.text,
    )


def speak(
    service: SpeakingBounds,
    speech: Speech,
    tokens: CallerTokens,
    *,
    response_format: ResponseFormat,
    traceparent: str | None = None,
) -> SpeakOutcome:
    """Speak `speech` at `service`, within its bounds.

    `service.deadline_seconds` bounds the whole call, `service.cap_bytes` the
    audio. `traceparent` joins the service's lines to a trace. Without it the
    request carries the trace running at the call when the host has called
    `logline.configure`. See the module for the outcomes and for what raises.
    """
    chunks = speech_chunks(
        service, speech, request_headers(tokens, traceparent), response_format
    )
    # Only a WAV carries a header to read; Ogg is judged by its signature.
    items = (
        with_length(chunks, speech.text)
        if response_format is ResponseFormat.WAV
        else chunks
    )
    audio = bytearray()
    failure: StreamFailure | None = None
    with closing(items):
        for item in items:
            if isinstance(item, SpokenChunk):
                audio += item.wav
            elif isinstance(item, bytes):
                audio += item
            elif not isinstance(item, Finished | SentenceMarks):
                failure = item
                break
    return Spoken(bytes(audio)) if failure is None else failure
