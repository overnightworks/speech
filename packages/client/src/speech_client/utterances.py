"""Finished utterances from a browser's live audio, for an app's server.

`hear_utterances` builds the `HearingSession` on the service with its bounds
(`HearingBounds`) and what the hearing opens with (`HearingOpening`: the token
source and the languages), relays the browser's audio to it with
`speech_client.relay.relay` and hands the app what the service heard as typed
records, through the `HearingCallbacks` it passes. The app keeps the route, its
admission, the token choice, its rule and when a hearing ends: it sets the
callbacks' `ended` to end it, and the relay's hard end holds, so after `ended` is
set no callback is called again.

Every turn event names its item by `item_id`, the service's id of it, and all
events of one item carry the same one, also while two items overlap: an app
matches them by it, never by their order.

- `on_utterance` gets an `Utterance` for each finished item with a non-empty
  transcript: its text, its decoded language and the positions, in milliseconds
  of the audio, at which the item's speech started and stopped (`None` when the
  service did not send that event), its `item_id` and the service's
  `traceparent` of the turn (`None` from a service that sends none): an app runs
  its handling of the turn under `logline.unit_trace(utterance.traceparent)`.
  An empty transcript reaches nobody.
- `on_speech_started`, if given, gets a `SpeechStart` for each `speech_started`
  event, the moment a person starts speaking: its `item_id` and `audio_start_ms`,
  in event order with the other callbacks: before that item's partials and its
  utterance. Without it nothing of the event reaches the app.
- `on_speech_stopped`, if given, gets a `SpeechStop` for each `speech_stopped`
  event, the moment the service ends a person's turn: its `item_id` and
  `audio_end_ms`, in event order with the other callbacks: before that item's
  utterance and `on_turn_ended`. Without it nothing of the event reaches the app.
- `on_speech_sustained`, if given, gets a `SustainedVoice` for each
  `speech_sustained` event, once a person's voice has lasted the service's default
  duration, `audio_end_ms` into the audio, in event order with the other callbacks:
  after that item's `on_speech_started` and before its `on_speech_stopped`. Passing
  it is what asks the service for the event; without it the hearing asks for none
  and sends the bytes it always sent, and a `speech_sustained` that arrives anyway
  raises `ServerEventError`. Another duration is asked of a `HearingSession` built
  with `SustainedSpeech(duration_ms=...)` and passed to `relay`. The ask needs
  service release `v2026.11.26.1`: an older service refuses it and the hearing
  ends `invalid_request`.
- `on_speech_sustained_from`, if given with `moments`, a `SustainMoments` handle, gets
  a `SustainedFrom` when the voice of the item at the newest moment has lasted
  the sustained-speech duration from it, `audio_end_ms` into the audio, in event
  order with the other callbacks: after that item's `on_speech_sustained`.
  `moments.now()` names a moment at the audio handed to the hearing so far and
  returns its position on the hearing's timeline, in whole milliseconds rounded
  down, or `None` while no hearing runs; an item whose `audio_start_ms` is above
  that position is covered by its first partial. Only the newest moment's event is
  delivered, also across a reconnect; an older moment's is dropped, and an event
  when no moment was written raises `ServerEventError`. A handle or callback
  without the other, or without `on_speech_sustained`, raises `ValueError` at the
  call, before any connection. Without a handle the hearing writes the bytes it
  always wrote. The moment needs the service release that carries WIRE-176: an
  older one ends the hearing `invalid_request`.
- `on_turn_ended`, if given, gets a `TurnEnd` for each finished item, empty or
  not, after that item's `on_utterance`: its `item_id`, and `heard_words`, false
  when the transcript was empty, a cough for one. Without it nothing of an empty
  turn reaches the app.
- `on_partial`, if given, gets a `Partial` for each delta: its `item_id` and that
  item's text so far. Without it nothing of a delta reaches the app.
- `on_reconnected`, if given, gets the `Reconnected` of a session that was
  reopened (`speech_client.hearing`): the old session's unfinished items are
  forgotten, as the new session's items start afresh. Without it nothing of a
  reconnect reaches the app.
- `on_sound`, if given, gets a `HeardSound` for each sound the service hears:
  its name from the wire's closed list and the positions, in milliseconds of the
  audio, that bound where it began, in event order with the other callbacks.
  Passing it is what asks the service for sounds; without it the hearing asks for
  none and sends the bytes it always sent, and a `sound_detected` that arrives
  anyway raises `ServerEventError`.
- `on_text`, if given, gets each text frame the browser's page sends, unread and
  in order with its audio frames, bounded like every frame (`relay`): the app
  validates it. It is a plain function, not an `async def`. Without it a text
  frame ends the hop with `HopClose.TEXT_FRAME`.
- A failed item or an `error` event ends the hearing: the browser is closed
  with `HopClose.SERVICE_FAILED` and the outcome is `ServiceFailed`, which names
  the event's code and nothing else of it.

`hear_utterances` returns one `UtteranceOutcome`, a closed union a caller matches
with `assert_never`: `ServiceFailed`, or the relay's `RelayOutcome` unchanged,
and the relay has then closed the browser with its code, or not at all when the
browser left. A failure of an app callback is raised unchanged. The browser gets
no token and no event, only its close code. Nothing here logs.

`traceparent` parents the service's own lines of the hearing, and without it the
trace the session was entered in does, as for `HearingSession`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, assert_never

from speech_client.hearing import (
    HearingBounds,
    HearingOpening,
    HearingSession,
    Reconnected,
)
from speech_client.moments import SustainMoments
from speech_client.realtime_wire import (
    AudioCommitted,
    ErrorEvent,
    ItemCreated,
    ServerEventError,
    SessionCreated,
    SessionUpdated,
    SoundDetected,
    SoundName,
    SpeechStarted,
    SpeechStopped,
    SpeechSustained,
    SpeechSustainedFrom,
    SustainedSpeech,
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptFailed,
)
from speech_client.relay import HopClose, RelayOutcome, relay
from speech_client.wire import CallerTokens

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Awaitable, Callable

    from speech_client.realtime_wire import ServerEvent
    from speech_client.relay import BrowserSocket
    from speech_client.wire import Language, RefusalCode

__all__ = [
    "CallerTokens",
    "HeardSound",
    "HearingBounds",
    "HearingCallbacks",
    "HearingOpening",
    "Partial",
    "ServiceFailed",
    "SpeechStart",
    "SpeechStop",
    "SustainedFrom",
    "SustainedVoice",
    "TurnEnd",
    "Utterance",
    "UtteranceOutcome",
    "hear_utterances",
]


@dataclass(frozen=True, slots=True)
class Utterance:
    """One finished item of speech the service heard."""

    text: str
    language: Language
    audio_start_ms: int | None
    audio_end_ms: int | None
    item_id: str
    traceparent: str | None = None


@dataclass(frozen=True, slots=True)
class SpeechStart:
    """A person started speaking in item `item_id`, `audio_start_ms` into the audio."""

    item_id: str
    audio_start_ms: int


@dataclass(frozen=True, slots=True)
class SpeechStop:
    """The service ended the turn of item `item_id`, `audio_end_ms` into the audio."""

    item_id: str
    audio_end_ms: int


@dataclass(frozen=True, slots=True)
class SustainedVoice:
    """A person's voice in item `item_id` has lasted, `audio_end_ms` into the audio."""

    item_id: str
    audio_end_ms: int


@dataclass(frozen=True, slots=True)
class SustainedFrom:
    """A person's voice in item `item_id` has lasted from the newest moment."""

    item_id: str
    audio_end_ms: int


@dataclass(frozen=True, slots=True)
class HeardSound:
    """A sound the service heard, between `audio_start_ms` and `audio_end_ms`."""

    sound: SoundName
    audio_start_ms: int
    audio_end_ms: int


@dataclass(frozen=True, slots=True)
class TurnEnd:
    """The turn of item `item_id` ended; `heard_words` is false without words."""

    item_id: str
    heard_words: bool


@dataclass(frozen=True, slots=True)
class Partial:
    """The text of item `item_id` heard so far."""

    item_id: str
    text: str


@dataclass(frozen=True, slots=True)
class ServiceFailed:
    """A failed item or an `error` event ended the hearing; `code` is its code."""

    code: RefusalCode


type UtteranceOutcome = RelayOutcome | ServiceFailed


class _ServiceFailedError(Exception):
    """Carries a service failure out of the event handler to `hear_utterances`."""

    def __init__(self, code: RefusalCode) -> None:
        super().__init__()
        self.code = code


@dataclass(slots=True)
class _Items:
    """What is known of the items that have not completed."""

    text: dict[str, str] = field(default_factory=dict[str, str])
    started: dict[str, int] = field(default_factory=dict[str, int])
    stopped: dict[str, int] = field(default_factory=dict[str, int])

    def finish(self, item_id: str) -> tuple[int | None, int | None]:
        self.text.pop(item_id, None)
        return self.started.pop(item_id, None), self.stopped.pop(item_id, None)


@dataclass(frozen=True, slots=True)
class HearingCallbacks:
    """What an app takes of a hearing: `on_utterance`, `ended` and the optional rest."""

    on_utterance: Callable[[Utterance], Awaitable[None]]
    ended: asyncio.Event
    on_partial: Callable[[Partial], Awaitable[None]] | None = None
    on_speech_started: Callable[[SpeechStart], Awaitable[None]] | None = None
    on_speech_stopped: Callable[[SpeechStop], Awaitable[None]] | None = None
    on_turn_ended: Callable[[TurnEnd], Awaitable[None]] | None = None
    on_sound: Callable[[HeardSound], Awaitable[None]] | None = None
    on_reconnected: Callable[[Reconnected], Awaitable[None]] | None = None
    on_text: Callable[[str], None] | None = None
    on_speech_sustained: Callable[[SustainedVoice], Awaitable[None]] | None = None
    on_speech_sustained_from: Callable[[SustainedFrom], Awaitable[None]] | None = None
    moments: SustainMoments | None = None


@dataclass(slots=True)
class _Mapping:
    """Turns the service's events into what the app's callbacks take."""

    callbacks: HearingCallbacks
    items: _Items = field(default_factory=_Items)

    async def on_event(self, event: ServerEvent | Reconnected) -> None:
        match event:
            case Reconnected():
                self.items = _Items()
                if self.callbacks.on_reconnected is not None:
                    await self.callbacks.on_reconnected(event)
            case SpeechStarted() | SpeechStopped():
                await self._on_speech(event)
            case SoundDetected():
                await self._on_sound(event)
            case SpeechSustained():
                await self._on_sustained(event)
            case TranscriptDelta():
                await self._on_delta(event)
            case TranscriptCompleted():
                await self._completed(event)
            case TranscriptFailed() | ErrorEvent():
                raise _ServiceFailedError(event.error.code)
            case (
                SessionCreated()
                | SessionUpdated()
                | SpeechSustainedFrom()
                | AudioCommitted()
                | ItemCreated()
            ):
                return
            case _:
                assert_never(event)

    async def _on_delta(self, event: TranscriptDelta) -> None:
        if self.callbacks.on_partial is not None:
            text = self.items.text.get(event.item_id, "") + event.delta
            self.items.text[event.item_id] = text
            await self.callbacks.on_partial(Partial(event.item_id, text))

    async def _on_speech(self, event: SpeechStarted | SpeechStopped) -> None:
        match event:
            case SpeechStarted():
                self.items.started[event.item_id] = event.audio_start_ms
                if self.callbacks.on_speech_started is not None:
                    await self.callbacks.on_speech_started(
                        SpeechStart(event.item_id, event.audio_start_ms)
                    )
            case _:
                self.items.stopped[event.item_id] = event.audio_end_ms
                if self.callbacks.on_speech_stopped is not None:
                    await self.callbacks.on_speech_stopped(
                        SpeechStop(event.item_id, event.audio_end_ms)
                    )

    async def _on_sound(self, event: SoundDetected) -> None:
        if self.callbacks.on_sound is None:
            raise ServerEventError
        await self.callbacks.on_sound(
            HeardSound(event.sound, event.audio_start_ms, event.audio_end_ms)
        )

    async def _on_sustained(self, event: SpeechSustained) -> None:
        if self.callbacks.on_speech_sustained is None:
            raise ServerEventError
        await self.callbacks.on_speech_sustained(
            SustainedVoice(event.item_id, event.audio_end_ms)
        )

    async def _completed(self, event: TranscriptCompleted) -> None:
        start, end = self.items.finish(event.item_id)
        if event.transcript:
            await self.callbacks.on_utterance(
                Utterance(
                    event.transcript,
                    event.languages[0].code,
                    audio_start_ms=start,
                    audio_end_ms=end,
                    item_id=event.item_id,
                    traceparent=event.traceparent,
                )
            )
        if (
            self.callbacks.on_turn_ended is not None
            and not self.callbacks.ended.is_set()
        ):
            await self.callbacks.on_turn_ended(
                TurnEnd(event.item_id, heard_words=bool(event.transcript))
            )


def _moment_callback(
    callbacks: HearingCallbacks,
) -> Callable[[SustainedFrom], Awaitable[None]] | None:
    """The callback a moment's event goes to; refuse a handle or callback alone.

    A handle comes with its callback and the sustained speech it counts, or neither.
    """
    on_moment = callbacks.on_speech_sustained_from
    if (callbacks.moments is None) != (on_moment is None):
        message = "moments and on_speech_sustained_from go together"
        raise ValueError(message)
    if callbacks.moments is not None and callbacks.on_speech_sustained is None:
        message = "moments need on_speech_sustained"
        raise ValueError(message)
    return on_moment


def _with_moments(
    on_event: Callable[[ServerEvent | Reconnected], Awaitable[None]],
    on_moment: Callable[[SustainedFrom], Awaitable[None]],
) -> Callable[[ServerEvent | Reconnected], Awaitable[None]]:
    """`on_event`, with a moment's event going to `on_moment`."""

    async def on_event_with_moments(event: ServerEvent | Reconnected) -> None:
        if isinstance(event, SpeechSustainedFrom):
            await on_moment(SustainedFrom(event.item_id, event.audio_end_ms))
        else:
            await on_event(event)

    return on_event_with_moments


async def hear_utterances(
    browser: BrowserSocket,
    service: HearingBounds,
    opening: HearingOpening,
    callbacks: HearingCallbacks,
    *,
    traceparent: str | None = None,
) -> UtteranceOutcome:
    """Hear `browser`'s audio at `service`; see the module."""
    on_moment = _moment_callback(callbacks)
    hearing_session = HearingSession(
        service,
        opening,
        traceparent=traceparent,
        sound_detection=callbacks.on_sound is not None,
        sustained_speech=(
            None if callbacks.on_speech_sustained is None else SustainedSpeech()
        ),
    )
    on_event = _Mapping(callbacks).on_event
    try:
        with (callbacks.moments or SustainMoments()).running(
            hearing_session.sustain_from_now
        ):
            return await relay(
                browser,
                hearing_session,
                app_ended=callbacks.ended,
                on_event=(
                    on_event
                    if on_moment is None
                    else _with_moments(on_event, on_moment)
                ),
                on_text=callbacks.on_text,
            )
    except _ServiceFailedError as failure:
        await browser.close(HopClose.SERVICE_FAILED)
        return ServiceFailed(failure.code)
