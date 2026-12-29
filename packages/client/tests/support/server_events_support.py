"""One example of each server event of the live-hearing wire."""

from __future__ import annotations

from speech_client.realtime_wire import (
    AudioCommitted,
    DurationUsage,
    ItemCreated,
    ServerEvent,
    SessionCreated,
    SessionUpdated,
    SoundDetected,
    SoundName,
    SpeechStarted,
    SpeechStopped,
    SpeechSustained,
    SpeechSustainedFrom,
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptFailed,
    TranscriptionSession,
    TranscriptLanguage,
    UserMessageItem,
    error_event,
    item_failure,
)
from speech_client.wire import Language, RefusalCode


def each_server_event() -> list[ServerEvent]:
    session = TranscriptionSession(type="transcription")
    return [
        SessionCreated(session=session),
        SessionUpdated(session=session),
        SpeechStarted(item_id="item", audio_start_ms=10),
        TranscriptDelta(item_id="item", delta="Wie"),
        SpeechStopped(item_id="item", audio_end_ms=900),
        AudioCommitted(item_id="item", previous_item_id=None),
        ItemCreated(previous_item_id=None, item=UserMessageItem(id="item")),
        TranscriptCompleted(
            item_id="item",
            transcript="Wie spät",
            usage=DurationUsage(seconds=1.5),
            languages=(TranscriptLanguage(code=Language.DE),),
        ),
        TranscriptFailed(
            item_id="item", error=item_failure(RefusalCode.BUSY, param="audio")
        ),
        error_event(RefusalCode.BUSY, param="audio"),
        SoundDetected(sound=SoundName.LAUGHTER, audio_start_ms=1500, audio_end_ms=3500),
        SpeechSustained(item_id="item", audio_end_ms=416),
        SpeechSustainedFrom(item_id="item", from_ms=96, audio_end_ms=416),
    ]
