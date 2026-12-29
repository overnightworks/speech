"""The client's marked speaking stream against the real service over TCP (WIRE-158)."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from speech_client.speak import (
    Finished,
    SentenceMarks,
    SpeakingBounds,
    Speech,
    SpokenChunk,
    speak_stream,
)
from speech_client.voice_preference import (
    SpeechWithPreference,
    VoiceChosen,
    speak_stream_with_preference,
)
from speech_client.wire import Language, StreamFormat, VoiceId
from tests.support.fakes_support import (
    GATE_TIMEOUT_SECONDS,
    MARKED_SENTENCES,
    FakeMarkingSpeaking,
    FakeSpeaking,
)
from tests.support.identity_support import valid_tokens
from tests.support.speak_support import speaking_runtime
from tests.support.tcp_server_support import serving_over_tcp

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from speech_client.speak import MarkedStreamItem, SpeakStreamItem
    from speech_client.voice_preference import (
        MarkedPreferenceStreamItem,
        PreferenceStreamItem,
    )

CAP_BYTES = 1024 * 1024
SPEECH = Speech("Hallo Welt", VoiceId.THORSTEN)


def _served[Result](voice: FakeSpeaking, consume: Callable[[str], Result]) -> Result:
    runtime = speaking_runtime(voice)

    async def scenario() -> Result:
        async with serving_over_tcp(runtime) as server:
            return await asyncio.to_thread(consume, server.base_url)

    return asyncio.run(scenario())


def _bounds(base_url: str) -> SpeakingBounds:
    return SpeakingBounds(base_url, GATE_TIMEOUT_SECONDS, CAP_BYTES)


def _marked(voice: FakeSpeaking) -> list[MarkedStreamItem]:
    return _served(
        voice,
        lambda base_url: list(
            speak_stream(
                _bounds(base_url),
                SPEECH,
                valid_tokens(),
                stream_format=StreamFormat.SSE,
            )
        ),
    )


def _plain(voice: FakeSpeaking) -> list[SpeakStreamItem]:
    return _served(
        voice,
        lambda base_url: list(speak_stream(_bounds(base_url), SPEECH, valid_tokens())),
    )


def _marked_preference(
    voice: FakeSpeaking,
) -> list[MarkedPreferenceStreamItem]:
    return _served(
        voice,
        lambda base_url: list(
            speak_stream_with_preference(
                _bounds(base_url),
                SpeechWithPreference(
                    SPEECH.text,
                    (VoiceId.RYAN, VoiceId.THORSTEN),
                    Language.DE,
                    "Sprich ruhig",
                ),
                valid_tokens(),
                stream_format=StreamFormat.SSE,
            )
        ),
    )


def _audio(items: Sequence[MarkedStreamItem]) -> bytes:
    return b"".join(item.wav for item in items if isinstance(item, SpokenChunk))


def test_a_marked_stream_hands_over_each_sentences_audio_then_its_marks() -> None:
    """WIRE-157, WIRE-158: audio and marks arrive in the order the service sent."""
    *items, end = _marked(FakeMarkingSpeaking())

    assert [type(item) for item in items] == [
        SpokenChunk,
        SentenceMarks,
        SpokenChunk,
        SentenceMarks,
    ]
    assert [item for item in items if isinstance(item, SentenceMarks)] == [
        SentenceMarks(words=(word,)) for word in MARKED_SENTENCES
    ]
    assert isinstance(end, Finished)


def test_the_audio_of_a_marked_stream_is_the_audio_of_the_default_stream() -> None:
    """WIRE-158: the deltas joined are the audio the default answer carries."""
    *plain_chunks, plain_end = _plain(FakeMarkingSpeaking())

    *_, marked_end = marked = _marked(FakeMarkingSpeaking())

    assert _audio(marked) == _audio(plain_chunks)
    assert marked_end == plain_end


def test_the_default_stream_of_a_voice_that_marks_carries_no_marks() -> None:
    """WIRE-151: without `stream_format` the items are the audio and its end."""
    *items, end = _plain(FakeMarkingSpeaking())

    assert all(isinstance(item, SpokenChunk) for item in items)
    assert isinstance(end, Finished)


def test_a_voice_that_marks_nothing_sends_one_marks_item_without_words() -> None:
    """WIRE-152: the marks are there, their words unproven."""
    *items, end = _marked(FakeSpeaking())

    assert [item for item in items if isinstance(item, SentenceMarks)] == [
        SentenceMarks(words=None)
    ]
    assert isinstance(end, Finished)


def test_a_marked_preference_names_the_voice_first_then_audio_marks_and_the_end() -> (
    None
):
    """WIRE-125, WIRE-142: the preference chooses as without `sse`."""
    first, *items, end = _marked_preference(FakeMarkingSpeaking())

    assert first == VoiceChosen(VoiceId.THORSTEN)
    assert [type(item) for item in items] == [
        SpokenChunk,
        SentenceMarks,
        SpokenChunk,
        SentenceMarks,
    ]
    assert [item for item in items if isinstance(item, SentenceMarks)] == [
        SentenceMarks(words=(word,)) for word in MARKED_SENTENCES
    ]
    assert isinstance(end, Finished)


def test_the_default_preference_stream_keeps_its_item_types() -> None:

    def stream(base_url: str) -> list[PreferenceStreamItem]:
        return list(
            speak_stream_with_preference(
                _bounds(base_url),
                SpeechWithPreference(SPEECH.text, (VoiceId.THORSTEN,)),
                valid_tokens(),
            )
        )

    first, *items, end = _served(FakeMarkingSpeaking(), stream)

    assert isinstance(first, VoiceChosen)
    assert all(isinstance(item, SpokenChunk) for item in items)
    assert isinstance(end, Finished)
