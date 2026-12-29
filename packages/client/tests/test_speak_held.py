"""The speaking call against a fake service that holds its answer until released."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest

from packages.client.tests.support.elapsed_support import well_before
from speech_client.speak import (
    Finished,
    PastDeadline,
    SpeakingBounds,
    SpokenChunk,
    speak,
    speak_stream,
)
from speech_client.testing import (
    SAMPLE_RATE,
    AudioAnswer,
    FakeSpeechService,
    Sentence,
)
from speech_client.wav_head import wav_header
from speech_client.wire import CallerTokens, ResponseFormat, Speech, VoiceId

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable

SPEECH = Speech("Hallo", VoiceId.THORSTEN)
TOKENS = CallerTokens("workload-token", "person-token")
DEADLINE_SECONDS = 0.5
# How long a held answer waits for a release: the long wait a deadline must cut short.
HOLD_SECONDS = 30.0
CAP_BYTES = 1024 * 1024


def _bounds(origin: str, deadline_seconds: float = 30.0) -> SpeakingBounds:
    return SpeakingBounds(origin, deadline_seconds, CAP_BYTES)


def _never_released(_: FakeSpeechService) -> None:
    pass


@pytest.mark.parametrize(
    "beforehand",
    [
        pytest.param(_never_released, id="never-released"),
        pytest.param(FakeSpeechService.release, id="released-before-the-request-came"),
    ],
)
def test_a_speak_held_after_its_status_ends_past_the_deadline(
    beforehand: Callable[[FakeSpeechService], None],
) -> None:
    """A hold after the start ends past the deadline; an earlier release is no key."""
    with FakeSpeechService() as fake:
        fake.answer_speech(AudioAnswer(held_before=0))
        beforehand(fake)
        began = time.monotonic()
        outcome = speak(
            _bounds(fake.origin, DEADLINE_SECONDS),
            SPEECH,
            TOKENS,
            response_format=ResponseFormat.WAV,
            traceparent=None,
        )

    assert outcome == PastDeadline()
    assert time.monotonic() - began < well_before(HOLD_SECONDS)


@pytest.mark.parametrize("held_before", [2, 99], ids=["at-the-end", "past-the-end"])
def test_an_answer_held_at_or_past_its_last_part_is_held_before_its_end(
    held_before: int,
) -> None:
    """The parts arrive and the last chunk does not, so the deadline ends the call."""
    answer = AudioAnswer(held_before=held_before)
    header, samples = answer.parts

    with FakeSpeechService() as fake:
        fake.answer_speech(answer)
        items = list(
            speak_stream(_bounds(fake.origin, DEADLINE_SECONDS), SPEECH, TOKENS)
        )

    assert items == [
        SpokenChunk(header, b"", SAMPLE_RATE),
        SpokenChunk(samples, samples, SAMPLE_RATE),
        PastDeadline(),
    ]


def test_a_stream_paused_between_its_parts_finishes_once_the_rest_comes() -> None:
    """The first part reaches the caller while the rest is held."""
    first = wav_header(SAMPLE_RATE) + b"\x01\x00" * 100
    rest = b"\x01\x00" * 100

    with FakeSpeechService() as fake:
        fake.answer_speech(AudioAnswer(Sentence((first, rest)), held_before=1))
        stream = speak_stream(_bounds(fake.origin), SPEECH, TOKENS)
        arrived = next(stream)
        fake.release()
        remaining = list(stream)

    assert arrived == SpokenChunk(first, rest, SAMPLE_RATE)
    assert remaining == [
        SpokenChunk(rest, rest, SAMPLE_RATE),
        Finished(200 / SAMPLE_RATE),
    ]
