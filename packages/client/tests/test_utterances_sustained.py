"""The sustained-speech ask and event of the finished-utterance helper."""

from __future__ import annotations

import asyncio

import pytest

from packages.client.tests.support.hearing_support import serving
from packages.client.tests.support.utterances_support import (
    UNASKED_SESSION_UPDATE_DE,
    Browser,
    NamingBrowser,
    Recorder,
    UtteranceDetails,
    UtteranceScenario,
    binary_message,
    hear,
    hearing,
    on_fake,
    started,
    stopped,
    sustained,
    utterance_of,
)
from speech_client.moments import SustainMoments
from speech_client.outcomes import Malformed
from speech_client.realtime_wire import (
    ServerEventError,
    SoundDetection,
    SpeechSustainedFrom,
    SustainedSpeech,
    SustainFrom,
    parse_client_event,
)
from speech_client.testing import (
    Close,
    Say,
    SessionAnswer,
    TakeAudio,
    transcript_completed,
)
from speech_client.utterances import (
    HearingBounds,
    HearingCallbacks,
    HearingOpening,
    SpeechStart,
    SpeechStop,
    SustainedFrom,
    SustainedVoice,
    hear_utterances,
)

pytestmark = pytest.mark.integration

# The one frame is 100 ms of 24 kHz audio; seven 32 ms windows are 200 ms of voice.
FIRST_FRAME_MS = 100
SEVEN_WINDOWS_MS = 224


@pytest.mark.parametrize(
    ("callback", "ask"),
    [
        pytest.param(True, SustainedSpeech(), id="default-duration"),
        pytest.param(False, None, id="without-callback"),
    ],
)
def test_the_session_asks_for_sustained_speech_only_when_the_app_passes_the_callback(
    *, callback: bool, ask: SustainedSpeech | None
) -> None:
    with serving(SessionAnswer(Close())) as fake:
        asyncio.run(hear(on_fake(fake), scenario=UtteranceScenario(sustained=callback)))

    (session,) = fake.sessions
    (first,) = session.frames
    assert parse_client_event(first).session.audio.input.sustained_speech == ask
    if callback:
        assert b"duration_ms" not in first.encode()
    else:
        assert first == UNASKED_SESSION_UPDATE_DE


def test_a_session_with_both_callbacks_asks_for_sounds_and_sustained_speech() -> None:
    with serving(SessionAnswer(Close())) as fake:
        asyncio.run(
            hear(
                on_fake(fake),
                scenario=UtteranceScenario(sounds=True, sustained=True),
            )
        )

    (session,) = fake.sessions
    (first,) = session.frames
    asked = parse_client_event(first).session.audio.input
    assert asked.sound_detection == SoundDetection(type="audioset")
    assert asked.sustained_speech == SustainedSpeech()


def test_sustained_speech_reaches_its_callback_between_the_items_start_and_stop() -> (
    None
):
    recorder = Recorder()

    asyncio.run(
        hear(
            hearing(
                started("a", 100),
                sustained("a", 2600),
                stopped("a", 4000),
                transcript_completed("ha", item_id="a"),
            ),
            None,
            recorder,
            scenario=UtteranceScenario(speech_marks=True, sustained=True),
        )
    )

    assert recorder.got == [
        SpeechStart("a", 100),
        SustainedVoice("a", 2600),
        SpeechStop("a", 4000),
        utterance_of("ha", details=UtteranceDetails(start=100, end=4000)),
    ]


def test_sustained_speech_the_app_did_not_ask_for_raises_a_server_event_error() -> None:
    recorder = Recorder()

    with pytest.raises(ServerEventError):
        asyncio.run(
            hear(
                hearing(sustained("a", 2600), stays_open=True),
                None,
                recorder,
            )
        )

    assert recorder.got == []


async def _unused(_: object) -> None:
    raise AssertionError


@pytest.mark.parametrize(
    ("handle", "from_callback", "sustained_callback"),
    [
        pytest.param(True, False, True, id="a-handle-without-the-callback"),
        pytest.param(False, True, True, id="a-callback-without-the-handle"),
        pytest.param(True, True, False, id="both-without-on-speech-sustained"),
    ],
)
def test_a_moment_handle_or_callback_without_the_rest_raises_before_any_connection(
    *, handle: bool, from_callback: bool, sustained_callback: bool
) -> None:
    callbacks = HearingCallbacks(
        on_utterance=_unused,
        ended=asyncio.Event(),
        on_speech_sustained=_unused if sustained_callback else None,
        on_speech_sustained_from=_unused if from_callback else None,
        moments=SustainMoments() if handle else None,
    )

    hearing = hear_utterances(
        Browser(),
        HearingBounds("http://127.0.0.1:1", deadline_seconds=1, held_limit_bytes=1),
        HearingOpening(_unused, languages=()),
        callbacks,
    )
    with pytest.raises(ValueError, match=r"moments|on_speech_sustained"):
        asyncio.run(hearing)


def test_a_handle_names_a_moment_only_while_a_hearing_runs() -> None:
    moments = SustainMoments()
    asked = 0

    def name() -> int:
        nonlocal asked
        asked += 1
        return 7

    before = moments.now()
    with moments.running(name):
        during = moments.now()
    after = moments.now()

    assert (before, during, after, asked) == (None, 7, None, 1)


def test_the_event_of_the_moment_the_app_named_reaches_its_callback() -> None:
    """The app names a moment at the audio handed over; its event follows `now()`."""
    moments = SustainMoments()
    browser = NamingBrowser(moments, (binary_message(4800),))
    recorder = Recorder(ends_after_first=True)

    answer = SessionAnswer(
        TakeAudio(chunks=1, moments=1),
        Say(
            SpeechSustainedFrom(
                item_id="a",
                from_ms=FIRST_FRAME_MS,
                audio_end_ms=FIRST_FRAME_MS + SEVEN_WINDOWS_MS,
            )
        ),
    )

    with serving(answer) as fake:
        asyncio.run(
            hear(
                on_fake(fake),
                browser,
                recorder,
                scenario=UtteranceScenario(sustained=True, moments=moments),
            )
        )

        sent = [parse_client_event(frame) for frame in fake.sessions[0].frames]

    assert browser.position == FIRST_FRAME_MS
    assert [event.from_ms for event in sent if isinstance(event, SustainFrom)] == [
        FIRST_FRAME_MS
    ]
    assert recorder.got == [SustainedFrom("a", FIRST_FRAME_MS + SEVEN_WINDOWS_MS)]


def test_an_event_of_a_moment_when_none_was_written_is_malformed() -> None:
    recorder = Recorder()

    outcome = asyncio.run(
        hear(
            hearing(
                SpeechSustainedFrom(item_id="a", from_ms=0, audio_end_ms=300),
                stays_open=True,
            ),
            None,
            recorder,
            scenario=UtteranceScenario(sustained=True, moments=SustainMoments()),
        )
    )

    assert recorder.got == []
    assert outcome == Malformed()
