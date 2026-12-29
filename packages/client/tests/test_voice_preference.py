"""The speaking call with an ordered voice preference, against the fake service.

The health that breaks the wire is a raw listener's case: the real service never
sends such an answer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from packages.client.tests.support.chunk_support import spoken
from speech_client import voice_preference
from speech_client.outcomes import Cut, Malformed, OverCap, PastDeadline, Unreachable
from speech_client.speak import Finished, Refused
from speech_client.testing import (
    SAMPLE_RATE,
    AudioAnswer,
    FakeSpeechService,
    RefusalAnswer,
    health_offering,
)
from speech_client.voice_preference import (
    CallerTokens,
    SpeakingBounds,
    SpeechWithPreference,
    VoiceChosen,
    speak_stream_with_preference,
)
from speech_client.wire import HEALTH_PATH, Language, RefusalCode, VoiceId, refusal

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from packages.client.tests.support.listener_support import RawListener
    from speech_client.voice_preference import PreferenceStreamItem

DEADLINE_SECONDS = 30.0
CAP_BYTES = 1024 * 1024
TONE = "calm"
PAST = DEADLINE_SECONDS + 1
UNAVAILABLE = refusal(RefusalCode.UNAVAILABLE, "voice")
UNAVAILABLE_ANSWER = RefusalAnswer(UNAVAILABLE)
AUDIO = b"".join(AudioAnswer().parts)


TOKENS = CallerTokens("workload-token", "person-token")


def _asked_voices(fake: FakeSpeechService) -> tuple[VoiceId, ...]:
    return tuple(asked.request.voice for asked in fake.speech_requests)


def _speech(
    preference: Sequence[VoiceId],
    language: Language | None = Language.DE,
    instructions: str | None = None,
) -> SpeechWithPreference:
    return SpeechWithPreference("Hallo", tuple(preference), language, instructions)


def _stream(
    base_url: str,
    preference: Sequence[VoiceId],
    *,
    language: Language | None = Language.DE,
    instructions: str | None = None,
    cap_bytes: int = CAP_BYTES,
) -> list[PreferenceStreamItem]:
    return list(
        speak_stream_with_preference(
            SpeakingBounds(base_url, DEADLINE_SECONDS, cap_bytes),
            _speech(preference, language, instructions),
            TOKENS,
        )
    )


def test_the_first_voice_of_the_preference_that_is_offered_ready_speaks() -> None:
    offered = (VoiceId.KERSTIN, VoiceId.THORSTEN, VoiceId.RYAN)
    with FakeSpeechService() as fake:
        fake.answer_health(health_offering(offered))
        first, *chunks, end = _stream(fake.origin, [VoiceId.RYAN, VoiceId.THORSTEN])

    assert first == VoiceChosen(VoiceId.RYAN)
    assert b"".join(chunk.wav for chunk in spoken(chunks)) == AUDIO
    assert end == Finished(4 / SAMPLE_RATE)
    assert _asked_voices(fake) == (VoiceId.RYAN,)


@pytest.mark.parametrize(
    ("preference", "ready", "unready", "language", "spoke"),
    [
        pytest.param(
            [VoiceId.RYAN, VoiceId.THORSTEN],
            [VoiceId.THORSTEN],
            [],
            Language.DE,
            VoiceId.THORSTEN,
            id="not-offered",
        ),
        pytest.param(
            [VoiceId.RYAN, VoiceId.THORSTEN],
            [VoiceId.THORSTEN],
            [VoiceId.RYAN],
            Language.DE,
            VoiceId.THORSTEN,
            id="not-ready",
        ),
        pytest.param(
            [VoiceId.THORSTEN, VoiceId.NORMAN],
            [VoiceId.THORSTEN, VoiceId.NORMAN],
            [],
            Language.EN,
            VoiceId.NORMAN,
            id="not-in-the-language",
        ),
    ],
)
def test_a_voice_not_offered_ready_in_the_language_is_skipped(
    preference: list[VoiceId],
    ready: list[VoiceId],
    unready: list[VoiceId],
    language: Language,
    spoke: VoiceId,
) -> None:
    with FakeSpeechService() as fake:
        fake.answer_health(health_offering(ready, unready=unready))
        first, *_rest = _stream(fake.origin, preference, language=language)

    assert isinstance(first, VoiceChosen)
    assert first.voice == spoke


@pytest.mark.parametrize(
    ("voice", "instructions_reach_it"),
    [(VoiceId.RYAN, True), (VoiceId.THORSTEN, False)],
)
def test_instructions_go_only_to_a_voice_that_takes_them(
    voice: VoiceId, *, instructions_reach_it: bool
) -> None:
    with FakeSpeechService() as fake:
        fake.answer_health(health_offering([voice]))
        first, *_rest = _stream(
            fake.origin, [voice], language=Language.DE, instructions=TONE
        )

    assert first == VoiceChosen(voice)
    (asked,) = fake.speech_requests
    assert (asked.request.instructions is not None) is instructions_reach_it


def test_a_voice_that_turns_unavailable_mid_call_hands_over_to_the_next_offered() -> (
    None
):
    """The switch also takes Thorsten away: only a fresh health read shows it."""
    everyone = health_offering([VoiceId.RYAN, VoiceId.THORSTEN, VoiceId.KERSTIN])
    preference = [VoiceId.RYAN, VoiceId.THORSTEN, VoiceId.KERSTIN]

    with FakeSpeechService() as fake:
        fake.answer_health(everyone, health_offering([VoiceId.KERSTIN]))
        fake.answer_speech(UNAVAILABLE_ANSWER, AudioAnswer())
        first, *chunks, end = _stream(fake.origin, preference, instructions=TONE)

    assert first == VoiceChosen(VoiceId.KERSTIN)
    assert b"".join(chunk.wav for chunk in spoken(chunks)) == AUDIO
    assert isinstance(end, Finished)
    assert _asked_voices(fake) == (VoiceId.RYAN, VoiceId.KERSTIN)


def test_a_voice_that_turned_unavailable_is_not_asked_again() -> None:
    with FakeSpeechService() as fake:
        fake.answer_speech(UNAVAILABLE_ANSWER)
        items = _stream(fake.origin, [VoiceId.RYAN, VoiceId.THORSTEN])

    assert items == [Refused(UNAVAILABLE)]
    assert _asked_voices(fake) == (VoiceId.RYAN, VoiceId.THORSTEN)


def test_no_voice_of_the_preference_offered_is_the_refusal_alone_without_a_speak() -> (
    None
):
    with FakeSpeechService() as fake:
        fake.answer_health(health_offering([VoiceId.KERSTIN]))
        items = _stream(fake.origin, [VoiceId.RYAN, VoiceId.THORSTEN])

    assert items == [Refused(UNAVAILABLE)]
    assert fake.speech_requests == ()


def test_a_service_nothing_listens_on_is_unreachable(refused_url: str) -> None:
    assert _stream(refused_url, [VoiceId.THORSTEN]) == [Unreachable()]


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n",
            id="status-other-than-200",
        ),
        pytest.param(
            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}",
            id="no-health",
        ),
        pytest.param(
            b"HTTP/1.1 200 OK\r\nContent-Length: 70000\r\n\r\n" + b" " * 70000,
            id="body-over-the-limit",
        ),
    ],
)
def test_a_health_that_breaks_the_wire_is_malformed(
    raw_listener: RawListener, answer: bytes
) -> None:
    with raw_listener(answer) as (base_url, requests):
        assert _stream(base_url, [VoiceId.THORSTEN]) == [Malformed()]

    assert requests[0].startswith(f"GET {HEALTH_PATH} ".encode())


class _Clock:
    """A clock a test moves past the deadline when the fake has taken a request."""

    def __init__(self) -> None:
        self.passed: Callable[[], bool] = lambda: False

    def __call__(self) -> float:
        return PAST if self.passed() else 0.0

    def pass_the_deadline(self) -> None:
        self.passed = lambda: True


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """The time the stream's deadline runs on."""
    patched = _Clock()
    monkeypatch.setattr(voice_preference, "monotonic", patched)
    return patched


def _health_reads(fake: FakeSpeechService) -> tuple[object, ...]:
    return fake.health_requests


def _speaks_asked(fake: FakeSpeechService) -> tuple[object, ...]:
    return fake.speech_requests


@pytest.mark.parametrize(
    ("requests_taken", "asked"),
    [
        pytest.param(_health_reads, (), id="after-the-health-read"),
        pytest.param(
            _speaks_asked,
            (VoiceId.RYAN,),
            id="after-a-speak",
        ),
    ],
)
def test_the_reads_and_speaks_share_one_deadline(
    clock: _Clock,
    requests_taken: Callable[[FakeSpeechService], tuple[object, ...]],
    asked: tuple[VoiceId, ...],
) -> None:
    with FakeSpeechService() as fake:
        fake.answer_speech(UNAVAILABLE_ANSWER)
        clock.passed = lambda: len(requests_taken(fake)) == 1
        items = _stream(fake.origin, [VoiceId.RYAN, VoiceId.THORSTEN])

    assert items == [PastDeadline()]
    assert _asked_voices(fake) == asked


def test_a_deadline_passed_after_the_voice_is_chosen_ends_before_the_audio(
    clock: _Clock,
) -> None:
    with FakeSpeechService() as fake:
        stream = speak_stream_with_preference(
            SpeakingBounds(fake.origin, DEADLINE_SECONDS, CAP_BYTES),
            _speech([VoiceId.RYAN]),
            TOKENS,
        )
        chosen = next(stream)
        clock.pass_the_deadline()
        rest = list(stream)

    assert chosen == VoiceChosen(VoiceId.RYAN)
    assert rest == [PastDeadline()]


@pytest.mark.parametrize(
    ("deadline_seconds", "cap_bytes"),
    [
        pytest.param(0.0, CAP_BYTES, id="deadline-of-zero"),
        pytest.param(-1.0, CAP_BYTES, id="deadline-below-zero"),
        pytest.param(DEADLINE_SECONDS, 0, id="cap-of-zero"),
        pytest.param(DEADLINE_SECONDS, -1, id="cap-below-zero"),
    ],
)
def test_a_bound_at_or_below_zero_raises_even_when_no_voice_is_offered(
    deadline_seconds: float, cap_bytes: int
) -> None:
    speech = _speech([VoiceId.THORSTEN])
    with FakeSpeechService() as fake:
        fake.answer_health(health_offering(()))
        bounds = SpeakingBounds(fake.origin, deadline_seconds, cap_bytes)
        with pytest.raises(ValueError, match=r"above 0"):
            speak_stream_with_preference(bounds, speech, TOKENS)


def test_an_audio_over_the_cap_ends_the_stream_as_over_cap() -> None:
    with FakeSpeechService() as fake:
        items = _stream(fake.origin, [VoiceId.THORSTEN], cap_bytes=1)

    assert items[-1] == OverCap()


def test_an_empty_preference_raises_at_the_call_not_at_its_first_item() -> None:
    bounds = SpeakingBounds("http://127.0.0.1:1", DEADLINE_SECONDS, CAP_BYTES)
    speech = _speech([])

    with pytest.raises(ValueError, match=r"preference"):
        speak_stream_with_preference(bounds, speech, TOKENS)


@pytest.mark.parametrize(
    "origin",
    [
        "http://made-up-user:made-up-password@127.0.0.1:1",
        "http://127.0.0.1\u200b:1",
    ],
    ids=["user-and-password", "a-character-the-name-encoding-drops"],
)
def test_a_refused_origin_raises_at_the_call_before_the_network(origin: str) -> None:
    bounds = SpeakingBounds(origin, DEADLINE_SECONDS, CAP_BYTES)
    speech = _speech([VoiceId.THORSTEN])

    with pytest.raises(ValueError, match=r"origin must be"):
        speak_stream_with_preference(bounds, speech, TOKENS)


def test_a_defect_of_the_request_raises_before_the_network() -> None:
    with pytest.raises(ValidationError):
        _stream(
            "http://127.0.0.1:1",
            [VoiceId.THORSTEN, VoiceId.RYAN],
            language=None,
        )


def test_the_stream_ends_as_the_failure_after_a_chunk_and_tries_no_other_voice() -> (
    None
):
    with FakeSpeechService() as fake:
        fake.answer_speech(AudioAnswer(cut=True))
        first, *chunks, end = _stream(fake.origin, [VoiceId.RYAN, VoiceId.THORSTEN])

    assert first == VoiceChosen(VoiceId.RYAN)
    assert b"".join(chunk.wav for chunk in spoken(chunks)) == AUDIO
    assert end == Cut()
    assert _asked_voices(fake) == (VoiceId.RYAN,)
