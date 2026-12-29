"""GET /health answers the contract, including while the model is still loading."""

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from speech_provider_contract import QWEN_SAMPLE_RATE

from shipped_catalogue import PIPER_VOICES
from speech_client.wire import VOICES, GivesMarks, Health, VoiceHealth, VoiceId
from speech_service.config import Settings
from speech_service.service import Runtime
from tests.support.catalogue_support import piper_table, qwen_table, write_catalogue
from tests.support.fakes_support import (
    SPEAK_SAMPLE_RATE,
    FakeMarkingSpeaking,
    FakeSpeaking,
    fake_runtime,
)
from tests.support.speak_support import app_over

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from pathlib import Path

CARD_MEMORY_MB = 9


def _health_once_started(speaking: FakeSpeaking | None = None) -> Health:
    """The body of GET /health over a runtime that has loaded `speaking`."""
    runtime = fake_runtime(
        lambda _voice: speaking or FakeSpeaking(), memory_probe=lambda: CARD_MEMORY_MB
    )
    runtime.load()
    served = TestClient(app_over(runtime)).get("/health").json()
    body = Health.model_validate(served)
    # The model fills defaults and drops unknown keys; the wire must hold neither.
    assert body.model_dump(mode="json") == served
    return body


def test_health_answers_while_models_are_not_ready() -> None:
    """WIRE-122, WIRE-123, WIRE-124, WIRE-125, WIRE-126: health answers mid-load."""
    runtime = fake_runtime(memory_probe=lambda: CARD_MEMORY_MB)
    runtime.begin_loading()

    body = TestClient(app_over(runtime)).get("/health").json()

    assert set(body) == {"speaking", "hearing", "card_memory_mb"}
    assert body["speaking"] == {
        "ready": False,
        "voices": {
            VoiceId.THORSTEN.value: {
                "model": VOICES[VoiceId.THORSTEN].model,
                "name": VOICES[VoiceId.THORSTEN].name,
                "languages": [*VOICES[VoiceId.THORSTEN].languages],
                "takes_instructions": VOICES[VoiceId.THORSTEN].takes_instructions,
                "gives_marks": {"words": False, "sounds": False},
                "ready": False,
                "sample_rate": 0,
            }
        },
    }
    assert body["card_memory_mb"] == CARD_MEMORY_MB


def test_health_reports_a_voices_sample_rate() -> None:
    """WIRE-125: health reports a voices sample rate."""
    speaking = FakeSpeaking()
    speaking.sample_rate = QWEN_SAMPLE_RATE

    body = _health_once_started(speaking)

    voice = body.speaking.voices[VoiceId.THORSTEN.value]
    assert voice.sample_rate == QWEN_SAMPLE_RATE


def test_health_reports_ready_models() -> None:
    """WIRE-124, WIRE-126: health reports ready models."""
    body = _health_once_started()

    voice = body.speaking.voices[VoiceId.THORSTEN.value]
    assert body.speaking.ready is True
    assert voice.ready is True
    assert voice.sample_rate == SPEAK_SAMPLE_RATE
    assert body.card_memory_mb == CARD_MEMORY_MB


@pytest.mark.parametrize("voice", list(VoiceId))
def test_a_voice_that_is_not_loaded_reports_its_catalogue_facts_not_ready(
    voice: VoiceId,
) -> None:
    """WIRE-125, WIRE-126: a voice that is not loaded reports its catalogue facts."""
    runtime = fake_runtime(voices=(voice,))

    reported = runtime.health().speaking.voices[voice.value]

    assert reported == VoiceHealth(
        model=VOICES[voice].model,
        name=VOICES[voice].name,
        languages=VOICES[voice].languages,
        takes_instructions=VOICES[voice].takes_instructions,
        gives_marks=GivesMarks(words=False, sounds=False),
        ready=False,
        sample_rate=reported.sample_rate,
    )
    assert reported.sample_rate == (0 if voice in PIPER_VOICES else QWEN_SAMPLE_RATE)


def test_health_lists_exactly_the_offered_voices() -> None:
    """WIRE-125: health lists exactly the offered voices."""
    offered = (VoiceId.NORMAN, VoiceId.CORI)

    health = fake_runtime(voices=offered).health()

    assert set(health.speaking.voices) == {voice.value for voice in offered}


@pytest.mark.parametrize(
    ("speaking", "marks"), [(FakeMarkingSpeaking(), True), (FakeSpeaking(), False)]
)
def test_health_reports_the_marks_a_voice_gives(
    speaking: FakeSpeaking, *, marks: bool
) -> None:
    """WIRE-122, WIRE-125: `gives_marks` says which kinds a voice marks."""
    body = _health_once_started(speaking)

    voice = body.speaking.voices[VoiceId.THORSTEN.value]
    assert voice.gives_marks == GivesMarks(words=marks, sounds=marks)


def test_a_catalogue_whose_known_ids_carry_other_names_is_shown_in_health(
    tmp_path: Path,
) -> None:
    path = write_catalogue(
        tmp_path,
        piper_table(name="Scenario Thorsten", languages='["en"]'),
        qwen_table(name="Scenario Ryan"),
    )
    settings = Settings(
        catalogue_file=path, voices=frozenset({VoiceId.THORSTEN, VoiceId.RYAN})
    )

    voices = Runtime.from_settings(settings).health().speaking.voices

    assert {
        voice: (reported.name, [*reported.languages])
        for voice, reported in voices.items()
    } == {
        VoiceId.THORSTEN.value: ("Scenario Thorsten", ["en"]),
        VoiceId.RYAN.value: ("Scenario Ryan", ["de", "en"]),
    }
