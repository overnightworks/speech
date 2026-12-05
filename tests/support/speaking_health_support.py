"""The one builder of the `Health` answer the proofs' tests share."""

from __future__ import annotations

from typing import TYPE_CHECKING

from shipped_catalogue import CATALOGUE
from speech_client.wire import (
    GivesMarks,
    Health,
    HearingHealth,
    Language,
    SpeakingHealth,
    VoiceHealth,
    VoiceId,
)
from tests.support.fakes_support import SPEAK_SAMPLE_RATE

if TYPE_CHECKING:
    from collections.abc import Mapping


def health_of(
    *,
    speaking: bool = True,
    hearing: bool = True,
    voices: Mapping[VoiceId, bool] | None = None,
    languages: tuple[Language, ...] | None = None,
    gives_marks: GivesMarks | None = None,
) -> Health:
    """A `/health` answer offering `voices` (each with its readiness).

    Every voice speaks `languages`, else its catalogue languages, and gives the
    named marks.
    """
    return Health(
        speaking=SpeakingHealth(
            ready=speaking,
            voices={
                voice: VoiceHealth(
                    model=CATALOGUE[voice].engine.wire_model,
                    name=CATALOGUE[voice].name,
                    languages=CATALOGUE[voice].languages
                    if languages is None
                    else languages,
                    takes_instructions=CATALOGUE[voice].engine.takes_instructions,
                    gives_marks=gives_marks or GivesMarks(words=False, sounds=False),
                    ready=ready,
                    sample_rate=SPEAK_SAMPLE_RATE,
                )
                for voice, ready in (voices or {}).items()
            },
        ),
        hearing=HearingHealth(model="small", ready=hearing),
        card_memory_mb=0,
    )
