"""The hearing proof's clients against the real service over TCP and failed turns."""

from __future__ import annotations

import asyncio
import re
from http import HTTPStatus
from typing import TYPE_CHECKING

import pytest

import hearing_client
import hearing_figures as figures
from hearing_figures import LIVE_INPUT_RATE
from speech_client.outcomes import Refused
from speech_client.realtime_wire import (
    DurationUsage,
    ItemFailure,
    TranscriptCompleted,
    TranscriptDelta,
    TranscriptFailed,
    TranscriptLanguage,
)
from speech_client.wire import Language, RefusalCode, refusal
from tests.support.detector_support import LevelDetector
from tests.support.hear_support import HEARD_TEXT, FakeHearing
from tests.support.hearing_service_support import service_of
from tests.support.tone_support import sine_pcm
from tests.support.transcription_support import hear_runtime

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    import threading
    from collections.abc import AsyncIterator, Sequence

    from hearing_figures import LiveTurn
    from proof_identity import ProofIdentity
    from proof_minting import Minting
    from speech_client.realtime_wire import ServerEvent

QUESTION = sine_pcm(0.5, LIVE_INPUT_RATE)
COMPLETED = TranscriptCompleted(
    item_id="i",
    transcript=HEARD_TEXT,
    usage=DurationUsage(seconds=1.0),
    languages=(TranscriptLanguage(code=Language.DE),),
)


def test_a_recording_is_heard_from_the_file_route(
    minting: Minting, identity: ProofIdentity
) -> None:
    async def scenario() -> tuple[float, str]:
        async with service_of(
            hear_runtime(FakeHearing()), minting, identity
        ) as service:
            return await asyncio.to_thread(
                hearing_client.hear_file, service, Language.DE, QUESTION
            )

    seconds, text = asyncio.run(scenario())

    assert (seconds > 0, text) == (True, HEARD_TEXT)


def test_a_service_without_hearing_ends_the_file_proof_naming_its_answer(
    minting: Minting, identity: ProofIdentity
) -> None:
    async def scenario() -> None:
        async with service_of(hear_runtime(None), minting, identity) as service:
            await asyncio.to_thread(
                hearing_client.hear_file, service, Language.DE, QUESTION
            )

    ended = scenario()
    answered = f"the file route answered {HTTPStatus.SERVICE_UNAVAILABLE.value}"

    with pytest.raises(SystemExit, match=answered):
        asyncio.run(ended)


def test_a_turn_is_heard_live_and_its_transcript_returned(
    minting: Minting, identity: ProofIdentity
) -> None:
    async def scenario() -> LiveTurn:
        async with service_of(
            hear_runtime(FakeHearing()), minting, identity
        ) as service:
            return await hearing_client.hear_live(service, (Language.DE,), QUESTION)

    turn = asyncio.run(scenario())

    assert turn.transcript == HEARD_TEXT


class ReleasingAfterTheLastFrame(LevelDetector):
    """A level detector that sets `release` once it was fed `frames` frames."""

    def __init__(self, frames: int, release: threading.Event) -> None:
        """Count down from `frames`."""
        super().__init__()
        self._frames_left = frames
        self._release = release

    def probabilities(self, pcm: bytes) -> list[float]:
        """The level answers; the last frame lets the decode go."""
        self._frames_left -= 1
        if self._frames_left == 0:
            self._release.set()
        return super().probabilities(pcm)


class HoldingUntilTheLastFrame(FakeHearing):
    """A hearing engine that holds its decode until its detector has heard `frames`."""

    def __init__(self, frames: int) -> None:
        """Hold the decode, to be released by the detector the engine opens."""
        super().__init__(hold=True)
        self._frames = frames

    def open_detector(self) -> LevelDetector:
        """A detector that releases the decode after the last of the frames."""
        return ReleasingAfterTheLastFrame(self._frames, self.release)


def test_a_decode_held_until_the_last_frame_ends_the_turn_after_every_frame_was_sent(
    minting: Minting, identity: ProofIdentity
) -> None:
    frames = len(figures.frames_with_closing_silence(QUESTION))

    async def scenario() -> LiveTurn:
        async with service_of(
            hear_runtime(HoldingUntilTheLastFrame(frames)), minting, identity
        ) as service:
            return await hearing_client.hear_live(service, (Language.DE,), QUESTION)

    turn = asyncio.run(scenario())

    assert turn.transcript == HEARD_TEXT


def test_a_refused_live_session_ends_the_proof_naming_its_refusal(
    minting: Minting, identity: ProofIdentity
) -> None:
    refused = Refused(refusal(RefusalCode.UNAVAILABLE))

    async def scenario() -> None:
        async with service_of(hear_runtime(None), minting, identity) as service:
            await hearing_client.hear_live(service, (Language.DE,), QUESTION)

    ended = scenario()

    with pytest.raises(SystemExit, match=re.escape(f"completed: {refused}")):
        asyncio.run(ended)


async def delivering(events: Sequence[ServerEvent]) -> AsyncIterator[ServerEvent]:
    """Stand in for the events of a session that delivers `events`."""
    for event in events:
        yield event


def test_the_deltas_before_the_final_are_kept_in_order() -> None:
    first = TranscriptDelta(item_id="i", delta="Guten")
    second = TranscriptDelta(item_id="i", delta=" Tag")

    turn = asyncio.run(
        hearing_client.receive_turn(delivering([first, second, COMPLETED]), 1.0, 0.0)
    )

    assert turn is not None
    assert turn.deltas == ("Guten", " Tag")


def test_a_failed_turn_ends_the_proof_naming_its_event() -> None:
    failed = TranscriptFailed(
        item_id="i",
        error=ItemFailure(
            message="m", type="server_error", code=RefusalCode.UNAVAILABLE
        ),
    )

    turn = hearing_client.receive_turn(delivering([failed]), 1.0, 0.0)

    with pytest.raises(SystemExit, match=type(failed).__name__):
        asyncio.run(turn)
