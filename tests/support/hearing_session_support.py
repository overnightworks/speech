"""Hearing-session scenario helpers: a clock and windows of loud or quiet audio."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

from speech_service.hearing_session import (
    DEFAULT_LIVE_SILENCE_SECONDS,
    HearingSession,
    TurnEnd,
)
from speech_service.pcm import HEARING_SAMPLE_RATE as SAMPLE_RATE
from speech_service.voice_windows import WINDOW_SAMPLES, WINDOW_SECONDS
from tests.support.clock_support import FakeClock
from tests.support.detector_support import LOUD_LEVEL, LevelDetector

if TYPE_CHECKING:
    from collections.abc import Sequence

    from speech_service.hearing_session import SchedulerEvent

SILENT_WINDOWS = round(DEFAULT_LIVE_SILENCE_SECONDS / WINDOW_SECONDS + 0.5)


def windows(count: int, level: int) -> bytes:
    """`count` windows of PCM at one level."""
    return struct.pack("<h", level) * (count * WINDOW_SAMPLES)


def seconds(duration: float, level: int) -> bytes:
    """`duration` seconds of PCM at one level."""
    return struct.pack("<h", level) * int(duration * SAMPLE_RATE)


def speech(count: int) -> bytes:
    """`count` windows loud enough for the level detector to call speech."""
    return windows(count, LOUD_LEVEL)


def quiet(count: int) -> bytes:
    """`count` windows of silence."""
    return windows(count, 0)


def level_session() -> tuple[HearingSession, FakeClock]:
    """A session on the level detector with the default silence, and its clock."""
    clock = FakeClock()
    return HearingSession(
        clock.now, LevelDetector(), DEFAULT_LIVE_SILENCE_SECONDS
    ), clock


def ends(events: Sequence[SchedulerEvent]) -> list[TurnEnd]:
    """The turn ends among `events`."""
    return [event for event in events if isinstance(event, TurnEnd)]
