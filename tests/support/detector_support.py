"""A speech detector at the port: loud windows are speech, quiet ones are not."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from speech_service.voice_activity import WINDOW_SAMPLES, WINDOW_SECONDS

if TYPE_CHECKING:
    from collections.abc import Iterable

_BYTES_PER_WINDOW = WINDOW_SAMPLES * 2
LOUD_LEVEL = 5000
_SPEECH_LEVEL = 1000
# The ruled arithmetic: 0.4 s is 13 windows of 32 ms, and a pause of 5 windows is
# longer than the 0.15 s bound where 4 are not.
FOUR_TENTHS_MS = 400
THRESHOLD_WINDOWS = 13


_PATTERN_PROBABILITIES = {"v": 0.9, "f": 0.4, ".": 0.0}


def pattern_probabilities(pattern: str) -> tuple[float, ...]:
    """One window per character: `v` voiced speech, `f` a faint voice, `.` neither."""
    return tuple(_PATTERN_PROBABILITIES[character] for character in pattern)


def end_of_window(index: int) -> int:
    """The millisecond at which the window of this index ends."""
    return round((index + 1) * WINDOW_SECONDS * 1000)


def start_of_window(index: int) -> int:
    """The millisecond at which the window of this index starts."""
    return round(index * WINDOW_SECONDS * 1000)


class LevelDetector:
    """Answers 1.0 for a window whose mean level reaches 1000, else 0.0.

    It keeps the samples short of a window, as the real stream does.
    """

    def __init__(self) -> None:
        """Start before the first sample."""
        self._unfinished = b""

    def probabilities(self, pcm: bytes) -> list[float]:
        """One answer for each whole window `pcm` completes."""
        heard = self._unfinished + pcm
        complete = len(heard) // _BYTES_PER_WINDOW * _BYTES_PER_WINDOW
        self._unfinished = heard[complete:]
        samples = np.frombuffer(heard[:complete], dtype="<i2").astype(np.float64)
        levels = np.abs(samples).reshape(-1, WINDOW_SAMPLES).mean(axis=1)
        return [float(level >= _SPEECH_LEVEL) for level in levels]


class ScriptedDetector:
    """Answers the given probabilities in order, one for each whole window it is fed."""

    def __init__(self, probabilities: Iterable[float]) -> None:
        """Answer `probabilities`, then run out."""
        self._probabilities = iter(probabilities)

    def probabilities(self, pcm: bytes) -> list[float]:
        """The next answers, one for each whole window `pcm` holds."""
        return [next(self._probabilities) for _ in range(len(pcm) // _BYTES_PER_WINDOW)]
