"""The windows a voice detector answers for, and the values a turn reads of them."""

from __future__ import annotations

from typing import Final, Protocol

from speech_service.pcm import BYTES_PER_SAMPLE, HEARING_SAMPLE_RATE, LIVE_INPUT_RATE

WINDOW_SAMPLES: Final = 512
# Measured on Piper speech, recorded speech and noise (see the commit that set them).
START_THRESHOLD: Final = 0.5
END_THRESHOLD: Final = 0.35
START_WINDOWS: Final = 3
PRE_ROLL_SECONDS: Final = 0.35
WINDOW_SECONDS: Final = WINDOW_SAMPLES / HEARING_SAMPLE_RATE
# One window's bytes in the PCM a live client sends, which is at the input rate.
WIRE_WINDOW_BYTES: Final = (
    WINDOW_SAMPLES * LIVE_INPUT_RATE // HEARING_SAMPLE_RATE * BYTES_PER_SAMPLE
)


def is_voiced(probability: float) -> bool:
    """Whether a window of this speech probability counts as voiced speech."""
    return probability >= END_THRESHOLD


class SpeechDetector(Protocol):
    """One session's view of its audio, window by window."""

    def probabilities(self, pcm: bytes) -> list[float]:
        """The speech probability of each 512-sample window that `pcm` completes.

        `pcm` is 16 kHz mono 16-bit audio; samples short of a window wait for the
        next call.
        """
        ...


class DetectorSource(Protocol):
    """The loaded voice model, and the source of one detector per live session."""

    def load(self) -> None:
        """Load the model, or raise."""
        ...

    def open(self) -> SpeechDetector:
        """A detector at the start of one session's audio, once loaded."""
        ...

    def close(self) -> None:
        """Drop the model."""
        ...
