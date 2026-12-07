"""16-bit PCM figures and conversions for the service: width, level, resampling."""

from __future__ import annotations

from typing import Final

import av
import numpy as np

from speech_client.realtime_wire import PcmFormat, SessionInput

BYTES_PER_SAMPLE: Final = PcmFormat.sample_bytes
AV_SAMPLE_FORMAT: Final = "s16"
AV_LAYOUT: Final = "mono"
INT16_SCALE: Final = PcmFormat.full_scale

LIVE_INPUT_RATE: Final = SessionInput().format.rate
# The rate Whisper, Silero and the sound model take.
HEARING_SAMPLE_RATE: Final = 16_000
_MILLISECONDS_PER_SECOND: Final = 1000


def whole_milliseconds(samples: int, rate: int = HEARING_SAMPLE_RATE) -> int:
    """The whole milliseconds `samples` span at `rate`, the rest cut off."""
    return samples * _MILLISECONDS_PER_SECOND // rate


class Resampler:
    """24 kHz to 16 kHz mono 16-bit PCM through the filter a recording passes.

    The filter keeps its state between frames, so any split of the input into
    frames gives the same output as the whole.
    """

    def __init__(self) -> None:
        """Start before the first sample."""
        self._resampler = av.AudioResampler(
            format=AV_SAMPLE_FORMAT, layout=AV_LAYOUT, rate=HEARING_SAMPLE_RATE
        )

    def feed(self, pcm: bytes) -> bytes:
        """The output samples that the input so far fully determines."""
        if not pcm:
            return b""
        samples = np.frombuffer(pcm, dtype="<i2").reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(
            samples, format=AV_SAMPLE_FORMAT, layout=AV_LAYOUT
        )
        frame.sample_rate = LIVE_INPUT_RATE
        return b"".join(
            resampled.to_ndarray().tobytes()
            for resampled in self._resampler.resample(frame)
        )
