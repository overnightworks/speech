"""A tone and a WAV recording of it, with no adapter behind them."""

from __future__ import annotations

import math
import struct

from speech_client.wav_head import wav_header

# The tone's peak sample.
TONE_AMPLITUDE = 16_000
RECORDING_RATE = 22_050


def sine_pcm(seconds: float, rate: int, freq: float = 440.0) -> bytes:
    n = int(seconds * rate)
    samples = [
        int(TONE_AMPLITUDE * math.sin(2 * math.pi * freq * index / rate))
        for index in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


def recording(seconds: float = 0.5) -> bytes:
    """A WAV file of a tone `seconds` long."""
    pcm = sine_pcm(seconds, RECORDING_RATE)
    return wav_header(RECORDING_RATE, len(pcm)) + pcm
