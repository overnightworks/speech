"""The scripts' one reader of a WAV body: its chunks, its PCM and its level.

Standard library and `speech_client` only: `contract_client` is an outside
caller of the wire and may not import `speech_service`.
"""

from __future__ import annotations

import io
import wave
from array import array
from typing import Final

from speech_client.realtime_wire import PcmFormat, SessionInput
from speech_client.wav_framing import (
    CHUNK_HEADER_BYTES,
    DATA_TAG,
    WavFormat,
    riff_chunks,
    wav_format,
)
from speech_client.wire import ResponseFormat

WAV_HEADER_BYTES: Final = 44
SILENCE_RMS: Final = 0.01
PCM_TAG: Final = 1
FLOAT_TAG: Final = 3
_LIVE_INPUT_RATE: Final = SessionInput().format.rate


def format_and_pcm_from_wav(data: bytes) -> tuple[WavFormat, bytes]:
    """Format and PCM payload of a WAV, ignoring a streaming size."""
    if len(data) < WAV_HEADER_BYTES or not ResponseFormat.WAV.begins_like_container(
        data
    ):
        message = "not a WAV body"
        raise ValueError(message)
    format_chunk = wav_format(data)
    if format_chunk is None:
        message = "WAV has no fmt chunk"
        raise ValueError(message)
    for chunk in riff_chunks(data):
        if chunk.tag == DATA_TAG:
            return format_chunk, data[chunk.start + CHUNK_HEADER_BYTES :]
    message = "WAV has no data chunk"
    raise ValueError(message)


def pcm_from_wav(data: bytes) -> tuple[int, bytes]:
    """Sample rate and PCM payload of a 16-bit mono WAV, ignoring a streaming size."""
    audio_format, pcm = format_and_pcm_from_wav(data)
    return audio_format.rate, pcm


def rms(pcm: bytes) -> float:
    """Root-mean-square of 16-bit samples, scaled to 0..1.

    An odd last byte is dropped.
    """
    samples = array("h")
    samples.frombytes(pcm[: len(pcm) - len(pcm) % PcmFormat.sample_bytes])
    if not samples:
        return 0.0
    total = sum(sample * sample for sample in samples)
    return (total / len(samples)) ** 0.5 / PcmFormat.full_scale


def wav_of(pcm: bytes) -> bytes:
    """A WAV file around 24 kHz PCM16 mono."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(PcmFormat.channels)
        writer.setsampwidth(PcmFormat.sample_bytes)
        writer.setframerate(_LIVE_INPUT_RATE)
        writer.writeframes(pcm)
    return buffer.getvalue()
