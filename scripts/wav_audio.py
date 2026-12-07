"""The scripts' one reader of a WAV body: its chunks, its PCM and its level.

Standard library and `speech_client` only: `contract_client` is an outside
caller of the wire and may not import `speech_service`.
"""

from __future__ import annotations

import io
import struct
import wave
from array import array
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from speech_client.realtime_wire import PcmFormat, SessionInput
from speech_client.wire import ResponseFormat

if TYPE_CHECKING:
    from collections.abc import Iterator

WAV_HEADER_BYTES: Final = 44
SILENCE_RMS: Final = 0.01
PCM_TAG: Final = 1
FLOAT_TAG: Final = 3
_CHUNK_HEADER_BYTES: Final = 8
_FMT_FIELDS: Final = struct.Struct("<HHIIHH")
_FMT_OFFSET: Final = 20
_LIVE_INPUT_RATE: Final = SessionInput().format.rate


@dataclass(frozen=True)
class WavFormat:
    """The fields of a WAV's `fmt ` chunk that the scripts read."""

    tag: int
    channels: int
    rate: int
    bits: int


def riff_chunks(wav: bytes) -> Iterator[tuple[bytes, int, int]]:
    """The id, start and end of each RIFF chunk after the header, pad byte included."""
    position = 12
    while position + _CHUNK_HEADER_BYTES <= len(wav):
        size = int.from_bytes(wav[position + 4 : position + 8], "little")
        end = position + _CHUNK_HEADER_BYTES + size + size % 2
        yield wav[position : position + 4], position, end
        position = end


def wav_format(data: bytes) -> WavFormat:
    """The `fmt ` fields of a WAV body whose `fmt ` chunk comes first."""
    tag, channels, rate, _, _, bits = _FMT_FIELDS.unpack_from(data, _FMT_OFFSET)
    return WavFormat(tag, channels, rate, bits)


def pcm_from_wav(data: bytes) -> tuple[int, bytes]:
    """Sample rate and PCM payload of a 16-bit mono WAV, ignoring a streaming size."""
    if len(data) < WAV_HEADER_BYTES or not ResponseFormat.WAV.begins_like_container(
        data
    ):
        message = "not a WAV body"
        raise ValueError(message)
    for chunk_id, start, _ in riff_chunks(data):
        if chunk_id == b"data":
            return wav_format(data).rate, data[start + _CHUNK_HEADER_BYTES :]
    message = "WAV has no data chunk"
    raise ValueError(message)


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
