"""The speaking WAV's head: the streaming header with the AI mark."""

from __future__ import annotations

import struct
from typing import Final

from speech_client.realtime_wire import PcmFormat
from speech_client.wav_framing import (
    DATA_TAG,
    FMT_TAG,
    RIFF_TAG,
    STREAMING_DATA_SIZE,
    WAVE_TAG,
)
from speech_client.wire import AI_MARK

_BITS_PER_SAMPLE: Final = 8 * PcmFormat.sample_bytes
_PCM_FORMAT: Final = 1


def wav_header(sample_rate: int, data_bytes: int = STREAMING_DATA_SIZE) -> bytes:
    """A PCM WAV header for 16-bit mono at `sample_rate`, with the AI mark.

    The mark is a RIFF INFO comment between `fmt ` and `data`; `fmt ` stays at
    offset 12.
    """
    byte_rate = sample_rate * PcmFormat.channels * PcmFormat.sample_bytes
    block_align = PcmFormat.channels * PcmFormat.sample_bytes
    mark = _ai_mark_chunk()
    riff_size = (
        STREAMING_DATA_SIZE
        if data_bytes == STREAMING_DATA_SIZE
        else (36 + len(mark) + data_bytes) & 0xFFFFFFFF
    )
    format_chunk = struct.pack(
        "<4sI4s4sIHHIIHH",
        RIFF_TAG,
        riff_size,
        WAVE_TAG,
        FMT_TAG,
        16,
        _PCM_FORMAT,
        PcmFormat.channels,
        sample_rate,
        byte_rate,
        block_align,
        _BITS_PER_SAMPLE,
    )
    return format_chunk + mark + struct.pack("<4sI", DATA_TAG, data_bytes & 0xFFFFFFFF)


def _ai_mark_chunk() -> bytes:
    comment = AI_MARK.encode("ascii") + b"\0"
    comment += b"\0" * (len(comment) % 2)
    comment_chunk = struct.pack("<4sI", b"ICMT", len(AI_MARK) + 1) + comment
    return (
        struct.pack("<4sI4s", b"LIST", 4 + len(comment_chunk), b"INFO") + comment_chunk
    )
