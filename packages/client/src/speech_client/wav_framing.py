"""The streaming WAV's framing facts: the RIFF layout and the unknown data size."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Iterator

RIFF_TAG: Final = b"RIFF"
WAVE_TAG: Final = b"WAVE"
FMT_TAG: Final = b"fmt "
DATA_TAG: Final = b"data"
RIFF_HEADER_BYTES: Final = 12
CHUNK_HEADER_BYTES: Final = 8
# The length is not known when the first byte leaves.
STREAMING_DATA_SIZE: Final = 0xFFFFFFFF
_FMT_FIELDS: Final = struct.Struct("<HHIIHH")


@dataclass(frozen=True)
class RiffChunk:
    """One RIFF chunk: its tag and where it lies, `end` after the pad byte."""

    tag: bytes
    start: int
    end: int


@dataclass(frozen=True)
class WavFormat:
    """The fields of a WAV's `fmt ` chunk that callers read."""

    tag: int
    channels: int
    rate: int
    bits: int


def riff_chunks(wav: bytes) -> Iterator[RiffChunk]:
    """The chunks after the RIFF header whose headers lie in `wav`, in order."""
    position = RIFF_HEADER_BYTES
    while position + CHUNK_HEADER_BYTES <= len(wav):
        size = int.from_bytes(
            wav[position + 4 : position + CHUNK_HEADER_BYTES], "little"
        )
        # RIFF chunks are padded to an even size.
        end = position + CHUNK_HEADER_BYTES + size + size % 2
        yield RiffChunk(wav[position : position + 4], position, end)
        position = end


def wav_format(wav: bytes) -> WavFormat | None:
    """The first `fmt ` chunk's fields, or `None` without a whole one in `wav`."""
    for chunk in riff_chunks(wav):
        if chunk.tag == FMT_TAG:
            fields_at = chunk.start + CHUNK_HEADER_BYTES
            declared = int.from_bytes(wav[chunk.start + 4 : fields_at], "little")
            if declared < _FMT_FIELDS.size or fields_at + _FMT_FIELDS.size > len(wav):
                return None
            tag, channels, rate, _, _, bits = _FMT_FIELDS.unpack_from(wav, fields_at)
            return WavFormat(tag, channels, rate, bits)
    return None
