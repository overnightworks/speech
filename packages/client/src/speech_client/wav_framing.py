"""The streaming WAV's framing facts: the container tags and the unknown data size."""

from __future__ import annotations

from typing import Final

RIFF_TAG: Final = b"RIFF"
WAVE_TAG: Final = b"WAVE"
# The length is not known when the first byte leaves.
STREAMING_DATA_SIZE: Final = 0xFFFFFFFF
