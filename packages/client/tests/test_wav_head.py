"""The speaking WAV's head: readable, sized, 16-bit mono."""

from __future__ import annotations

import io
import wave

from speech_client.wav_head import wav_header

SAMPLE_RATE = 22_050


def test_streamed_wav_header_is_readable_by_the_wave_module() -> None:
    frames = b"\x01\x00" * 8
    with wave.open(io.BytesIO(wav_header(SAMPLE_RATE) + frames)) as reader:
        assert reader.getframerate() == SAMPLE_RATE
        assert reader.readframes(8) == frames


def test_sized_wav_header_keeps_its_exact_riff_size() -> None:
    header = wav_header(SAMPLE_RATE, 100)
    assert int.from_bytes(header[4:8], "little") == len(header) - 8 + 100


def test_wav_header_is_sixteen_bit_mono() -> None:
    header = wav_header(SAMPLE_RATE, 100)
    assert header[20:22] == (1).to_bytes(2, "little")
    assert header[22:24] == (1).to_bytes(2, "little")
    assert int.from_bytes(header[24:28], "little") == SAMPLE_RATE
    assert header[34:36] == (16).to_bytes(2, "little")
