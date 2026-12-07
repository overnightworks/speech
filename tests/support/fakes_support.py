"""Fakes that stand in for the resident models."""

from __future__ import annotations

import math
import re
import struct
import threading
import types
import zlib
from typing import TYPE_CHECKING

from shipped_catalogue import CATALOGUE
from speech_client.wire import SentenceMarks, Sound, VoiceId, Word
from speech_service import voice_slot
from speech_service.pcm import BYTES_PER_SAMPLE
from speech_service.service import Runtime
from speech_service.voice_slot import RuntimeDependencies

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator

    import pytest

    from speech_service.hearing import Hearing
    from speech_service.speaking import SpeakingEngine

SPEAK_SAMPLE_RATE = 22_050
GATE_TIMEOUT_SECONDS = 5.0
# The tone's peak sample and the largest 16-bit sample it is read against.
TONE_AMPLITUDE = 16_000
PCM_FULL_SCALE = 32_768


def sine_pcm(seconds: float, rate: int, freq: float = 440.0) -> bytes:
    n = int(seconds * rate)
    samples = [
        int(TONE_AMPLITUDE * math.sin(2 * math.pi * freq * index / rate))
        for index in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


class FakeSpeaking:
    """A speaking engine that returns a short tone without loading a model."""

    model_name = "fake-voice"
    sample_rate = SPEAK_SAMPLE_RATE
    ready = True
    retain_when_inactive = True

    def __init__(self, *, ready: bool = True, fail: bool = False) -> None:
        """Start ready or not, and optionally fail the load."""
        self.ready = ready
        self._fail = fail
        self.heard_text = ""
        self.heard_language = ""
        self.heard_instructions: str | None = None

    def load(self) -> None:
        """Load the fake weights, or raise when built to fail."""
        if self._fail:
            message = "weights missing"
            raise RuntimeError(message)
        self.ready = True

    def pcm_chunks(
        self, text: str, language: str, instructions: str | None = None
    ) -> Iterator[bytes]:
        """Record the request and yield the tone in two chunks."""
        self.heard_text = text
        self.heard_language = language
        self.heard_instructions = instructions
        pcm = sine_pcm(0.3, rate=self.sample_rate)
        mid = (len(pcm) // 2) // BYTES_PER_SAMPLE * BYTES_PER_SAMPLE
        yield pcm[:mid]
        yield pcm[mid:]

    def close(self) -> None:
        """The in-memory fake owns no external resources."""


MARKED_SENTENCES = (
    Word(text="Hallo", start_char=0, end_char=5, start=0.0, end=0.1),
    Word(text="Welt", start_char=6, end_char=10, start=0.15, end=0.25),
)


class FakeMarkingSpeaking(FakeSpeaking):
    """A voice that speaks two sentences and marks one word in each after its audio."""

    gives_word_marks = True

    def __init__(self) -> None:
        """Start ready, with nothing produced yet."""
        super().__init__()
        self.produced: list[str] = []

    def marked_chunks(
        self, text: str, language: str, instructions: str | None = None
    ) -> Iterator[bytes | SentenceMarks]:
        """Yield each sentence's audio, then its marks, as the work is done."""
        audio = list(super().pcm_chunks(text, language, instructions))
        for word, pcm in zip(MARKED_SENTENCES, audio, strict=True):
            self.produced.append(f"audio {word.text}")
            yield pcm
            self.produced.append(f"marks {word.text}")
            yield SentenceMarks(words=(word,))


SENTENCE_SECONDS = 1.0
_SENTENCE = re.compile(r"[^.!?]+[.!?]*\s*")
_WORD = re.compile(r"\w+")
_LOWEST_PITCH_HZ = 200
_PITCH_SPREAD_HZ = 400


class FakeSentenceVoice(FakeSpeaking):
    """A voice that speaks each sentence for a second, as a tone its text decides.

    The words of a sentence share its second evenly and each word is one sound, so
    the marks cover every word of the requested text.
    """

    gives_word_marks = True

    def _sentences(self, text: str) -> Iterator[tuple[re.Match[str], bytes]]:
        for sentence in _SENTENCE.finditer(text):
            spread = zlib.crc32(sentence[0].encode()) % _PITCH_SPREAD_HZ
            yield (
                sentence,
                sine_pcm(SENTENCE_SECONDS, self.sample_rate, _LOWEST_PITCH_HZ + spread),
            )

    def pcm_chunks(
        self, text: str, language: str, instructions: str | None = None
    ) -> Iterator[bytes]:
        """Each sentence's tone."""
        del language, instructions
        self.heard_text = text
        for _sentence, pcm in self._sentences(text):
            yield pcm

    def marked_chunks(
        self, text: str, language: str, instructions: str | None = None
    ) -> Iterator[bytes | SentenceMarks]:
        """Each sentence's tone, then the marks of its words and their sounds."""
        del language, instructions
        self.heard_text = text
        for number, (sentence, pcm) in enumerate(self._sentences(text)):
            yield pcm
            spans = list(_WORD.finditer(text, sentence.start(), sentence.end()))
            share = SENTENCE_SECONDS / len(spans)
            words = tuple(
                Word(
                    text=span[0],
                    start_char=span.start(),
                    end_char=span.end(),
                    start=(number * SENTENCE_SECONDS) + position * share,
                    end=(number * SENTENCE_SECONDS) + (position + 1) * share,
                )
                for position, span in enumerate(spans)
            )
            yield SentenceMarks(
                words=words,
                sounds=tuple(
                    Sound(ipa=word.text, start=word.start, end=word.end)
                    for word in words
                ),
            )


class GateTimeoutError(RuntimeError):
    """A test gate stayed closed, so the synthesis fails instead of continuing."""


def _pass_gate(gate: threading.Event) -> None:
    if not gate.wait(timeout=GATE_TIMEOUT_SECONDS):
        message = "gate stayed closed"
        raise GateTimeoutError(message)


class GatedSpeaking:
    """A synthesis fake whose first and last PCM chunks each wait for a gate."""

    model_name = "gated-voice"
    ready = True
    retain_when_inactive = False
    sample_rate = SPEAK_SAMPLE_RATE

    def __init__(self, *, hold_last_chunk: bool = False) -> None:
        """Start with every gate open or the last chunk held."""
        self.entered_first_step = threading.Event()
        self.release_first_step = threading.Event()
        self.entered_last_step = threading.Event()
        self.release_last_chunk = threading.Event()
        if not hold_last_chunk:
            self.release_last_chunk.set()
        self._lock = threading.Lock()
        self.active_syntheses = 0
        self.most_concurrent_syntheses = 0
        self.audio = sine_pcm(0.05, rate=self.sample_rate)

    def release_all(self) -> None:
        """Open every gate so a synthesis blocked by a failed test can finish."""
        self.release_first_step.set()
        self.release_last_chunk.set()

    def load(self) -> None:
        """Mark the engine ready."""
        self.ready = True

    def pcm_chunks(
        self, text: str, language: str, instructions: str | None = None
    ) -> Iterator[bytes]:
        """Yield the tone in two chunks, gated by the test's events."""
        del text, language, instructions
        with self._lock:
            self.active_syntheses += 1
            self.most_concurrent_syntheses = max(
                self.most_concurrent_syntheses, self.active_syntheses
            )
        try:
            self.entered_first_step.set()
            _pass_gate(self.release_first_step)
            mid = (len(self.audio) // 2) // BYTES_PER_SAMPLE * BYTES_PER_SAMPLE
            yield self.audio[:mid]
            self.entered_last_step.set()
            _pass_gate(self.release_last_chunk)
            yield self.audio[mid:]
        finally:
            with self._lock:
                self.active_syntheses -= 1


class GatedEngine(FakeSpeaking):
    """An engine whose load and close each wait for a gate, and whose close may fail."""

    def __init__(
        self,
        *,
        hold_load: bool = False,
        hold_close: bool = False,
        close_fails: bool = False,
    ) -> None:
        """Start with every gate open unless held; `close_fails` makes `close` raise."""
        super().__init__(ready=False)
        self.entered_load = threading.Event()
        self.release_load = threading.Event()
        self.entered_close = threading.Event()
        self.release_close = threading.Event()
        self._close_fails = close_fails
        if not hold_load:
            self.release_load.set()
        if not hold_close:
            self.release_close.set()

    def release_all(self) -> None:
        """Open every gate so a call blocked by a failed test can finish."""
        self.release_load.set()
        self.release_close.set()

    def load(self) -> None:
        """Become ready once the load gate opens."""
        self.entered_load.set()
        _pass_gate(self.release_load)
        self.ready = True

    def close(self) -> None:
        """End once the close gate opens, then raise when built to fail."""
        self.entered_close.set()
        _pass_gate(self.release_close)
        if self._close_fails:
            message = "close failed"
            raise RuntimeError(message)


def noting_slot_waits(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """An event set when a voice slot built from now on waits on its state condition.

    The slot holds its lock from the check it waits on until the wait releases
    it, so a test that resumes on the event finds the slot waiting.
    """
    waited = threading.Event()

    class NotingCondition(threading.Condition):
        def wait(self, timeout: float | None = None) -> bool:
            waited.set()
            return super().wait(timeout)

    monkeypatch.setattr(
        voice_slot,
        "threading",
        types.SimpleNamespace(
            Lock=threading.Lock, Condition=NotingCondition, Thread=threading.Thread
        ),
    )
    return waited


def _a_fake_speaking(_voice: VoiceId) -> SpeakingEngine:
    return FakeSpeaking()


def _no_card_memory() -> int:
    return 0


def fake_dependencies(
    build: Callable[[VoiceId], SpeakingEngine] = _a_fake_speaking,
    *,
    missing: tuple[str, ...] = (),
) -> RuntimeDependencies:
    """Engines from `build`, with `missing` absent for every voice."""
    return RuntimeDependencies(
        catalogue=CATALOGUE,
        engine_factory=build,
        missing_artifacts=lambda _voice: missing,
    )


def fake_runtime(
    build: Callable[[VoiceId], SpeakingEngine] = _a_fake_speaking,
    *,
    voices: Collection[VoiceId] = (VoiceId.THORSTEN,),
    hearing: Hearing | None = None,
    memory_probe: Callable[[], int] = _no_card_memory,
    load_gpu_voices_at_start: bool = False,
) -> Runtime:
    """A runtime offering `voices` over `build`; nothing loads until `load`."""
    return Runtime(
        voices,
        dependencies=fake_dependencies(build),
        hearing=hearing,
        memory_probe=memory_probe,
        load_gpu_voices_at_start=load_gpu_voices_at_start,
    )
