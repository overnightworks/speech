"""A fake hearing engine and the hearing built over it."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from speech_client.wire import Language
from speech_service.admission_gate import Lease
from speech_service.hearing import DRAIN_TURN_SECONDS, Heard, Hearing
from tests.support.detector_support import LevelDetector

if TYPE_CHECKING:
    from speech_service.clock import Clock
    from speech_service.hearing import HearingEngine
    from speech_service.sound_events import SoundTaggers

HEARD_TEXT = "Guten Tag"
WAIT_SECONDS = 5.0
AUDIO = b"\0\0" * 160


class FakeHearing:
    """A hearing engine at the port: it answers a fixed text, or holds its decode.

    It says it heard in `heard_in`, or in the main language of the set when unset.
    """

    model_name = "fake-ear"

    def __init__(
        self,
        text: str = HEARD_TEXT,
        *,
        load_error: Exception | None = None,
        hold: bool = False,
        hold_load: bool = False,
    ) -> None:
        """Answer `text`; fail the load with `load_error`; hold decodes if `hold`.

        With `hold_load` the load waits for `load_release`, announced by `load_entered`.
        """
        self.text = text
        self._load_error = load_error
        self.load_entered = threading.Event()
        self.load_release = threading.Event()
        if not hold_load:
            self.load_release.set()
        self.closed = 0
        self.heard: list[tuple[int, tuple[Language, ...]]] = []
        self.heard_voiced: list[float] = []
        self.heard_in: Language | None = None
        self.measures: tuple[float, float] | None = None
        self.entered = threading.Event()
        self.release = threading.Event()
        if not hold:
            self.release.set()
        self._guard = threading.Lock()
        self._active = 0
        self.most_concurrent = 0
        self.fail_transcription = False

    def load(self) -> None:
        """Wait for the test's release, then raise the load error, if one was set."""
        self.load_entered.set()
        self.load_release.wait(WAIT_SECONDS)
        if self._load_error is not None:
            raise self._load_error

    def open_detector(self) -> LevelDetector:
        """A detector that hears loud windows as speech."""
        return LevelDetector()

    def transcribe(
        self,
        pcm: bytes,
        languages: tuple[Language, ...],
        voiced_seconds: float = 0.0,
    ) -> Heard:
        """Record the audio and the set, wait for the test's release, answer."""
        with self._guard:
            self.heard.append((len(pcm), languages))
            self.heard_voiced.append(voiced_seconds)
            self._active += 1
            self.most_concurrent = max(self.most_concurrent, self._active)
        try:
            self.entered.set()
            if not self.release.wait(timeout=WAIT_SECONDS):
                message = "the decode was never released"
                raise TimeoutError(message)
            if self.fail_transcription:
                raise RuntimeError(self.text)
            language = self.heard_in or languages[0]
            if self.measures is None:
                return Heard(self.text, language)
            return Heard(self.text, language, *self.measures)
        finally:
            with self._guard:
                self._active -= 1

    def close(self) -> None:
        """Count a release of the engine's resources."""
        self.closed += 1


def loaded(
    engine: FakeHearing | None,
    clock: Clock,
    *,
    sounds: SoundTaggers | None = None,
    drain_turn_seconds: float = DRAIN_TURN_SECONDS,
) -> Hearing:
    """Hearing over `engine` and `sounds`, loaded; its deadlines are on `clock`."""
    hearing = Hearing(
        engine,
        clock,
        sounds=sounds,
        drain_turn_seconds=drain_turn_seconds,
    )
    hearing.load()
    return hearing


def transcribe(engine: HearingEngine) -> str:
    """The text `engine` hears in `AUDIO`, as a job for `Hearing.submit`."""
    return engine.transcribe(AUDIO, (Language.DE,)).text


class CountedLease:
    """A lease that counts how often its resource was given back."""

    def __init__(self) -> None:
        """Start with nothing given back."""
        self.released = 0
        self.lease = Lease(self._release)

    def _release(self) -> None:
        self.released += 1
