"""Hearing: the engine port, the gate its decodes pass and their one worker."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from speech_service.admission_gate import AdmissionGate, Lease
from speech_service.sound_events import DIRECTORY_SETTING, SWITCH

if TYPE_CHECKING:
    from collections.abc import Callable

    from speech_client.wire import Language
    from speech_service.clock import Clock
    from speech_service.sound_events import (
        Scores,
        SoundStream,
        SoundTaggers,
        SoundWindow,
    )
    from speech_service.voice_windows import SpeechDetector

logger = logging.getLogger(__name__)

DRAIN_TURN_SECONDS: Final = 30.0
_SETTING: Final = "SPEECH_HEARING_MODEL"
# A window is no speech, and adds no words, when its no-speech probability is above
# the first and its average log probability not above the second: faster-whisper's
# own skip, applied here so that the measures of a skipped window are still reported.
NO_SPEECH_THRESHOLD: Final = 0.6
LOG_PROB_THRESHOLD: Final = -1.0


class ResourceUnavailableError(Exception):
    """The load failed for want of a resource: a card, its libraries or room on it."""


@dataclass(frozen=True, slots=True)
class Heard:
    """The words of one decode, the language it was decoded in and its measures.

    The measures are those of the decode's first segment, a skipped one included, and
    `None` when the decode yielded no segment.
    """

    text: str
    language: Language
    no_speech_prob: float | None = None
    avg_logprob: float | None = None


class HearingEngine(Protocol):
    """A resident hearing model."""

    model_name: str

    def load(self) -> None:
        """Load the weights, or raise `ResourceUnavailableError` or another error."""
        ...

    def open_detector(self) -> SpeechDetector:
        """A detector at the start of one live session's audio, once loaded."""
        ...

    def transcribe(
        self,
        pcm: bytes,
        languages: tuple[Language, ...],
        voiced_seconds: float = 0.0,
    ) -> Heard:
        """The words in 16 kHz mono 16-bit PCM, and the language they were heard in.

        `languages` is ordered, non-empty and unique; its first element is the main
        language, heard when the set holds one language or the language is not known.
        `voiced_seconds` are those of `pcm`'s speech windows; a recording has no turns
        and names no language, so it leaves them out. A window whose measures meet
        `NO_SPEECH_THRESHOLD` and `LOG_PROB_THRESHOLD` adds no words, and the
        measures are reported all the same.
        """
        ...

    def close(self) -> None:
        """Free what the engine holds; safe after a failed load."""
        ...


class Hearing:
    """The loaded hearing engine, the gate its decodes pass and their one worker."""

    def __init__(
        self,
        engine: HearingEngine | None,
        clock: Clock,
        *,
        sounds: SoundTaggers | None = None,
        drain_turn_seconds: float = DRAIN_TURN_SECONDS,
    ) -> None:
        """Hold `engine`, or none when no hearing model is configured.

        The gate's deadlines, and so the live sessions', are on `clock`. A drain
        lets an open turn run `drain_turn_seconds` before it is cut. `sounds` is the
        sound model that loads once the engine is ready, or none when sound events
        are off.
        """
        self._engine = engine
        self._sounds = sounds
        self._drain_turn_seconds = drain_turn_seconds
        self._ready: HearingEngine | None = None
        self.gate = AdmissionGate(clock)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hearing")
        self._sessions = 0
        self._no_sessions = asyncio.Event()
        self._no_sessions.set()
        self._recordings = 0
        self._recordings_guard = threading.Lock()
        self._ready_guard = threading.Lock()
        self._drain_began_at = math.inf

    def load(self) -> None:
        """Load the engine, then the sound model.

        A load that fails for want of the resource leaves hearing unavailable and
        frees what it allocated; the sound model then does not load. Any other
        failure, a sound model's included, raises naming the setting, and frees the
        engine.
        """
        engine = self._engine
        if engine is None:
            return
        failure: str | None = None
        try:
            engine.load()
        except ResourceUnavailableError:
            logger.exception(
                "hearing_model.unavailable", extra={"model": engine.model_name}
            )
        except Exception:
            logger.exception("hearing_model.failed", extra={"model": engine.model_name})
            failure = f"{_SETTING}={engine.model_name} failed to load"
        else:
            failure = self._load_sounds()
            if failure is None:
                self._ready = engine
                logger.info("hearing_model.ready", extra={"model": engine.model_name})
                return
        engine.close()
        if failure is not None:
            raise RuntimeError(failure)

    def _load_sounds(self) -> str | None:
        """Load the sound model; the message of its failure, or `None`."""
        sounds = self._sounds
        if sounds is None:
            return None
        try:
            sounds.load()
        except Exception:
            logger.exception("sound_model.failed")
            sounds.close()
            setting = f"{DIRECTORY_SETTING}={sounds.directory}"
            return f"{setting} failed to load; {SWITCH}=false starts without sounds"
        logger.info("sound_model.ready")
        return None

    def capture(self) -> HearingEngine | None:
        """The loaded engine, or `None` while hearing is unavailable or draining.

        A session or recording already admitted keeps using the engine to its end.
        """
        return None if self.draining else self._ready

    def begin_drain(self) -> None:
        """Admit no new session or recording; the ones admitted run on."""
        if not self.draining:
            self._drain_began_at = self.gate.clock.now()

    @property
    def draining(self) -> bool:
        """Whether the drain began."""
        return self._drain_began_at != math.inf

    def drain_turn_over(self) -> bool:
        """Whether an open turn is due to be cut: the drain's turn bound has passed."""
        return self._drain_age() >= self._drain_turn_seconds

    def drain_left(self, final_wait_seconds: float) -> float:
        """Seconds until the drain's bound: its turn bound plus a final's wait."""
        bound = self._drain_turn_seconds + final_wait_seconds
        return max(0.0, bound - self._drain_age())

    def _drain_age(self) -> float:
        """Seconds since the drain began; every caller runs once it did."""
        return self.gate.clock.now() - self._drain_began_at

    async def sessions_ended(self) -> None:
        """Wait until no live session holds a place."""
        await self._no_sessions.wait()

    def open_detector(self) -> SpeechDetector:
        """A detector at the start of one live session's audio.

        Raises `RuntimeError` while hearing is unavailable.
        """
        engine = self._ready
        if engine is None:
            message = "hearing is unavailable"
            raise RuntimeError(message)
        return engine.open_detector()

    def open_sound_stream(self) -> SoundStream | None:
        """A sound stream at the start of one live session's audio, or `None`.

        There is none while hearing is unavailable or sound events are off.
        """
        if self._ready is None or self._sounds is None:
            return None
        return self._sounds.open_stream()

    def submit_sound(self, window: SoundWindow) -> Future[Scores]:
        """Score `window` on the sound worker, apart from the decode worker.

        Only a session that holds a sound stream calls it, and a stream exists only
        with sound taggers. Raises `RuntimeError` after the close.
        """
        if self._ready is None or self._sounds is None:
            message = "hearing is unavailable"
            raise RuntimeError(message)
        return self._sounds.submit(window)

    def open_session(self, limit: int) -> Lease | None:
        """A place for one live session, or `None` while `limit` sessions are open.

        Called on the event loop only; closing the lease frees the place.
        """
        if self._sessions >= limit:
            return None
        self._sessions += 1
        self._no_sessions.clear()
        return Lease(self._end_session)

    def _end_session(self) -> None:
        self._sessions -= 1
        if not self._sessions:
            self._no_sessions.set()

    def keep_recording(self, limit: int) -> Lease | None:
        """A place to keep one recording's bytes, or `None` while `limit` are kept.

        A recording is kept from its first byte until its decode has returned, so
        `limit` recordings at most are in memory. Closing the lease frees the place
        from any thread, as the decode's worker does.
        """
        with self._recordings_guard:
            if self._recordings >= limit:
                return None
            self._recordings += 1
        return Lease(self._end_recording)

    def _end_recording(self) -> None:
        with self._recordings_guard:
            self._recordings -= 1

    def submit[Result](
        self, lease: Lease, job: Callable[[HearingEngine], Result]
    ) -> Future[Result]:
        """Run `job` on the engine in the one worker, owning `lease` from here on.

        The worker closes the lease when the job returns; a future cancelled before
        it started closes it in its done-callback; a submission that cannot be made
        closes it here. Raises `RuntimeError` when there is no engine, a closed
        hearing's included: the hand-over to the worker and the close's removal of
        the engine are decided under one lock, so a submission is handed over before
        the close or refused.
        """
        with self._ready_guard:
            engine = self._ready
            future = (
                None
                if engine is None
                else self._worker.submit(_run_job, engine, job, lease)
            )
        if future is None:
            lease.close()
            message = "hearing is unavailable"
            raise RuntimeError(message)
        future.add_done_callback(lambda _done: lease.close())
        return future

    def close(self) -> None:
        """Take no new decode, wait for the running one, then free the engine."""
        with self._ready_guard:
            self._ready = None
        self._worker.shutdown(wait=True, cancel_futures=True)
        if self._sounds is not None:
            self._sounds.close()
        if self._engine is not None:
            self._engine.close()

    def health(self) -> dict[str, object]:
        """The contract body of hearing for GET /health."""
        return {
            "model": self._engine.model_name if self._engine else "unavailable",
            "ready": self.capture() is not None,
        }


def _run_job[Result](
    engine: HearingEngine, job: Callable[[HearingEngine], Result], lease: Lease
) -> Result:
    try:
        return job(engine)
    finally:
        lease.close()
