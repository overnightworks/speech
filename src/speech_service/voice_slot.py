"""One voice's engine lifecycle and its admission gate."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from speech_client.wire import VoiceHealth
from speech_service.admission_gate import AdmissionGate
from speech_service.failures import failure_fields, payload_free_chain
from speech_service.speaking import gives_marks

if TYPE_CHECKING:
    from collections.abc import Callable

    from speech_client.wire import VoiceId
    from speech_service.catalogue import Catalogue, CatalogueEntry
    from speech_service.clock import LoopClock
    from speech_service.speaking import SpeakingEngine

logger = logging.getLogger(__name__)

_CLEANUP_FAILED = "speaking engine cleanup failed"


class _Closing(StrEnum):
    """Which engine a failed close belongs to."""

    BUILDING = "building"
    FAILED = "failed"
    DEAD = "dead"
    UNCOMMITTED = "uncommitted"
    SLOT_CLOSED = "slot_closed"


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeDependencies:
    """The catalogue the voices come from, and the seams that check and build them."""

    catalogue: Catalogue
    engine_factory: Callable[[VoiceId], SpeakingEngine]
    missing_artifacts: Callable[[VoiceId], tuple[str, ...]]


class VoiceSlot:
    """The engine one voice speaks with, from its build to its close."""

    def __init__(
        self,
        catalogued: CatalogueEntry,
        dependencies: RuntimeDependencies,
        clock: LoopClock,
    ) -> None:
        """Hold no engine: nothing runs until a load."""
        self.catalogued = catalogued
        self.voice = catalogued.id
        self.speaking: SpeakingEngine | None = None
        self.gate = AdmissionGate(clock)
        self.loading = False
        self._dependencies = dependencies
        self._state_lock = threading.Lock()
        self._state_changed = threading.Condition(self._state_lock)
        self._ready_speaking: SpeakingEngine | None = None
        self._pending_engine: SpeakingEngine | None = None
        self._closing_engine: SpeakingEngine | None = None
        self._load_job: Future[SpeakingEngine | None] | None = None
        self._stopping = False
        self._cleanup_failed = False
        self._fatal_callback: Callable[[], None] = lambda: None

    def load(self) -> None:
        """Build and load the engine, then publish it."""
        engine: SpeakingEngine | None = None
        registered = False
        try:
            engine = self._construct_engine()
            registered = self._register_pending_engine(engine)
            if registered:
                _load_or_raise(self.voice, engine)
                self._publish(engine)
        finally:
            self._finish_loading(engine, registered=registered)

    def shared_load(self) -> Future[SpeakingEngine | None] | None:
        """The voice's one running load, started on its own thread when none runs.

        It resolves with the engine it left ready, or with `None` once a failed
        load has closed and reaped what it built; `None` once the slot stops.
        """
        with self._state_lock:
            if self._stopping:
                return None
            if self._load_job is not None:
                return self._load_job
            job: Future[SpeakingEngine | None] = Future()
            # A running future refuses `cancel`, so no waiter can end the shared load.
            job.set_running_or_notify_cancel()
            self._load_job = job
            self.loading = True
        threading.Thread(
            target=self._run_load_job,
            args=(job,),
            name=f"speech-voice-load-{self.voice.value}",
        ).start()
        return job

    def capture(self) -> SpeakingEngine | None:
        """Capture one stable engine for an entire streaming response.

        It takes only the state lock, which every holder keeps briefly, so a
        caller on the event loop is never held up by a failed engine's close;
        `reconcile_failed_active` or the next load does that, off the loop.
        """
        with self._state_lock:
            return self._capturable()

    def begin_shutdown(self) -> None:
        """Refuse new work before the server starts its own shutdown."""
        with self._state_changed:
            self._stopping = True
            self._state_changed.notify_all()

    def abandon_load(self) -> None:
        """Close the engine a load is building, so its waiters are refused.

        Blocks while the engine closes; call it off the event loop.
        """
        with self._state_lock:
            building, self._pending_engine = self._pending_engine, None
        if building is not None:
            self._closed(building, _Closing.BUILDING)

    def set_fatal_callback(self, callback: Callable[[], None]) -> None:
        """Route an owned engine failure to the service orchestrator."""
        with self._state_lock:
            self._fatal_callback = callback
            engines = [self._pending_engine, self.speaking]
        for engine in _unique_engines(engines):
            setter = getattr(engine, "set_fatal_callback", None)
            if callable(setter):
                setter(callback)

    def close(self) -> None:
        """Close the pending and the active engine, then wait for a running load.

        It raises once any cleanup of the slot failed, the running load's included.
        """
        with self._state_changed:
            self._stopping = True
            self._state_changed.notify_all()
            while self._closing_engine is not None:
                self._state_changed.wait()
            engines = [self._pending_engine, self.speaking]
            self._pending_engine = None
            self.speaking = None
            self._ready_speaking = None
        for engine in _unique_engines(engines):
            self._closed(engine, _Closing.SLOT_CLOSED)
        with self._state_changed:
            while self._load_job is not None:
                self._state_changed.wait()
            cleanup_failed = self._cleanup_failed
        if cleanup_failed:
            raise RuntimeError(_CLEANUP_FAILED)

    def reconcile_failed_active(self) -> None:
        """Close an active engine that stopped being ready."""
        with self._state_lock:
            active = self.speaking
            if active is None:
                return
            if active.ready:
                self._ready_speaking = active
                return
            if active is not self._ready_speaking or self.loading or self._stopping:
                return
            self.speaking = None
            self._ready_speaking = None
            self._closing_engine = active
        try:
            self._closed(active, _Closing.FAILED)
        finally:
            with self._state_changed:
                self._closing_engine = None
                self._state_changed.notify_all()

    def health(self, *, ready: bool) -> VoiceHealth:
        """The voice's part of GET /health: its catalogue facts, and `ready`."""
        with self._state_lock:
            speaking = self.speaking
        engine = self.catalogued.engine
        loaded = speaking is not None
        return VoiceHealth(
            model=engine.wire_model,
            name=self.catalogued.name,
            languages=self.catalogued.languages,
            takes_instructions=engine.takes_instructions,
            gives_marks=gives_marks(speaking),
            ready=loaded and ready,
            sample_rate=(
                speaking.sample_rate
                if speaking is not None
                else engine.sample_rate_before_load
            ),
        )

    def _run_load_job(self, job: Future[SpeakingEngine | None]) -> None:
        try:
            if self._retire_dead_engine():
                self.load()
        # its waiters read the outcome as the slot's readiness
        except Exception as error:
            logger.exception(
                "voice_load.failed",
                extra={**failure_fields(error), "voice": self.voice.value},
                exc_info=payload_free_chain(error),
            )
        finally:
            with self._state_changed:
                self.loading = False
                self._load_job = None
                loaded = self._capturable()
                self._state_changed.notify_all()
            job.set_result(loaded)

    def _retire_dead_engine(self) -> bool:
        """Close the engine a crash left, before any new one; whether a load is due."""
        with self._state_changed:
            while self._closing_engine is not None:
                self._state_changed.wait()
            dead = self.speaking
            if dead is not None and dead.ready:
                return False
            self.speaking = None
            self._ready_speaking = None
        return dead is None or self._closed(dead, _Closing.DEAD)

    def _closed(self, engine: SpeakingEngine, closing: _Closing) -> bool:
        """Close `engine`; a failed close is fatal, because a server may remain."""
        try:
            engine.close()
        except Exception:
            logger.exception(
                "engine_close.failed",
                extra={"voice": self.voice.value, "closing": closing.value},
            )
            with self._state_lock:
                self._cleanup_failed = True
            self._fatal_callback()
            return False
        return True

    def _capturable(self) -> SpeakingEngine | None:
        """The engine a request may speak with now; the caller holds the state lock."""
        speaking = self.speaking
        if self.loading or self._stopping or speaking is None or not speaking.ready:
            return None
        return speaking

    def _construct_engine(self) -> SpeakingEngine:
        missing = self._dependencies.missing_artifacts(self.voice)
        if missing:
            logger.error(
                "voice_files.missing",
                extra={
                    "voice": self.voice.value,
                    "reason": "not_installed",
                    "missing_file_count": len(missing),
                },
            )
            message = f"voice {self.voice.value} is not installed"
            raise RuntimeError(message)
        engine = self._dependencies.engine_factory(self.voice)
        setter = getattr(engine, "set_fatal_callback", None)
        if callable(setter):
            setter(self._fatal_callback)
        return engine

    def _register_pending_engine(self, engine: SpeakingEngine) -> bool:
        with self._state_lock:
            if self._stopping:
                return False
            self._pending_engine = engine
            return True

    def _publish(self, engine: SpeakingEngine) -> None:
        with self._state_lock:
            if self._stopping:
                return
            self.speaking = engine
            self._ready_speaking = engine if engine.ready else None
            self._pending_engine = None

    def _finish_loading(
        self, engine: SpeakingEngine | None, *, registered: bool
    ) -> None:
        with self._state_lock:
            self.loading = False
            still_pending = registered and self._pending_engine is engine
            if still_pending:
                self._pending_engine = None
        if engine is not None and (still_pending or not registered):
            self._closed(engine, _Closing.UNCOMMITTED)


def _unique_engines(
    engines: list[SpeakingEngine | None],
) -> list[SpeakingEngine]:
    unique: list[SpeakingEngine] = []
    identities: set[int] = set()
    for engine in engines:
        if engine is not None and id(engine) not in identities:
            identities.add(id(engine))
            unique.append(engine)
    return unique


def _load_or_raise(voice: VoiceId, engine: SpeakingEngine) -> None:
    try:
        engine.load()
    except Exception:
        logger.exception("voice_load.failed", extra={"voice": voice.value})
        message = f"voice {voice.value} failed to load"
        raise RuntimeError(message) from None
