"""Serving binds the configured address first and ends with the listener closed."""

import asyncio
import dataclasses
import logging
import os
import signal
import socket
import threading
import traceback
from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from speech_provider_contract import QwenSpeaker

from speech_client.wire import VOICES, Language, VoiceId
from speech_service import __main__
from speech_service.__main__ import StopPolicy
from speech_service.config import Settings
from speech_service.hearing import Hearing
from speech_service.loop_clock import LoopClock
from speech_service.onnxruntime_telemetry import ONNXRUNTIME_TELEMETRY_SWITCH
from speech_service.provider_process import ProviderLaunch, ProviderProcess
from speech_service.speaking import QwenSpeaking
from tests.support.fakes_support import FakeSpeaking, fake_runtime
from tests.support.gpu_voice_support import started_service
from tests.support.hear_support import WAIT_SECONDS, FakeHearing, loaded
from tests.support.identity_support import write_caller_configuration
from tests.support.launcher_support import (
    LoadOutcome,
    closed_provider,
    provider_launcher,
    release_load,
    replace_spawned,
    server_starts,
)
from tests.support.log_support import log_field
from tests.support.serve_support import RecordedStops, serve_runtime
from tests.support.tcp_server_support import free_loopback_port, listens_on

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    import subprocess
    from collections.abc import Callable, Coroutine
    from pathlib import Path

    from starlette.types import ASGIApp

    from speech_service.service import Runtime


def _serving_settings(directory: Path, **changes: object) -> Settings:
    """Settings that start `serve` in `directory` with a valid caller configuration."""
    return Settings.model_validate(
        {
            "port": free_loopback_port(),
            "config_file": write_caller_configuration(directory),
        }
        | changes
    )


class _BlockedSpeaking(FakeSpeaking):
    def __init__(self, started: threading.Event, release: threading.Event) -> None:
        super().__init__(ready=False)
        self._started = started
        self._release = release

    def load(self) -> None:
        self._started.set()
        assert self._release.wait(timeout=5)
        self.ready = True


class _HealthServer:
    def __init__(
        self,
        *,
        started: threading.Event,
        release: threading.Event,
        observed: dict[str, object],
    ) -> None:
        self._app: ASGIApp | None = None
        self._started = started
        self._release = release
        self._observed = observed
        self.should_exit = False

    def use(self, app: ASGIApp) -> None:
        self._app = app

    async def serve(self, *, sockets: list[socket.socket] | None = None) -> None:
        del sockets
        assert await asyncio.to_thread(self._started.wait, 5)
        assert self._app is not None
        self._observed.update(TestClient(self._app).get("/health").json())
        self._release.set()


class _ShutdownOnlyServer:
    """A server that ends only when its orchestrator requests shutdown."""

    def __init__(self) -> None:
        self._stopped = asyncio.Event()

    @property
    def should_exit(self) -> bool:
        return self._stopped.is_set()

    @should_exit.setter
    def should_exit(self, value: bool) -> None:
        if value:
            self._stopped.set()

    async def serve(self, *, sockets: list[socket.socket] | None = None) -> None:
        del sockets
        await asyncio.wait_for(self._stopped.wait(), WAIT_SECONDS)


class _SignalledServer(_ShutdownOnlyServer):
    """A server that SIGTERMs the process once it runs, or once `after` is set."""

    def __init__(self, after: threading.Event | None = None) -> None:
        super().__init__()
        self._after = after

    async def serve(self, *, sockets: list[socket.socket] | None = None) -> None:
        if self._after is not None:
            assert await asyncio.to_thread(self._after.wait, 5)
        os.kill(os.getpid(), signal.SIGTERM)
        await super().serve(sockets=sockets)


class _ReadyLine(logging.Handler):
    """Sets its event once the process has written its ready line."""

    def __init__(self) -> None:
        super().__init__()
        self.written = asyncio.Event()

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() == "process.ready":
            self.written.set()


class _StoppedOnceReady(_ShutdownOnlyServer):
    """A server that SIGTERMs the process once the ready line is written."""

    def __init__(self, ready: asyncio.Event) -> None:
        super().__init__()
        self._ready = ready

    async def serve(self, *, sockets: list[socket.socket] | None = None) -> None:
        await asyncio.wait_for(self._ready.wait(), WAIT_SECONDS)
        os.kill(os.getpid(), signal.SIGTERM)
        await super().serve(sockets=sockets)


def _serve_until_it_ends(
    settings: Settings,
    runtime: Runtime,
    make_server: Callable[[ASGIApp], __main__.ControlServer],
) -> int:
    """Serve `runtime` on `make_server`'s server with no signal installed."""
    stop = StopPolicy(install_signals=RecordedStops(), make_server=make_server)
    return asyncio.run(serve_runtime(settings, runtime, stop))


def _events(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def test_the_process_writes_its_ready_and_stop_lines(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = fake_runtime(lambda _voice: FakeSpeaking())
    ready = _ReadyLine()
    caplog.set_level(logging.INFO)
    logging.getLogger(__main__.__name__).addHandler(ready)

    try:
        outcome = asyncio.run(
            serve_runtime(
                _serving_settings(tmp_path),
                runtime,
                StopPolicy(make_server=lambda _app: _StoppedOnceReady(ready.written)),
            )
        )
    finally:
        logging.getLogger(__main__.__name__).removeHandler(ready)

    assert outcome == 0
    events = _events(caplog)
    assert events.index("process.ready") < events.index("process.stopped")
    (stopped,) = [r for r in caplog.records if r.getMessage() == "process.stopped"]
    assert log_field(stopped, "exit_code", int) == 0


def test_failed_loader_stops_the_server_and_closes_the_listener(tmp_path: Path) -> None:
    runtime = fake_runtime(lambda _voice: FakeSpeaking(fail=True))
    settings = _serving_settings(tmp_path)

    outcome = _serve_until_it_ends(
        settings, runtime, lambda _app: _ShutdownOnlyServer()
    )

    assert outcome == 1
    assert not listens_on(settings.port)


def test_an_offered_piper_voice_without_its_files_ends_the_start_naming_the_voice(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _serving_settings(tmp_path).model_copy(
        update={"voices": frozenset({VoiceId.NORMAN}), "voice_cache": tmp_path}
    )

    outcome = asyncio.run(
        __main__.serve(
            settings, StopPolicy(make_server=lambda _app: _ShutdownOnlyServer())
        )
    )

    assert outcome == 1
    (missing,) = [r for r in caplog.records if r.getMessage() == "voice_files.missing"]
    assert log_field(missing, "voice", str) == VoiceId.NORMAN.value
    assert log_field(missing, "reason", str) == "not_installed"
    assert log_field(missing, "missing_file_count", int) > 0
    assert not hasattr(missing, "hint")
    assert not listens_on(settings.port)


class _ObservedSpeaking(QwenSpeaking):
    def __init__(self, process: ProviderProcess, closed: threading.Event) -> None:
        super().__init__(process, QwenSpeaker.RYAN, (Language.DE,))
        self._observed_close = closed

    def close(self) -> None:
        try:
            super().close()
        finally:
            self._observed_close.set()


def _runtime_over_observed_engine(
    tmp_path: Path, closed: threading.Event
) -> tuple[Runtime, Path]:
    root, cache = closed_provider(tmp_path, "held-ready")
    engine = _ObservedSpeaking(
        ProviderProcess(
            ProviderLaunch(
                executable=provider_launcher(root), arguments=("--cache", str(cache))
            )
        ),
        closed,
    )
    runtime = fake_runtime(lambda _voice: engine)
    return runtime, cache


def test_shutdown_closes_a_pending_real_adapter_before_awaiting_its_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned = threading.Event()
    closed = threading.Event()
    runtime, cache = _runtime_over_observed_engine(tmp_path, closed)

    def note_the_spawn(
        process: subprocess.Popen[bytes], _keywords: dict[str, object]
    ) -> subprocess.Popen[bytes]:
        spawned.set()
        return process

    server = _SignalledServer(spawned)

    released = threading.Event()

    def release_the_load() -> None:
        released.set()
        (pid,) = server_starts(cache)
        release_load(cache, pid, LoadOutcome.READY)

    # Only a missing close would need it: the load then waits for its release.
    watchdog = threading.Timer(5, release_the_load)

    replace_spawned(monkeypatch, note_the_spawn)

    watchdog.start()
    try:
        outcome = asyncio.run(
            serve_runtime(
                _serving_settings(tmp_path),
                runtime,
                StopPolicy(make_server=lambda _app: server),
            )
        )
    finally:
        watchdog.cancel()

    assert outcome == 0
    assert closed.is_set()
    assert not released.is_set()


def test_owned_speaking_failure_stops_the_server_and_returns_failure(
    tmp_path: Path,
) -> None:
    handed = threading.Event()
    failed = threading.Event()

    class FatalSpeaking(FakeSpeaking):
        def __init__(self) -> None:
            super().__init__()
            self._callback: Callable[[], None] = lambda: None

        def load(self) -> None:
            assert failed.wait(WAIT_SECONDS)
            super().load()

        def set_fatal_callback(self, callback: Callable[[], None]) -> None:
            self._callback = callback
            handed.set()

        def fail(self) -> None:
            self._callback()
            failed.set()

    speaking = FatalSpeaking()
    runtime = fake_runtime(lambda _voice: speaking)

    class FailingServer(_ShutdownOnlyServer):
        async def serve(self, *, sockets: list[socket.socket] | None = None) -> None:
            assert await asyncio.to_thread(handed.wait, WAIT_SECONDS)
            speaking.fail()
            await super().serve(sockets=sockets)

    server = FailingServer()

    settings = _serving_settings(tmp_path)

    outcome = _serve_until_it_ends(settings, runtime, lambda _app: server)

    assert outcome == 1
    assert server.should_exit
    assert not listens_on(settings.port)


def test_orchestrator_serves_health_from_its_loading_runtime(tmp_path: Path) -> None:
    """WIRE-123: orchestrator serves health from its loading runtime."""
    started = threading.Event()
    release = threading.Event()
    observed: dict[str, object] = {}
    card_memory_mb = 42

    runtime = fake_runtime(
        lambda _voice: _BlockedSpeaking(started, release),
        memory_probe=lambda: card_memory_mb,
    )

    def healthy_server(app: ASGIApp) -> _HealthServer:
        server = _HealthServer(started=started, release=release, observed=observed)
        server.use(app)
        return server

    settings = _serving_settings(tmp_path)

    outcome = _serve_until_it_ends(settings, runtime, healthy_server)

    assert outcome == 1
    assert observed["speaking"] == {
        "ready": False,
        "voices": {
            VoiceId.THORSTEN.value: {
                "model": VOICES[VoiceId.THORSTEN].model,
                "name": VOICES[VoiceId.THORSTEN].name,
                "languages": [*VOICES[VoiceId.THORSTEN].languages],
                "takes_instructions": VOICES[VoiceId.THORSTEN].takes_instructions,
                "gives_marks": {"words": False, "sounds": False},
                "ready": False,
                "sample_rate": 0,
            }
        },
    }
    assert observed["card_memory_mb"] == card_memory_mb


def test_signal_exit_is_zero_and_closes_the_listener(tmp_path: Path) -> None:
    runtime = fake_runtime()

    settings = _serving_settings(tmp_path)

    outcome = asyncio.run(
        serve_runtime(
            settings,
            runtime,
            StopPolicy(
                install_signals=lambda stopping: stopping.set(),
                make_server=lambda _app: _ShutdownOnlyServer(),
            ),
        )
    )

    assert outcome == 0
    assert not listens_on(settings.port)


def _signalled_stop(
    tmp_path: Path,
    hearing: Hearing,
    policy: StopPolicy,
    after: threading.Event | None = None,
) -> Coroutine[object, object, int]:
    """Serve over `hearing` with a server that SIGTERMs the process once it runs.

    With `after` the SIGTERM waits until that event is set.
    """
    runtime = fake_runtime(hearing=hearing)
    settings = _serving_settings(tmp_path, hearing_final_wait_seconds=0.05)

    def signalled_server(_app: ASGIApp) -> _SignalledServer:
        return _SignalledServer(after)

    served = dataclasses.replace(policy, make_server=signalled_server)
    return serve_runtime(settings, runtime, served)


def test_a_session_that_outlasts_the_drain_bound_leaves_the_exit_zero(
    tmp_path: Path,
) -> None:
    """WIRE-147: the drain ends at its bound, whatever still runs."""
    hearing = loaded(FakeHearing(), LoopClock(), drain_turn_seconds=0.0)
    place = hearing.open_session(1)
    assert place is not None
    serving = _signalled_stop(tmp_path, hearing, StopPolicy(grace_seconds=0.05))

    outcome = asyncio.run(serving)

    assert outcome == 0


def test_engines_that_will_not_close_end_the_process_through_the_abort_with_zero(
    tmp_path: Path,
) -> None:
    """WIRE-147: a decode that cannot be interrupted does not hold the exit."""
    engine = FakeHearing(hold=True)
    hearing = loaded(engine, LoopClock())
    lease = hearing.gate.try_acquire()
    assert lease is not None
    decode = hearing.submit(lease, lambda ear: ear.transcribe(b"", (Language.DE,)))
    assert engine.entered.wait(WAIT_SECONDS)
    aborted: list[int] = []
    policy = StopPolicy(grace_seconds=0.05, abort=aborted.append)
    serving = _signalled_stop(tmp_path, hearing, policy)

    outcome = asyncio.run(serving)

    engine.release.set()
    decode.result(WAIT_SECONDS)
    assert outcome == 0
    assert aborted == [0]


def test_a_hearing_load_that_will_not_end_ends_the_process_through_the_abort_with_zero(
    tmp_path: Path,
) -> None:
    """WIRE-147: a load that cannot be interrupted does not hold the exit."""
    engine = FakeHearing(hold_load=True)
    aborted: list[int] = []
    policy = StopPolicy(grace_seconds=0.05, abort=aborted.append)
    serving = _signalled_stop(
        tmp_path, Hearing(engine, LoopClock()), policy, engine.load_entered
    )

    async def stopped_during_the_load() -> int:
        try:
            return await serving
        finally:
            engine.load_release.set()

    outcome = asyncio.run(stopped_during_the_load())

    assert outcome == 0
    assert aborted == [0]


def test_server_ending_on_its_own_returns_failure_and_closes_the_listener(
    tmp_path: Path,
) -> None:
    runtime = fake_runtime()

    class Server:
        should_exit = False

        async def serve(self, *, sockets: list[socket.socket] | None = None) -> None:
            del sockets

    settings = _serving_settings(tmp_path)

    outcome = _serve_until_it_ends(settings, runtime, lambda _app: Server())

    assert outcome == 1
    assert not listens_on(settings.port)


@pytest.mark.parametrize(
    "file_name",
    [None, "absent.toml"],
    ids=["unset", "missing"],
)
def test_serve_refuses_to_start_without_a_readable_caller_configuration(
    tmp_path: Path,
    file_name: str | None,
) -> None:
    """WIRE-112: serve refuses to start without a readable configuration."""
    settings = _serving_settings(
        tmp_path,
        config_file=None if file_name is None else tmp_path / file_name,
        catalogue_file=tmp_path / "no-catalogue.toml",
    )

    serving = __main__.serve(settings)

    with pytest.raises(ValueError, match="SPEECH_CONFIG_FILE") as refusal:
        asyncio.run(serving)
    rendered = "".join(traceback.format_exception(refusal.value))
    assert str(tmp_path) not in rendered


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "192.0.2.1"],
    ids=["address taken", "host not on this machine"],
)
def test_serve_exits_nonzero_naming_the_address_before_any_runtime_work(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    host: str,
) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        settings = _serving_settings(
            tmp_path,
            host=host,
            port=port,
            catalogue_file=tmp_path / "no-catalogue.toml",
        )

        outcome = asyncio.run(__main__.serve(settings))

    assert outcome == 1
    (record,) = [r for r in caplog.records if r.getMessage() == "listener.failed"]
    assert log_field(record, "port", int) == port
    assert not hasattr(record, "host")


@pytest.mark.parametrize(
    ("before", "expected"),
    [(None, "1"), ("0", "0")],
    ids=["unset_is_switched_off", "operator_value_stays"],
)
def test_start_sets_onnxruntime_telemetry_off_before_engines_unless_named(
    tmp_path: Path, before: str | None, expected: str
) -> None:
    with started_service(
        tmp_path,
        environment_changes={ONNXRUNTIME_TELEMETRY_SWITCH: before},
    ) as service:
        assert service.telemetry_switch_at_piper_load() == expected
