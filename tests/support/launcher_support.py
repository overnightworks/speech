"""A fake `speech-qwen-server` and the readers of what it observed."""

import ast
import inspect
import os
import subprocess
import sys
import time
import types
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from pydantic import TypeAdapter
from quiet_handler import QuietRequestHandler

from speech_service.provider_process import (
    ProviderId,
    ProviderLaunch,
    ProviderProcess,
    provider_entrypoint,
)
from speech_service.speaking import QwenSpeaking
from tests.support.poll_support import wait_until

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest
    from speech_provider_contract import QwenSpeaker

    from speech_client.wire import Language

SERVER_WAIT_SECONDS = 10.0
_FAKE_LAUNCHER = Path(__file__).with_name("fake_launcher.py")
_REQUEST = TypeAdapter(dict[str, object])


class ServerArguments(TypedDict):
    """The command line a fake server was started with."""

    expected_parent_pid: int
    cache: str
    socket: str


# The server's working directory, environment, pid and arguments.
_OBSERVED = TypeAdapter(tuple[str, dict[str, str], int, ServerArguments])


def provider_launcher(root: Path) -> Path:
    """Return the launcher path the service resolves under a provider root."""
    entrypoint = provider_entrypoint(root, ProviderId.QWEN)
    assert entrypoint is not None
    return entrypoint


def qwen_voice(
    root: Path, cache: Path, speaker: QwenSpeaker, languages: tuple[Language, ...]
) -> QwenSpeaking:
    """Build the Qwen voice over the fake launcher under `root`, not yet loaded."""
    return QwenSpeaking(provider_process(root, cache), speaker, languages)


def closed_provider(tmp_path: Path, behavior: str = "normal") -> tuple[Path, Path]:
    """Write the fake launcher under a provider root; return that root and its cache."""
    root = tmp_path / "providers"
    entrypoint = provider_launcher(root)
    entrypoint.parent.mkdir(parents=True, exist_ok=True)
    # The launcher runs from a copy, so it is told where its own import lives.
    imports = str(Path(inspect.getfile(QuietRequestHandler)).parent)
    entrypoint.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.append({imports!r})\n"
        f"{_FAKE_LAUNCHER.read_text(encoding='utf-8')}",
        encoding="utf-8",
    )
    entrypoint.chmod(0o700)
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "behavior").write_text(behavior, encoding="utf-8")
    return root, cache


def provider_process(root: Path, cache: Path) -> ProviderProcess:
    """A process over the fake launcher under `root`, not yet loaded."""
    return ProviderProcess(
        ProviderLaunch(
            executable=provider_launcher(root), arguments=("--cache", str(cache))
        )
    )


def provider_server(tmp_path: Path, behavior: str = "normal") -> ProviderProcess:
    """A process over a fake launcher of `behavior` under `tmp_path`, not yet loaded."""
    root, cache = closed_provider(tmp_path, behavior)
    return provider_process(root, cache)


class LoadOutcome(StrEnum):
    """What a `held-ready` server does once its load is released."""

    READY = "ready"
    FAILED = "failed"
    """It never answers and lives on, until the health deadline ends the load."""
    EXIT = "exit"


def server_starts(cache: Path) -> list[int]:
    """The pids of every server started over `cache`, in start order."""
    log = cache / "server-starts"
    if not log.exists():
        return []
    return [int(line) for line in log.read_text(encoding="utf-8").splitlines()]


def received_requests(cache: Path) -> list[dict[str, object]]:
    """The body of every speech request the servers over `cache` received."""
    log = cache / "requests"
    if not log.exists():
        return []
    return [
        _REQUEST.validate_json(line, strict=True)
        for line in log.read_text(encoding="utf-8").splitlines()
    ]


def wait_for_starts(cache: Path, count: int) -> list[int]:
    """The start log once it holds `count` starts; fails after a bounded wait."""
    wait_until(
        lambda: len(server_starts(cache)) >= count,
        within=SERVER_WAIT_SECONDS,
        waited_for=f"{count} server starts never came",
    )
    return server_starts(cache)


def release_load(cache: Path, pid: int, outcome: LoadOutcome) -> None:
    """Let the `held-ready` server `pid` end its load with `outcome`."""
    _write_atomically(cache / f"release-{pid}", outcome.value)


def wait_for_held_speech(cache: Path) -> None:
    """Return once a `hold-first-speech` server holds its first request."""
    wait_until(
        (cache / "speech-held").exists,
        within=SERVER_WAIT_SECONDS,
        waited_for="no speech request was held",
    )


def release_speech(cache: Path) -> None:
    """Let a `hold-first-speech` server answer the request it holds."""
    _write_atomically(cache / "release-speech", "")


def hold_exits(cache: Path) -> None:
    """Make every server started from now on wait on SIGTERM for its exit release."""
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "hold-exit").touch()


def wait_for_held_exit(cache: Path, pid: int) -> None:
    """Return once the held server `pid` got its SIGTERM; fails after a bounded wait."""
    wait_until(
        (cache / f"exit-held-{pid}").exists,
        within=SERVER_WAIT_SECONDS,
        waited_for=f"server {pid} was never stopped",
    )


def release_exit(cache: Path, pid: int) -> None:
    """Let the held server `pid` exit on the SIGTERM it waits on."""
    _write_atomically(cache / f"release-exit-{pid}", "")


def stage_stderr_outcome(cache: Path) -> str:
    """Whether the stage's inherited stderr is `stderr-closed` or still `stderr-open`.

    Asks the `with-stage` or `detached-stage` stage to write to it until a write
    fails, and waits, bounded, for what it met.
    """
    _write_atomically(cache / "stage-probe", "")
    wait_until(
        (cache / "stage-stderr").exists,
        within=SERVER_WAIT_SECONDS,
        waited_for="the stage never wrote to its stderr",
    )
    return (cache / "stage-stderr").read_text(encoding="utf-8")


def _write_atomically(path: Path, text: str) -> None:
    staged = path.with_name(f"{path.name}.staged")
    staged.write_text(text, encoding="utf-8")
    staged.replace(path)


def health_deadline_from_scenario(
    monkeypatch: pytest.MonkeyPatch, owner: str, cache: Path
) -> None:
    """Make the `owner` module's health deadline count only from the scenario's start.

    A `stale-socket` server has begun once it holds its socket, with every other
    word of its behaviour in force. Until then the module's clock stands still,
    so a slow start cannot end the wait; from then on it runs on.
    """
    begun = cache / "scenario-begun"
    real_monotonic = time.monotonic
    standing = real_monotonic()
    lost_to_start: list[float] = []

    def monotonic() -> float:
        if not lost_to_start and begun.exists():
            lost_to_start.append(real_monotonic() - standing)
        return real_monotonic() - lost_to_start[0] if lost_to_start else standing

    monkeypatch.setattr(
        f"{owner}.time", types.SimpleNamespace(monotonic=monotonic), raising=True
    )


def observed(cache: Path) -> tuple[str, dict[str, str], int, ServerArguments]:
    lines = (cache / "server-observed").read_text(encoding="utf-8").splitlines()
    return _OBSERVED.validate_python(
        tuple(ast.literal_eval(line) for line in lines), strict=True
    )


def numba_cache(cache: Path) -> tuple[Path, int]:
    """The server's numba cache directory and the permission bits it found there."""
    _, environment, _, _ = observed(cache)
    mode = (cache / "numba-cache-mode").read_text(encoding="utf-8")
    return Path(environment["NUMBA_CACHE_DIR"]), int(mode)


def debug_log(cache: Path) -> Path:
    """The log the server left in its default temporary directory, as libraries do."""
    return Path((cache / "server-debug-log").read_text(encoding="utf-8"))


def assert_reaped(pid: int, within_seconds: float = 0.0) -> None:
    """Assert the process `pid` is gone, waiting up to `within_seconds` for it."""
    wait_until(
        lambda: not is_running(pid),
        within=within_seconds,
        waited_for=f"process {pid} was not reaped",
    )


def is_running(pid: int) -> bool:
    """Whether the process `pid` still exists, not yet reaped."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def fail_every_reap(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Make each server started from now on fail its cleanup once it is reaped.

    The returned list fills with the pids of those servers, in start order.
    """
    started: list[int] = []

    class ReapedThenFailing:
        def __init__(self, process: subprocess.Popen[bytes]) -> None:
            self._process = process

        def __getattr__(self, name: str) -> object:
            return getattr(self._process, name)

        def wait(self, timeout: float | None = None) -> int:
            self._process.wait(timeout=timeout)
            message = "cleanup failed after reap"
            raise RuntimeError(message)

    def note(
        process: subprocess.Popen[bytes], _keywords: dict[str, object]
    ) -> ReapedThenFailing:
        started.append(process.pid)
        return ReapedThenFailing(process)

    replace_spawned(monkeypatch, note)
    return started


def replace_spawned[Spawned](
    monkeypatch: pytest.MonkeyPatch,
    replacement: Callable[[subprocess.Popen[bytes], dict[str, object]], Spawned],
) -> None:
    """Hand the service `replacement`'s answer for each server it starts from now on.

    `replacement` gets the started process and the keywords it was started with.
    """

    def wrapped[**P](
        spawn: Callable[P, subprocess.Popen[bytes]],
    ) -> Callable[P, Spawned]:
        def popen(*arguments: P.args, **keywords: P.kwargs) -> Spawned:
            return replacement(spawn(*arguments, **keywords), keywords)

        return popen

    monkeypatch.setattr(
        "speech_service.provider_process.subprocess.Popen",
        wrapped(subprocess.Popen[bytes]),
    )
