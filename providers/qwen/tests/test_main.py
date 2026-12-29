"""The launcher runs the server in its own group and ends the group with the service."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from speech_qwen import __main__ as launcher
from support.process_state import await_pid_file, group_has_ended, process_state

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Iterator

_FAKE_SERVER = Path(__file__).parent / "support" / "fake_vllm_omni.py"

# Between SIGRTMIN and SIGRTMAX, where `signal.Signals` has no member.
_UNNAMED_REAL_TIME_SIGNAL = 40

_SERVER_STATUS_AFTER_SIGTERM = 7

_SERVER_STATUS_OF_THE_PINNED_COMMAND = 5

_LAUNCHER = """
import sys
from speech_qwen import __main__ as launcher

launcher.main(
    ["--expected-parent-pid", sys.argv[1], "--cache", "/unused", "--socket", "/unused"],
    remove_leftovers=lambda: None,
    server_command=lambda cache, socket: sys.argv[2:],
)
"""

_SERVICE = f"""
import os
import subprocess
import sys
import threading

launcher = subprocess.Popen(
    [sys.executable, "-c", {_LAUNCHER!r}, str(os.getpid()), *sys.argv[1:]],
    start_new_session=True,
    stdout=subprocess.DEVNULL,
)
print(launcher.pid, flush=True)
threading.Event().wait()
"""


def _arguments(tmp_path: Path, parent: int) -> list[str]:
    return [
        "--expected-parent-pid",
        str(parent),
        "--cache",
        str(tmp_path / "cache"),
        "--socket",
        str(tmp_path / "server.sock"),
    ]


def _killed_by(killing_signal: int) -> str:
    return f"import os; os.kill(os.getpid(), {killing_signal})"


def _kept_handler(_signal_number: int, _frame: object) -> None:
    """Stand for a handler the launcher leaves alone."""


@pytest.fixture
def restored_sigusr2() -> Iterator[None]:
    saved = signal.getsignal(signal.SIGUSR2)
    yield
    signal.signal(signal.SIGUSR2, saved)


def _run_launcher(
    *server: str, leads_its_group: bool = True, stderr: int | None = None
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(  # noqa: S603 - the launcher is the program of this test
        [sys.executable, "-c", _LAUNCHER, str(os.getpid()), *server],
        start_new_session=leads_its_group,
        stderr=stderr,
        timeout=60,
        check=False,
    )


def test_the_launcher_ties_itself_to_the_service_then_cleans_up_and_starts_the_server(
    tmp_path: Path,
) -> None:
    steps: list[object] = []
    command = [sys.executable, "-c", "pass"]

    def served(cache: Path, socket_path: Path) -> list[str]:
        steps.append(("command", cache, socket_path))
        return command

    arguments = _arguments(tmp_path, parent=4321)

    with pytest.raises(SystemExit) as ended:
        launcher.main(
            arguments,
            tie_to_parent=lambda pid: steps.append(("tie", pid)),
            remove_leftovers=lambda: steps.append("clean"),
            server_command=served,
        )

    assert ended.value.code == 0
    assert steps == [
        ("tie", 4321),
        "clean",
        ("command", tmp_path / "cache", tmp_path / "server.sock"),
    ]


def test_the_launcher_asks_the_pinned_server_for_its_command_unless_given_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def pinned(_cache: Path, _socket: Path) -> list[str]:
        status = _SERVER_STATUS_OF_THE_PINNED_COMMAND
        return [sys.executable, "-c", f"raise SystemExit({status})"]

    monkeypatch.setattr("speech_qwen.model.pinned_server_command", pinned)

    arguments = _arguments(tmp_path, parent=1)

    with pytest.raises(SystemExit) as ended:
        launcher.main(
            arguments,
            tie_to_parent=lambda _pid: None,
            remove_leftovers=lambda: None,
        )

    assert ended.value.code == _SERVER_STATUS_OF_THE_PINNED_COMMAND


def test_a_launcher_that_does_not_lead_its_group_ends_without_starting_a_server(
    tmp_path: Path,
) -> None:
    started = tmp_path / "started"
    server = f"open({str(started)!r}, 'w')"

    ended = _run_launcher(
        sys.executable,
        "-c",
        server,
        leads_its_group=False,
        stderr=subprocess.PIPE,
    )

    assert ended.returncode == 1
    assert b"Traceback" not in ended.stderr
    assert not started.exists()


@pytest.mark.usefixtures("restored_sigusr2")
@pytest.mark.parametrize(
    ("killing_signal", "disposition_after"),
    [(signal.SIGUSR2, signal.SIG_DFL), (signal.SIGKILL, _kept_handler)],
)
def test_the_launcher_raises_its_servers_killing_signal_at_itself(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    killing_signal: signal.Signals,
    disposition_after: object,
) -> None:
    # In-process because a real self-kill ends the launcher before coverage writes.
    raised: list[tuple[int, int]] = []

    def kill(pid: int, number: int) -> None:
        raised.append((pid, number))

    def killed_server(*_: object) -> list[str]:
        return [sys.executable, "-c", _killed_by(killing_signal)]

    monkeypatch.setattr(os, "kill", kill)
    signal.signal(signal.SIGUSR2, _kept_handler)
    arguments = _arguments(tmp_path, parent=1)

    with pytest.raises(SystemExit):
        launcher.main(
            arguments,
            tie_to_parent=lambda _pid: None,
            remove_leftovers=lambda: None,
            server_command=killed_server,
        )

    assert raised == [(os.getpid(), killing_signal)]
    assert signal.getsignal(signal.SIGUSR2) is disposition_after


@pytest.mark.parametrize(
    ("server_program", "launcher_status"),
    [
        (_killed_by(signal.SIGTERM), -signal.SIGTERM),
        (_killed_by(signal.SIGKILL), -signal.SIGKILL),
        (_killed_by(signal.SIGSEGV), -signal.SIGSEGV),
        (_killed_by(_UNNAMED_REAL_TIME_SIGNAL), -_UNNAMED_REAL_TIME_SIGNAL),
        ("raise SystemExit(0)", 0),
        ("raise SystemExit(3)", 3),
    ],
)
def test_the_launcher_ends_as_its_server_ended(
    server_program: str, launcher_status: int
) -> None:
    ended = _run_launcher(sys.executable, "-c", server_program)

    assert ended.returncode == launcher_status


def test_the_launcher_survives_the_group_sigterm_and_leaves_its_server_the_default(
    tmp_path: Path,
) -> None:
    ready_file = tmp_path / "server.ready"
    inherited_file = tmp_path / "server.inherited"
    server = (
        "import os, signal, sys, time\n"
        "from pathlib import Path\n"
        f"Path({str(inherited_file)!r}).write_text(str(signal.getsignal(signal.SIGTERM)))\n"
        "signal.signal(signal.SIGTERM, lambda *_: "
        f"sys.exit({_SERVER_STATUS_AFTER_SIGTERM}))\n"
        f"Path({str(ready_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(3600)\n"
    )
    with subprocess.Popen(  # noqa: S603 - the launcher is the program of this test
        [
            sys.executable,
            "-c",
            _LAUNCHER,
            str(os.getpid()),
            sys.executable,
            "-c",
            server,
        ],
        start_new_session=True,
    ) as launcher_process:
        try:
            await_pid_file(ready_file)
            os.killpg(launcher_process.pid, signal.SIGTERM)

            assert launcher_process.wait(timeout=60) == _SERVER_STATUS_AFTER_SIGTERM
            assert inherited_file.read_text() == str(signal.SIG_DFL)
        finally:
            with suppress(ProcessLookupError):
                os.killpg(launcher_process.pid, signal.SIGKILL)


def test_the_group_kill_handler_kills_the_launchers_own_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # In-process because the real kill ends the launcher before coverage writes.
    launchers_group = 424242
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "getpgrp", lambda: launchers_group)

    def killpg(group: int, number: int) -> None:
        killed.append((group, number))

    monkeypatch.setattr(os, "killpg", killpg)

    launcher.kill_group(signal.SIGUSR1, None)

    assert killed == [(launchers_group, signal.SIGKILL)]


def test_the_whole_group_ends_with_the_service_even_before_a_stage_arms_its_own_signal(
    tmp_path: Path,
) -> None:
    stage_pid_file = tmp_path / "stage.pid"
    stage_gate_file = tmp_path / "stage.gate"
    server = [
        sys.executable,
        str(_FAKE_SERVER),
        "stages",
        "--uds",
        str(tmp_path / "server.sock"),
        "--stage-pid-file",
        str(stage_pid_file),
        "--stage-gate-file",
        str(stage_gate_file),
    ]
    group = None
    with subprocess.Popen(  # noqa: S603 - the service is the program of this test
        [sys.executable, "-c", _SERVICE, *server],
        stdout=subprocess.PIPE,
        text=True,
    ) as service:
        try:
            assert service.stdout is not None
            group = int(service.stdout.readline())
            stage = await_pid_file(stage_pid_file)
            state = process_state(stage)
            assert state is not None
            assert "zombie" not in state
            assert not stage_gate_file.exists()

            service.kill()
            service.wait(timeout=60)

            assert group_has_ended(group), (
                "a member of the launcher's group survived the service"
            )
        finally:
            service.kill()
            if group is not None:
                with suppress(ProcessLookupError):
                    os.killpg(group, signal.SIGKILL)


def _served_paths(arguments: list[str]) -> tuple[Path, Path]:
    received: list[tuple[Path, Path]] = []

    def served(cache: Path, socket_path: Path) -> list[str]:
        received.append((cache, socket_path))
        return [sys.executable, "-c", "pass"]

    with pytest.raises(SystemExit):
        launcher.main(
            arguments,
            tie_to_parent=lambda _pid: None,
            remove_leftovers=lambda: None,
            server_command=served,
        )
    return received[0]


@pytest.mark.parametrize("option", ["--cache", "--socket"])
@pytest.mark.parametrize("text", ["relative/path", "--looks-like-an-option"])
def test_a_relative_path_reaches_the_server_command_as_one_in_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, text: str
) -> None:
    monkeypatch.chdir(tmp_path)
    arguments = _arguments(tmp_path, parent=1)
    position = arguments.index(option)
    arguments[position : position + 2] = [f"{option}={text}"]
    cache, socket_path = _served_paths(arguments)

    given = cache if option == "--cache" else socket_path
    assert given == tmp_path.resolve() / text


@pytest.mark.parametrize("directory", ["with\nnewline", "with\x01control"])
def test_a_socket_path_with_a_control_character_ends_the_launcher_unserved(
    tmp_path: Path, directory: str
) -> None:
    arguments = _arguments(tmp_path, parent=1)
    arguments[arguments.index("--socket") + 1] = str(
        tmp_path / directory / "server.sock"
    )

    with pytest.raises(SystemExit, match="--socket"):
        launcher.main(
            arguments,
            tie_to_parent=lambda _pid: None,
            remove_leftovers=lambda: None,
            server_command=lambda _cache, _socket: pytest.fail("a server started"),
        )


@pytest.mark.parametrize("link_name", [None, "link"], ids=["plain", "symlinked"])
def test_a_tmpdir_shaped_socket_path_reaches_the_server_command_unresolved(
    tmp_path: Path, link_name: str | None
) -> None:
    directory = tmp_path / "tmp dir+a@b~c"
    directory.mkdir()
    given = directory / "server.sock"
    if link_name is not None:
        link = tmp_path / link_name
        link.symlink_to(directory)
        given = link / "server.sock"
    arguments = _arguments(tmp_path, parent=1)
    arguments[arguments.index("--socket") + 1] = str(given)
    _cache, socket_path = _served_paths(arguments)

    assert socket_path == given
