"""The vLLM-Omni server child the worker speaks to over a Unix socket."""

from __future__ import annotations

import contextlib
import errno
import http.client
import os
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

START_TIMEOUT_SECONDS = 600
"""How long a server may take to answer its health check, loading included."""
_HEALTH_POLL_SECONDS = 1.0
_HEALTH_REQUEST_SECONDS = 2.0
_STOP_GRACE_SECONDS = 5.0
_STDERR_READ_BYTES = 64 * 1024
_STDERR_DESCRIPTOR = 2
_SHARED_MEMORY_DIRECTORY = Path("/dev", "shm")
"""Where the server's shared-memory connector keeps its wake directories."""
_OWN_USER_ID = os.getuid()
STDERR_THREAD_NAME = "speech-qwen-server-stderr"
WATCH_THREAD_NAME = "speech-qwen-server-watch"
_KILL_WITH_PARENT = ("setpriv", "--pdeathsig", "KILL")
"""Arms SIGKILL for the thread that creates it, then becomes the server."""
_CREATOR_CHECK = '[ "$PPID" = "$0" ] || exit 1; exec "$@"'


class ServerStartError(RuntimeError):
    """The server ended or stayed unhealthy before it could speak."""


class _UnixConnection(http.client.HTTPConnection):
    """An HTTP connection over the Unix socket the server listens on."""

    def __init__(self, socket_path: Path, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        """Connect to the socket path instead of a host and port."""
        unix_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            unix_socket.settimeout(self.timeout)
            unix_socket.connect(str(self._socket_path))
        except BaseException:
            unix_socket.close()
            raise
        self.sock = unix_socket


@dataclass(frozen=True, slots=True)
class Server:
    """A healthy server: its process and the socket it listens on."""

    process: subprocess.Popen[bytes]
    socket_path: Path

    def connect(self, timeout: float) -> http.client.HTTPConnection:
        """Open a connection whose reads give up after `timeout` seconds."""
        return _UnixConnection(self.socket_path, timeout)


def fresh_socket_path() -> Path:
    """Return a socket path no earlier start used, in a directory only we enter."""
    return Path(tempfile.mkdtemp(prefix="speech-qwen-server-")) / "server.sock"


def exit_worker() -> None:
    """End the worker at once: without its server it cannot speak."""
    os._exit(1)


def with_parent_death(command: Sequence[str], creator_pid: int) -> list[str]:
    """Wrap `command` so it dies with its creator and never runs without one.

    The kernel arms the signal only once `setpriv` runs, so a creator that died
    before that would leave the server alive: the shell checks, with the signal
    armed, that its parent is still `creator_pid`, and ends otherwise.
    """
    return [*_KILL_WITH_PARENT, "sh", "-c", _CREATOR_CHECK, str(creator_pid), *command]


def start_server(
    command: Sequence[str],
    socket_path: Path,
    *,
    shared_memory_directory: Path = _SHARED_MEMORY_DIRECTORY,
    user_id: int = _OWN_USER_ID,
    when_server_ends: Callable[[], None] = exit_worker,
) -> Server:
    """Start `command`, which listens on `socket_path`, and return once it is healthy.

    Call on the thread that lives as long as the worker: the parent death signal
    follows the thread that created the child. What an earlier
    server of `user_id` left in `shared_memory_directory` is removed first. Once
    the server is healthy, `when_server_ends` runs when its process ends.
    """
    remove_leftover_shared_memory(shared_memory_directory, user_id)
    process = subprocess.Popen(  # noqa: S603 - argv is the closed server command with no shell
        with_parent_death(command, os.getpid()),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        close_fds=True,
    )
    threading.Thread(
        target=_drain_stderr,
        args=(process.stderr,),
        name=STDERR_THREAD_NAME,
        daemon=True,
    ).start()
    server = Server(process, socket_path)
    try:
        _wait_until_healthy(server)
    except BaseException:
        stop_process(process)
        raise
    threading.Thread(
        target=_call_when_ended,
        args=(process, when_server_ends),
        name=WATCH_THREAD_NAME,
        daemon=True,
    ).start()
    return server


def run_until_ended(command: Sequence[str]) -> int:
    """Run `command` with this process's streams and return its wait status."""
    with subprocess.Popen(command) as process:  # noqa: S603 - the command is the closed pinned server
        return process.wait()


def _call_when_ended(
    process: subprocess.Popen[bytes], when_server_ends: Callable[[], None]
) -> None:
    process.wait()
    when_server_ends()


def remove_leftover_shared_memory(
    directory: Path = _SHARED_MEMORY_DIRECTORY, user_id: int = _OWN_USER_ID
) -> None:
    """Remove the wake directories of `user_id` that no process reads from any more.

    The directory is writable by every user, so an entry counts only when it is
    a real directory (a symbolic link is never followed) that `user_id` owns.
    The directory is shared with other processes, so an entry that vanishes, cannot
    be read or cannot be removed stays for the next start and never fails this one.
    """
    for entry in directory.glob("omni_shm_*"):
        with contextlib.suppress(OSError):
            _remove_if_leftover(entry, user_id)


def _remove_if_leftover(entry: Path, user_id: int) -> None:
    """Remove `entry` when it is a leftover; `OSError` when it cannot be judged."""
    status = entry.lstat()
    if (
        stat.S_ISDIR(status.st_mode)
        and status.st_uid == user_id
        and not any(_is_read(fifo) for fifo in entry.iterdir())
    ):
        shutil.rmtree(entry)


def _is_read(fifo: Path) -> bool:
    """Whether a live process has `fifo` open for reading.

    Opening a FIFO for writing without waiting fails with ENXIO exactly when no
    reader holds it, and a killed server's readers are gone with it. What cannot
    be judged counts as read, so it stays.
    """
    try:
        descriptor = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
    except OSError as error:
        return error.errno != errno.ENXIO
    os.close(descriptor)
    return True


def _drain_stderr(stream: IO[bytes]) -> None:
    """Hand the server's stderr to the worker's own, the service's startup file."""
    with stream:
        for chunk in iter(partial(stream.read1, _STDERR_READ_BYTES), b""):
            with contextlib.suppress(OSError):
                os.write(_STDERR_DESCRIPTOR, chunk)


def _wait_until_healthy(server: Server) -> None:
    """Return once the server answers; it counts only while its process is alive."""
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while True:
        if server.process.poll() is not None:
            raise ServerStartError
        if _is_healthy(server):
            return
        if time.monotonic() >= deadline:
            raise ServerStartError
        with contextlib.suppress(subprocess.TimeoutExpired):
            server.process.wait(timeout=_HEALTH_POLL_SECONDS)


def _is_healthy(server: Server) -> bool:
    connection = server.connect(_HEALTH_REQUEST_SECONDS)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == HTTPStatus.OK
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def stop_process(
    process: subprocess.Popen[bytes], grace_seconds: float = _STOP_GRACE_SECONDS
) -> None:
    """Ask `process` to end, and kill it when it outlives `grace_seconds`."""
    process.terminate()
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
