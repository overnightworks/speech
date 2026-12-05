"""The launcher the service starts: it runs `vllm-omni serve` and reaps its group.

The service starts the launcher as the leader of a process group of its own, so
the server, its stages and the `multiprocessing` resource tracker all live in
that group. The server's stages arm their own parent-death signal late, so a
server that dies while they spawn leaves them behind. The launcher therefore
stays alive: its parent-death signal kills the whole group, and the service's
orderly group stop still reaches the server while the launcher waits for it.
The server carries no death signal of its own, because the launcher is its only
parent and the launcher's death ends the group either way: through its handler
when the service dies, through the service's group kill when the launcher dies
alone.
"""

import argparse
import os
import re
import signal
from collections.abc import Callable, Sequence
from pathlib import Path
from types import FrameType

from speech_qwen.parent_death import install_parent_death_signal
from speech_qwen.server import remove_leftover_shared_memory, run_until_ended

_SOCKET_PATH_PATTERN = r"/[A-Za-z0-9_./-]+"


def main(
    argv: Sequence[str] | None = None,
    *,
    tie_to_parent: Callable[[int], None] | None = None,
    remove_leftovers: Callable[[], None] = remove_leftover_shared_memory,
    server_command: Callable[[Path, Path], list[str]] | None = None,
) -> None:
    """Tie the group to the service, run the server, and end as the server ends.

    The keywords are the boundaries: the parent-death handling, the shared-memory
    clean-up and the closed command of the pinned server (imported only when used).
    """
    arguments = _arguments(argv)
    try:
        (tie_to_parent or _tie_group_to_parent)(arguments.expected_parent_pid)
    except RuntimeError:
        raise SystemExit(1) from None
    remove_leftovers()
    if server_command is None:
        from speech_qwen.model import pinned_server_command as server_command

    command = server_command(arguments.cache, _checked_socket(arguments.socket))
    _end_as(run_until_ended(command))


def _tie_group_to_parent(expected_parent_pid: int) -> None:
    """Kill the whole process group when the service dies.

    The handler is installed before the signal is armed, so a service that dies
    in between is still answered. The service's SIGTERM reaches the server
    through the group and is met here by a handler, not by SIG_IGN, because a
    handler resets across the server's exec and SIG_IGN would be inherited.
    """
    if os.getpgrp() != os.getpid():
        raise RuntimeError
    signal.signal(signal.SIGUSR1, kill_group)
    signal.signal(signal.SIGTERM, _wait_for_the_server)
    install_parent_death_signal(expected_parent_pid, signal.SIGUSR1)


def kill_group(_signal_number: int, _frame: FrameType | None) -> None:
    """End the launcher and every process of its group at once."""
    os.killpg(os.getpgrp(), signal.SIGKILL)


def _wait_for_the_server(_signal_number: int, _frame: FrameType | None) -> None:
    """Do nothing: the server's own end ends the launcher."""


def _end_as(server_status: int) -> None:
    """End as the server ended: a signal death as that signal, an exit as itself."""
    if server_status < 0:
        killing_signal = -server_status  # an int: real-time signals have no enum member
        if killing_signal != signal.SIGKILL:  # its disposition cannot be set
            signal.signal(killing_signal, signal.SIG_DFL)
        os.kill(os.getpid(), killing_signal)
    raise SystemExit(server_status)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-parent-pid", type=int, required=True)
    parser.add_argument("--cache", type=_absolute_path, required=True)
    parser.add_argument("--socket", type=_absolute_path, required=True)
    return parser.parse_args(argv)


def _absolute_path(text: str) -> Path:
    """Parse a path relative to the working directory: it cannot read as an option.

    A symbolic link stays unresolved: the service connects through the path it
    gave, and the target of a link can lengthen it beyond what a socket allows.
    """
    return Path(text).absolute()


def _checked_socket(socket_path: Path) -> Path:
    """Return `socket_path` once it is a plain absolute path, else end the launcher."""
    text = str(socket_path)
    if re.fullmatch(_SOCKET_PATH_PATTERN, text) is None:
        message = "--socket must be an absolute path of letters, digits and _.-/"
        raise SystemExit(message)
    return Path(text)


if __name__ == "__main__":
    main()
