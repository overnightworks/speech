"""The one argv that starts a child which dies with its creator."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import signal
    from collections.abc import Sequence

_CREATOR_CHECK = '[ "$PPID" = "$0" ] || exit 1; exec "$@"'
_SIGNAL_PREFIX_LENGTH = len("SIG")


def with_parent_death(
    command: Sequence[str], creator_pid: int, dying_signal: signal.Signals
) -> list[str]:
    """Wrap `command` to get `dying_signal` with its creator and never run without one.

    The signal follows the thread that spawned the child, not the process. The
    kernel arms it only once `setpriv` runs, so a creator that died before that
    would leave the child alive: the shell checks, with the signal armed, that
    its parent is still `creator_pid`, and ends otherwise.
    """
    return [
        "setpriv",
        "--pdeathsig",
        dying_signal.name[_SIGNAL_PREFIX_LENGTH:],
        "sh",
        "-c",
        _CREATOR_CHECK,
        str(creator_pid),
        *command,
    ]
