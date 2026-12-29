"""The types of the raw listener the client tests share."""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

type Answer = Callable[[socket.socket, threading.Event], None]


class RawListener(Protocol):
    """The `raw_listener` fixture's listener."""

    def __call__(
        self, answer: Answer | bytes, *later: Answer | bytes
    ) -> AbstractContextManager[tuple[str, list[bytes]]]:
        """Answer one connection per answer and yield the base URL and requests."""
        ...
