"""The bounded transport of the client's calls: one origin, one deadline, one mapping.

`speak`, `speak_stream` and `fetch_health` open one connection through
`exchange` (one answer) or `exchange_stream` (items), which own the mapping
from transport exceptions to the shared outcomes: at connect the caller's own
deadline is `PastDeadline` and any `OSError`, a timeout the network reports
included, is `Unreachable`; once connected the caller's own deadline is
`PastDeadline`, then `OSError`, a timeout the network reports included, and
`IncompleteRead` are `Cut`, then `HTTPException` is `Malformed`.
"""

from __future__ import annotations

import math
import re
import socket
import threading
import time
from dataclasses import dataclass
from http.client import (
    HTTPConnection,
    HTTPException,
    HTTPResponse,
    IncompleteRead,
    LineTooLong,
)
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

from speech_client.outcomes import Cut, Malformed, PastDeadline, Unreachable

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

_READ_BYTES: Final = 64 * 1024
_TRAILER_LINE_BYTES: Final = 64 * 1024
# `IncompleteRead` takes the bytes read, not a message.
_NO_BYTES_READ: Final = b""
# Judged on the raw text: the parser drops line breaks, tabs, leading blanks and user
# info, while a WebSocket handshake sends that user info as a credential. The ranges
# are the control characters that `\s` leaves out.
_PLAIN_AUTHORITY: Final = re.compile(
    r"[^\s\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f/?#@\\]+"
)


@dataclass(frozen=True, slots=True)
class Origin:
    """Where the service listens."""

    host: str
    port: int


def _parsed_origin(url: str) -> Origin | None:
    """The origin `url` names, or `None` for any other text."""
    scheme, _, authority = url.partition("://")
    if scheme != "http" or not _PLAIN_AUTHORITY.fullmatch(authority):
        return None
    # The parser reads a colon with no port as no port at all.
    if authority.endswith(":"):
        return None
    try:
        address = urlsplit(url)
        host, port = address.hostname, address.port
        if host is None or port == 0:
            return None
        # The encoding the name lookup applies, whose error quotes the host.
        host.encode("idna")
    except ValueError:
        return None
    return Origin(host, 80 if port is None else port)


def base_origin(url: str) -> Origin:
    """The origin of `url`; a defect of the caller raises `ValueError`."""
    origin = _parsed_origin(url)
    if origin is None:
        # Raised outside any `except`: a chained parser error would quote the text.
        message = "origin must be http://host[:port] with nothing before or after it"
        raise ValueError(message)
    return origin


def checked_origin(
    url: str,
    deadline_seconds: float,
    cap_bytes: int | None = None,
    *,
    opening_seconds: float | None = None,
) -> Origin:
    """The origin of `url`, once the bounds hold; a defect raises `ValueError`.

    A call also bounds its body with `cap_bytes`, a hearing each of its openings
    with `opening_seconds`.
    """
    origin = base_origin(url)
    seconds = {
        "deadline_seconds": deadline_seconds,
        "opening_seconds": opening_seconds,
    }
    for name, value in seconds.items():
        # NaN fails every comparison; past `TIMEOUT_MAX` a socket timeout overflows.
        if value is not None and not 0 < value <= threading.TIMEOUT_MAX:
            message = f"{name} must be above 0 and at most threading.TIMEOUT_MAX"
            raise ValueError(message)
    if cap_bytes is not None and not 0 < cap_bytes < math.inf:
        message = "cap_bytes must be above 0 and finite"
        raise ValueError(message)
    return origin


class _DeadlineSocket(socket.socket):
    """A socket whose connect, sends and reads are each bounded by one deadline."""

    def __init__(
        self,
        family: int,
        kind: int,
        protocol: int,
        deadline: float,
        clock: Callable[[], float],
    ) -> None:
        super().__init__(family, kind, protocol)
        self._deadline = deadline
        self._clock = clock

    def arm(self) -> None:
        left = self._deadline - self._clock()
        if left <= 0:
            # settimeout(0) would make the socket non-blocking, a negative value raises.
            raise TimeoutError
        self.settimeout(left)

    def sendall(self, data: bytes, flags: int = 0) -> None:
        self.arm()
        super().sendall(data, flags)

    def recv_into(self, buffer: bytearray, nbytes: int = 0, flags: int = 0) -> int:
        self.arm()
        return super().recv_into(buffer, nbytes, flags)


def _is_own_deadline(error: OSError) -> bool:
    """Whether `error` is our deadline's timeout; the kernel's carries ETIMEDOUT."""
    return isinstance(error, TimeoutError) and error.errno is None


def _connect(
    host: str, port: int, deadline: float, clock: Callable[[], float]
) -> socket.socket:
    failure = OSError("the name resolved to no address")
    for family, kind, protocol, _, address in socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM
    ):
        candidate = _DeadlineSocket(family, kind, protocol, deadline, clock)
        try:
            candidate.arm()
            candidate.connect(address)
        except OSError as error:
            candidate.close()
            if _is_own_deadline(error):
                raise
            failure = error
        else:
            return candidate
    raise failure


class _StrictResponse(HTTPResponse):
    """A response that treats a chunked body without its terminator as cut."""

    def _read_and_discard_trailer(self) -> None:
        # The base class accepts an end of stream where the final CRLF belongs.
        while True:
            line = self.fp.readline(_TRAILER_LINE_BYTES + 1)
            if len(line) > _TRAILER_LINE_BYTES:
                message = "trailer line"
                raise LineTooLong(message)
            if not line:
                raise IncompleteRead(_NO_BYTES_READ)
            if line in {b"\r\n", b"\n"}:
                return


def body_pieces(response: HTTPResponse) -> Iterator[bytes]:
    """The pieces of the body as they arrive; a body cut off raises `IncompleteRead`."""
    while piece := response.read1(_READ_BYTES):
        yield piece
    if response.length:
        raise IncompleteRead(_NO_BYTES_READ, response.length)


def read_within(response: HTTPResponse, limit: int) -> bytes | None:
    """The whole body, or `None` once it would pass `limit` bytes."""
    body = bytearray()
    for piece in body_pieces(response):
        body += piece
        if len(body) > limit:
            return None
    return bytes(body)


def _open(
    origin: Origin, deadline: float, clock: Callable[[], float]
) -> HTTPConnection | PastDeadline | Unreachable:
    try:
        connected = _connect(origin.host, origin.port, deadline, clock)
    except OSError as error:
        return PastDeadline() if _is_own_deadline(error) else Unreachable()
    connection = HTTPConnection(origin.host, origin.port)
    connection.response_class = _StrictResponse
    connection.sock = connected
    return connection


def _ended_by(error: OSError | HTTPException) -> Cut | PastDeadline | Malformed:
    if isinstance(error, OSError) and _is_own_deadline(error):
        return PastDeadline()
    match error:
        case OSError() | IncompleteRead():
            return Cut()
        case _:
            return Malformed()


def exchange[Answer](
    origin: Origin,
    deadline_seconds: float,
    ask: Callable[[HTTPConnection], Answer],
    *,
    clock: Callable[[], float] = time.monotonic,
) -> Answer | Cut | PastDeadline | Malformed | Unreachable:
    """`ask` on one connection to `origin`, or the outcome that stopped it."""
    connection = _open(origin, clock() + deadline_seconds, clock)
    if not isinstance(connection, HTTPConnection):
        return connection
    try:
        return ask(connection)
    except (OSError, HTTPException) as error:
        return _ended_by(error)
    finally:
        connection.close()


def exchange_stream[Item](
    origin: Origin,
    deadline_seconds: float,
    ask: Callable[[HTTPConnection], Iterator[Item]],
    *,
    clock: Callable[[], float] = time.monotonic,
) -> Generator[Item | Cut | PastDeadline | Malformed | Unreachable]:
    """The items `ask` yields on one connection to `origin`, within one deadline.

    The deadline starts with the first item asked for. A failure ends the
    stream as the outcome that stopped it, after the items already yielded;
    so does a deadline that passed while the caller held the stream, even when
    the rest is buffered and needs no socket read.
    The connection closes when the stream ends or is closed.
    """
    deadline = clock() + deadline_seconds
    connection = _open(origin, deadline, clock)
    if not isinstance(connection, HTTPConnection):
        yield connection
    else:
        try:
            for item in ask(connection):
                yield item
                if clock() >= deadline:
                    raise TimeoutError
        except (OSError, HTTPException) as error:
            yield _ended_by(error)
        finally:
            connection.close()
