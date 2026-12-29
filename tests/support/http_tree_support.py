"""A directory tree served over http on the loopback, and the requests it saw.

Faults answer the first requests, one each, in place of the tree.
"""

from __future__ import annotations

import contextlib
import functools
import http.server
import socket
import struct
import threading
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from pathlib import Path

type Fault = Callable[[http.server.BaseHTTPRequestHandler], None]


def answer(status: int) -> Fault:
    """Answer with the error `status`."""
    return lambda handler: handler.send_error(status)


def hang_up(handler: http.server.BaseHTTPRequestHandler) -> None:
    """Close the connection without an answer."""
    handler.log_request()


def reset(handler: http.server.BaseHTTPRequestHandler) -> None:
    """Reset the connection without an answer."""
    handler.log_request()
    # A zero linger time turns the close into a reset.
    handler.connection.setsockopt(
        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
    )
    handler.connection.close()


def send_raw(reply: bytes) -> Fault:
    """Send exactly the bytes `reply`, then close the connection."""

    def fault(handler: http.server.BaseHTTPRequestHandler) -> None:
        handler.log_request()
        handler.wfile.write(reply)

    return fault


def break_off(handler: http.server.BaseHTTPRequestHandler) -> None:
    """Close the connection in the middle of the body."""
    _send_half_a_body(handler)


def stall(handler: http.server.BaseHTTPRequestHandler) -> None:
    """Stop in the middle of the body until the client hangs up."""
    _send_half_a_body(handler)
    handler.rfile.read()


def _send_half_a_body(handler: http.server.BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Length", "8")
    handler.end_headers()
    handler.wfile.write(b"half")


class _Counting(http.server.SimpleHTTPRequestHandler):
    """Serves the tree and notes each path it answered."""

    requests: list[str]
    faults: list[Fault]

    @override
    def do_GET(self) -> None:
        if self.faults:
            self.faults.pop(0)(self)
        else:
            super().do_GET()

    @override
    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        self.requests.append(self.path)

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Keep stderr to the client under test."""


@contextlib.contextmanager
def served_over_http(
    root: Path, faults: Sequence[Fault] = ()
) -> Generator[tuple[str, list[str]]]:
    """Serve `root`; yield its base URL and the paths requested so far."""
    requests: list[str] = []
    handler = type(
        "Handler", (_Counting,), {"requests": requests, "faults": list(faults)}
    )
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(handler, directory=str(root))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
