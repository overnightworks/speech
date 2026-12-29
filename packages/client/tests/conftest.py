"""The raw listener the client tests share: it answers what the service never sends."""

from __future__ import annotations

import socket
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from packages.client.tests.support.reconnect_support import BOUND
from speech_client import hearing

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from support.listener_support import Answer, RawListener

_CRLF = b"\r\n"


def _read_request(connection: socket.socket) -> bytes:
    received = b""
    while b"\r\n\r\n" not in received:
        received += connection.recv(4096)
    head, _, body = received.partition(b"\r\n\r\n")
    length = next(
        (
            int(line.split(b":")[1])
            for line in head.split(_CRLF)
            if line.lower().startswith(b"content-length")
        ),
        0,
    )
    while len(body) < length:
        body += connection.recv(4096)
    return head + b"\r\n\r\n" + body


def _sending(answer: Answer | bytes) -> Answer:
    if not isinstance(answer, bytes):
        return answer

    def send(connection: socket.socket, stopped: threading.Event) -> None:
        del stopped
        connection.sendall(answer)

    return send


@contextmanager
def _raw_listener(
    answer: Answer | bytes, *later: Answer | bytes
) -> Generator[tuple[str, list[bytes]]]:
    """Answer one connection per answer, in order: calling it, or sending the bytes.

    Yield the base URL and the requests.
    """
    answers = [_sending(each) for each in (answer, *later)]
    requests: list[bytes] = []
    stopped = threading.Event()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()

    def serve() -> None:
        try:
            for respond in answers:
                connection, _ = listener.accept()
                with connection:
                    requests.append(_read_request(connection))
                    respond(connection, stopped)
        except OSError:
            return

    thread = threading.Thread(target=serve)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}", requests
    finally:
        stopped.set()
        listener.shutdown(socket.SHUT_RDWR)
        listener.close()
        thread.join()


@pytest.fixture
def raw_listener() -> RawListener:
    return _raw_listener


@pytest.fixture
def refused_url() -> Iterator[str]:
    """A base URL whose port is bound and not listening, so a connect is refused."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound:
        bound.bind(("127.0.0.1", 0))
        yield f"http://127.0.0.1:{bound.getsockname()[1]}"


@pytest.fixture
def quick_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reopen with a bound short enough for a scenario to run it out."""
    monkeypatch.setattr(hearing, "RECONNECT_BOUND", BOUND)
