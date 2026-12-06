"""The fake's own contract: a request the wire does not allow fails the exit.

The fake's answers are proven where they are used, through the speaking calls
(`test_voice_preference.py`, `test_speak.py`, `test_speak_events.py`).
"""

from __future__ import annotations

import asyncio
import socket
from http import HTTPStatus
from http.client import HTTPConnection
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest

from speech_client.testing import FakeSpeechService, OffWireRequestError
from speech_client.wire import HEALTH_PATH, SPEECH_PATH

if TYPE_CHECKING:
    from collections.abc import Collection

PLANTED_HEADER_VALUE = "a-value-the-fake-must-not-repeat"
OTHER_LOOPBACK_ADDRESS = "127.0.0.2"


def _ask(origin: str, method: str, path: str, body: bytes | None) -> tuple[int, bytes]:
    """The status and body the fake answers `method` `path` with."""
    connection = HTTPConnection(urlsplit(origin).netloc)
    try:
        connection.request(
            method, path, body, headers={"X-Planted": PLANTED_HEADER_VALUE}
        )
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("method", "path", "body", "named"),
    [
        pytest.param("GET", "/nowhere", None, {"GET /nowhere"}, id="unknown-route"),
        pytest.param(
            "POST",
            SPEECH_PATH,
            b"{}",
            {"model", "input", "voice", "response_format"},
            id="speech-body-that-is-no-request",
        ),
        pytest.param(
            "POST",
            SPEECH_PATH,
            b'{"%s": 1}' % PLANTED_HEADER_VALUE.encode(),
            {"extra_forbidden"},
            id="speech-body-with-an-undeclared-key",
        ),
    ],
)
def test_a_request_the_wire_does_not_allow_is_answered_400_and_fails_the_exit(
    method: str, path: str, body: bytes | None, named: Collection[str]
) -> None:
    fake = FakeSpeechService()

    with pytest.raises(ExceptionGroup) as failed, fake:
        answered = _ask(fake.origin, method, path, body)

    assert answered == (HTTPStatus.BAD_REQUEST, b"")
    (defect,) = failed.value.exceptions
    assert isinstance(defect, OffWireRequestError)
    assert all(name in str(defect) for name in named)
    assert PLANTED_HEADER_VALUE not in str(defect)
    address = urlsplit(fake.origin)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection((address.hostname, address.port))


def test_an_off_wire_request_whose_client_has_left_still_fails_the_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def peer_gone(_writer: asyncio.StreamWriter) -> None:
        raise ConnectionResetError

    monkeypatch.setattr(asyncio.StreamWriter, "drain", peer_gone)
    fake = FakeSpeechService()

    with pytest.raises(ExceptionGroup) as failed, fake:
        _ask(fake.origin, "GET", "/nowhere", None)

    (defect,) = failed.value.exceptions
    assert isinstance(defect, OffWireRequestError)


def test_the_exit_stops_the_fake_while_a_client_holds_an_unfinished_request() -> None:
    fake = FakeSpeechService()

    with socket.socket() as silent, fake:
        address = urlsplit(fake.origin)
        silent.connect((address.hostname, address.port))
        silent.sendall(b"GET /health HTTP/1.1\r\n")
        _ask(fake.origin, "GET", HEALTH_PATH, None)


def test_the_fake_listens_on_the_loopback_address_only() -> None:
    with FakeSpeechService() as fake:
        port = urlsplit(fake.origin).port

        with (
            pytest.raises(ConnectionRefusedError),
            socket.create_connection((OTHER_LOOPBACK_ADDRESS, port)),
        ):
            pass


def test_a_fake_serves_again_when_entered_a_second_time() -> None:
    fake = FakeSpeechService()

    with fake:
        _ask(fake.origin, "GET", HEALTH_PATH, None)
    with fake:
        answered = _ask(fake.origin, "GET", HEALTH_PATH, None)

    assert answered[0] == HTTPStatus.OK
