"""The fake's own contract: a request the wire does not allow fails the exit.

The fake's answers are proven where they are used, through the speaking calls
(`test_voice_preference.py`, `test_speak.py`, `test_speak_events.py`).
"""

from __future__ import annotations

import socket
from http import HTTPStatus
from http.client import HTTPConnection
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pytest

from speech_client.testing import FakeSpeechService, OffWireRequestError
from speech_client.wire import SPEECH_PATH

if TYPE_CHECKING:
    from collections.abc import Collection

PLANTED_HEADER_VALUE = "a-value-the-fake-must-not-repeat"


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
