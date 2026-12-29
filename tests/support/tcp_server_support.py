"""A real TCP speech server on a free local port for tests."""

import asyncio
import http.client
import socket
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import uvicorn
from websockets.exceptions import ConnectionClosed

from speech_service.__main__ import build_server
from speech_service.config import Settings
from speech_service.control import create_control_app
from tests.support.fakes_support import GATE_TIMEOUT_SECONDS
from tests.support.identity_support import valid_callers
from tests.support.poll_support import wait_until

if TYPE_CHECKING:
    import subprocess
    from collections.abc import AsyncGenerator

    from starlette.types import ASGIApp, Message, Receive, Scope, Send
    from websockets.asyncio.client import ClientConnection

    from speech_service.callers import SpeechCallers
    from speech_service.service import Runtime

_LOOPBACK = "127.0.0.1"
CLOSE_WAIT_SECONDS = 10
_RESERVATIONS: list[socket.socket] = []


def free_loopback_port() -> int:
    """A loopback port no other bind or outgoing connection is handed.

    The reservation lasts for the worker's life; a service that sets
    `SO_REUSEADDR` can still bind and listen on the port.
    """
    reservation = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # The kernel treats a non-listening socket that shares SO_REUSEADDR as no
    # conflict for a listener, yet bind(0) and connect() still skip its port.
    reservation.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    reservation.bind((_LOOPBACK, 0))
    _RESERVATIONS.append(reservation)
    return reservation.getsockname()[1]


def listens_on(port: int) -> bool:
    """Whether a TCP connection to the loopback port is accepted."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex((_LOOPBACK, port)) == 0


def wait_until_listening(
    server: subprocess.Popen[bytes], port: int, timeout_seconds: float = 30
) -> None:
    """Return once the loopback port accepts; fail at once if the process exited."""

    def listening() -> bool:
        if listens_on(port):
            return True
        assert server.poll() is None, "the process exited before it listened"
        return False

    wait_until(
        listening,
        within=timeout_seconds,
        waited_for="the process never listened",
        interval=0.05,
    )


def answers_http(port: int) -> bool:
    """Whether the loopback port answers an HTTP request with any status."""
    connection = http.client.HTTPConnection(_LOOPBACK, port, timeout=5)
    try:
        connection.request("GET", "/health")
        connection.getresponse()
    except OSError, http.client.HTTPException:
        return False
    finally:
        connection.close()
    return True


@dataclass(frozen=True, slots=True)
class TcpServer:
    """A running TCP server and the event its handler sets."""

    base_url: str
    speak_disconnect_received: asyncio.Event


@asynccontextmanager
async def serving_asgi(
    app: ASGIApp, *, production_logging: bool = False
) -> AsyncGenerator[str]:
    """Serve any ASGI app on a free loopback port; yield its base URL.

    `production_logging` serves it as the process does, with logline's records
    unfiltered by uvicorn's own configuration.
    """
    server = (
        build_server(app)
        if production_logging
        else uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((_LOOPBACK, 0))
        listener.listen()
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            yield f"http://{_LOOPBACK}:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, timeout=GATE_TIMEOUT_SECONDS)


async def close_code(browser: ClientConnection) -> int:
    """The code the app closed the browser with; any message first fails the test."""
    try:
        await asyncio.wait_for(browser.recv(), CLOSE_WAIT_SECONDS)
    except ConnectionClosed as closed:
        close_frame = closed.rcvd
    else:
        message = "the app sent a message instead of closing the browser"
        raise AssertionError(message)
    assert close_frame is not None
    return close_frame.code


@asynccontextmanager
async def serving_over_tcp(
    runtime: Runtime,
    callers: SpeechCallers | None = None,
    *,
    production_logging: bool = False,
) -> AsyncGenerator[TcpServer]:
    """Serve the app on a free loopback port and stop it on exit.

    The callers default to ones that accept `valid_headers()`.
    """
    app = create_control_app(Settings(), runtime, callers or valid_callers())
    speak_disconnect_received = asyncio.Event()

    async def observed(scope: Scope, receive: Receive, send: Send) -> None:
        async def watched_receive() -> Message:
            message = await receive()
            if message["type"] == "http.disconnect":
                speak_disconnect_received.set()
            return message

        await app(scope, watched_receive, send)

    async with serving_asgi(
        observed, production_logging=production_logging
    ) as base_url:
        yield TcpServer(base_url, speak_disconnect_received)
