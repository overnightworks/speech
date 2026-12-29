"""A kernel that reports a network timeout, faked at the operating-system boundary.

The kernel's connect timeout and the timeout of an open connection are
`OSError(ETIMEDOUT)`. Each fake raises it only for the client of one listener,
chosen by that listener's address, and passes every other socket on to the real
call, so the fake service's own sockets keep working.
"""

from __future__ import annotations

import asyncio
import errno
import os
import socket
from typing import TYPE_CHECKING

from speech_client.origin import origin_of

if TYPE_CHECKING:
    import pytest

type Address = tuple[str, int]
_UPGRADED = b"HTTP/1.1 101"


def address_of(origin: str) -> Address:
    """The host and port an origin names."""
    named = origin_of(origin)
    return named.host, named.port


def _network_timeout() -> OSError:
    return OSError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))


def _is_client_of(address: Address, connection: socket.socket) -> bool:
    try:
        return connection.getpeername() == address
    except OSError:
        return False


def resolves_to(monkeypatch: pytest.MonkeyPatch, *addresses: Address) -> None:
    """Make the name resolver answer `addresses`, in that order, for any name."""
    entries = [
        (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", address)
        for address in addresses
    ]

    def getaddrinfo(*_: object, **__: object) -> object:
        return entries

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


def connect_times_out(monkeypatch: pytest.MonkeyPatch, address: Address) -> None:
    """Make a blocking `connect` to `address` time out in the kernel."""
    connect = socket.socket.connect

    def connect_or_time_out(connection: socket.socket, target: Address) -> None:
        if target == address:
            raise _network_timeout()
        connect(connection, target)

    monkeypatch.setattr(socket.socket, "connect", connect_or_time_out)


def reads_time_out(monkeypatch: pytest.MonkeyPatch, address: Address) -> None:
    """Make every `recv_into` of the client of `address` time out in the kernel."""
    recv_into = socket.socket.recv_into

    def read_or_time_out(
        connection: socket.socket, buffer: bytearray, *rest: int
    ) -> int:
        if _is_client_of(address, connection):
            raise _network_timeout()
        return recv_into(connection, buffer, *rest)

    monkeypatch.setattr(socket.socket, "recv_into", read_or_time_out)


def loop_connects_time_out(
    monkeypatch: pytest.MonkeyPatch, address: Address, *, after: int = 0
) -> None:
    """Make the running loop's connects to `address` time out, once `after` passed."""
    loop = asyncio.get_running_loop()
    sock_connect = loop.sock_connect
    connects = 0

    async def connect_or_time_out(connection: socket.socket, target: Address) -> None:
        nonlocal connects
        if target == address:
            connects += 1
            if connects > after:
                raise _network_timeout()
        await sock_connect(connection, target)

    monkeypatch.setattr(loop, "sock_connect", connect_or_time_out)


def reads_time_out_after_upgrade(
    monkeypatch: pytest.MonkeyPatch, address: Address
) -> None:
    """Make every `recv` of the client of `address` after its upgrade time out."""
    recv = socket.socket.recv
    upgraded = False

    def read_or_time_out(connection: socket.socket, size: int, *rest: int) -> bytes:
        nonlocal upgraded
        if not _is_client_of(address, connection):
            return recv(connection, size, *rest)
        if upgraded:
            raise _network_timeout()
        received = recv(connection, size, *rest)
        upgraded = received.startswith(_UPGRADED)
        return received

    monkeypatch.setattr(socket.socket, "recv", read_or_time_out)
