"""The outcomes the bounded calls share: what went wrong on the wire or the clock.

`speak`, `fetch_health` and the hearing session each return their own success
records and these, so a caller matches one closed union per call:

- `Cut`: the connection was up and the answer ended, closed or was reset
  before it was whole.
- `PastDeadline`: the caller's own deadline passed, at connect, send or any read.
- `OverCap`: the body would pass the byte cap; reading stops there.
- `Malformed`: the answer breaks the wire.
- `Unreachable`: the name did not resolve, no address accepted the connection (a
  timeout the network reports included), or the service did not open the session
  within the opening bound.

`Refused` and `Busy` are the two answers of a refusal body, which `refusal_outcome`
reads from a response in one place for `speak`, the voice preference and the
hearing session's upgrade; a refusal off the wire is `Malformed`.

- `Refused`: a refusal of the wire, with its status, code and param.
- `Busy`: the 429 and the wait the service asks for; the app decides to retry.
  The hearing session ends with it at its first opening; `busy_wait` reads it
  from a response.

The caller's own deadline is `PastDeadline` before anything else; then the hearing
session's opening bound is `Unreachable`; a timeout the network reports is
`Unreachable` before the connection is up and `Cut` after; then a closed or reset
connection is `Cut`; only then a parse failure is `Malformed`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import ValidationError

from speech_client.wire import (
    REFUSAL_STATUS,
    RETRY_AFTER_HEADER,
    Refusal,
    RefusalCode,
    RequestField,
    refusal,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from http import HTTPStatus


@dataclass(frozen=True, slots=True)
class Cut:
    """The answer ended, closed or was reset before it was whole."""


@dataclass(frozen=True, slots=True)
class PastDeadline:
    """The caller's own deadline passed."""


@dataclass(frozen=True, slots=True)
class OverCap:
    """The body would pass the byte cap."""


@dataclass(frozen=True, slots=True)
class Malformed:
    """The answer breaks the wire."""


@dataclass(frozen=True, slots=True)
class Unreachable:
    """The connection never came up, or the service never opened the session."""


@dataclass(frozen=True, slots=True)
class Refused:
    """A refusal of the wire."""

    refusal: Refusal

    @property
    def status(self) -> HTTPStatus:
        """The HTTP status the service answered."""
        return self.refusal.status

    @property
    def code(self) -> RefusalCode:
        """Why the service refused."""
        return self.refusal.error.code

    @property
    def param(self) -> RequestField | None:
        """The request field at fault, if any."""
        return self.refusal.error.param


@dataclass(frozen=True, slots=True)
class Busy:
    """The service is busy and asks for a wait."""

    wait: BusyWait


class RetryAfterError(ValueError):
    """A `busy` answer whose `Retry-After` is not a whole number of seconds."""


@dataclass(frozen=True)
class BusyWait:
    """How long the service asks the app to wait after a `busy` refusal."""

    retry_after_seconds: int


def busy_wait(status: int, headers: Mapping[str, str]) -> BusyWait | None:
    """The wait a `busy` answer asks for, or `None` for any other status.

    Raises `RetryAfterError` when a `busy` answer lacks a `Retry-After` of whole
    seconds, at least 1: the service never sends a date.
    """
    if status != REFUSAL_STATUS[RefusalCode.BUSY]:
        return None
    wanted = RETRY_AFTER_HEADER.lower()
    value = next((v for name, v in headers.items() if name.lower() == wanted), None)
    if value is None or not (value.isascii() and value.isdigit()) or int(value) < 1:
        message = (
            f"{RETRY_AFTER_HEADER} must be whole seconds, at least 1, got {value!r}"
        )
        raise RetryAfterError(message)
    return BusyWait(retry_after_seconds=int(value))


def refusal_outcome(
    status: int, headers: Mapping[str, str], body: bytes
) -> Refused | Busy | Malformed:
    """The outcome of an answer that refuses, or `Malformed` when it breaks the wire.

    The body must be a refusal exactly as the wire builds it for its code, the
    status the one that code is answered with, and a `busy` must carry its wait.
    """
    try:
        parsed = Refusal.model_validate_json(body)
        wait = busy_wait(status, headers)
    except ValidationError, RetryAfterError:
        return Malformed()
    if parsed.status != status or parsed != refusal(
        parsed.error.code, parsed.error.param
    ):
        return Malformed()
    return Refused(parsed) if wait is None else Busy(wait)
