"""The reconnect bound's decisions: pure, with no I/O and no asyncio.

`HearingSession` keeps the sockets, the futures and the sleeping and asks this
module when an opening must be over, whether a session's end ends the hearing, and
how long to pause. Times are readings of one clock the caller owns.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from speech_client.outcomes import Busy, Cut, PastDeadline, Refused, Unreachable
from speech_client.realtime_wire import SessionCreated, SessionUpdated
from speech_client.wire import DRAIN_CLOSE_CODE, RefusalCode

if TYPE_CHECKING:
    from speech_client.realtime_wire import ServerEvent


@dataclass(frozen=True, slots=True)
class ReconnectBound:
    """How long and how often the session tries to reopen."""

    attempts: int
    pause_seconds: float
    within_seconds: float


class ReconnectCause(StrEnum):
    """Why a session was reopened."""

    DRAIN = "drain"
    CUT = "cut"


@dataclass(frozen=True, slots=True)
class ReconnectFailed:
    """The reconnect bound ran out before a session opened."""


@dataclass(slots=True)
class Interrupted:
    """The reconnect under way: why, from when, and how many attempts failed."""

    cause: ReconnectCause
    unheard_start_ms: int
    at: float
    failed_attempts: int = 0


class _Flag(Protocol):
    def is_set(self) -> bool: ...


class _Opening(Protocol):
    def when(self) -> float | None: ...


class WireFacts[Outcome](Protocol):
    """What one wire session tells the bound about how it went."""

    @property
    def ended(self) -> Outcome | None: ...
    @property
    def opening(self) -> _Opening | None: ...
    @property
    def opened(self) -> _Flag: ...
    @property
    def close_code(self) -> int | None: ...
    @property
    def failed_sent(self) -> bool: ...
    @property
    def answered(self) -> bool: ...
    @property
    def last_turn_end_ms(self) -> int: ...
    @property
    def opened_at(self) -> float: ...
    @property
    def carried(self) -> Interrupted | None: ...


def reopening_cause(outcome: object, wire: WireFacts[object]) -> ReconnectCause | None:
    """Why a session's end asks for a reopening, `None` when it does not."""
    if not isinstance(outcome, Cut) or wire.failed_sent:
        return None
    if wire.close_code == DRAIN_CLOSE_CODE:
        return ReconnectCause.DRAIN
    return ReconnectCause.CUT


def answers(event: ServerEvent) -> bool:
    """Whether an event after `session.created` is about the audio or a transcript."""
    return not isinstance(event, SessionCreated | SessionUpdated)


def is_failed_attempt(outcome: object) -> bool:
    """Whether an outcome counts as a failed attempt of a reconnect."""
    if isinstance(outcome, Refused):
        return outcome.code is RefusalCode.UNAVAILABLE
    return isinstance(outcome, Busy | Unreachable | Cut)


class Reconnecting:
    """The reconnect under way, if any, and the bound it runs against."""

    def __init__(self, bound: ReconnectBound, opening_seconds: float) -> None:
        self._bound = bound
        self._opening_seconds = opening_seconds
        self._interrupted: Interrupted | None = None

    def opening_at(self, attempt_started: float) -> float | None:
        """When an opening begun now must be over; `None` once the bound ran out."""
        opening_at = attempt_started + self._opening_seconds
        if self._interrupted is None:
            return opening_at
        bound_ends_at = self._interrupted.at + self._bound.within_seconds
        if attempt_started >= bound_ends_at:
            return None
        return min(opening_at, bound_ends_at)

    def ended_by[Outcome](
        self, outcome: Outcome, wire: WireFacts[Outcome], now: float
    ) -> Outcome | ReconnectFailed | None:
        """The outcome that ends the hearing, or `None` when another opening follows.

        A reopening records its reconnect as the one under way.
        """
        if wire.opened.is_set():
            cause = reopening_cause(outcome, wire)
            if cause is None:
                return outcome
            interrupted = _interruption_by(cause, wire, now)
            if interrupted.failed_attempts >= self._bound.attempts:
                return ReconnectFailed()
            self._interrupted = interrupted
            return None
        interrupted = self._interrupted
        if interrupted is None or not is_failed_attempt(outcome):
            return outcome
        interrupted.failed_attempts += 1
        if interrupted.failed_attempts >= self._bound.attempts:
            return ReconnectFailed()
        return None

    def past_deadline[Outcome](
        self, deadline_at: float, now: float, wire: WireFacts[Outcome] | None
    ) -> Outcome | PastDeadline | Unreachable | ReconnectFailed:
        """The outcome of a hearing whose deadline passed while `wire` ran."""
        if wire is None:
            # A pause ends at the reconnect bound; only a strictly smaller deadline wins
            # against it.
            bound_ran_out = self.opening_at(deadline_at) is None
            return ReconnectFailed() if bound_ran_out else PastDeadline()
        # A deadline that cuts the polite close of an end keeps that end.
        if wire.ended is not None:
            return wire.ended
        # Only a strictly smaller deadline wins against a pending opening bound.
        opening_at = wire.opening.when() if wire.opening is not None else None
        if opening_at is None or opening_at > deadline_at:
            return PastDeadline()
        if self._interrupted is None:
            return Unreachable()
        # A reopening counts the attempt the bound ended, as when it wins alone.
        ended = self.ended_by(Unreachable(), wire, now)
        if ended is None and self.opening_at(now) is None:
            return ReconnectFailed()
        return ended or PastDeadline()

    def take_interrupted(self) -> Interrupted | None:
        """The reconnect under way, which the session that opened now ends."""
        interrupted, self._interrupted = self._interrupted, None
        return interrupted

    def pause_seconds(self, now: float) -> float | None:
        """How long to wait after a failed attempt; `None` when none failed."""
        interrupted = self._interrupted
        if interrupted is None or interrupted.failed_attempts == 0:
            return None
        bound_ends_in = interrupted.at + self._bound.within_seconds - now
        return max(min(self._bound.pause_seconds, bound_ends_in), 0)


def _interruption_by(
    cause: ReconnectCause, wire: WireFacts[object], now: float
) -> Interrupted:
    """The reconnect a session's end starts, or the one it keeps running.

    A session that answered starts a fresh one. One that did not costs an
    attempt on top of those the reconnect it was opened by had spent, from
    that reconnect's start moved on by the time the session was open, so a
    service that drops every session runs the bound out while the time a
    session stayed open never counts against it.
    """
    if wire.answered:
        return Interrupted(cause, wire.last_turn_end_ms, now)
    carried = wire.carried or Interrupted(cause, wire.last_turn_end_ms, wire.opened_at)
    return Interrupted(
        cause,
        carried.unheard_start_ms,
        carried.at + (now - wire.opened_at),
        carried.failed_attempts + 1,
    )
