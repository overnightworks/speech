"""The monotonic clock behind every deadline: the time now and the wait until one."""

from __future__ import annotations

from typing import Protocol


class Clock(Protocol):
    """Seconds on one monotonic scale, and a wait that follows the same scale."""

    def now(self) -> float:
        """The time now, in seconds."""
        ...

    async def sleep_until(self, deadline: float) -> None:
        """Return once `now()` has reached `deadline`; at once if it already has."""
        ...
