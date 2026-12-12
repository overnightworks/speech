"""The monotonic clock the composition root builds for the `Clock` port."""

from __future__ import annotations

import asyncio
import time


class LoopClock:
    """The process's monotonic time, waited on through the event loop."""

    def now(self) -> float:
        """The time now, in seconds."""
        return time.monotonic()

    async def sleep_until(self, deadline: float) -> None:
        """Return once `deadline` has passed."""
        await asyncio.sleep(max(0.0, deadline - time.monotonic()))
