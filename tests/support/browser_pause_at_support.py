"""What the browser cells of the player's hold at a position share.

The cells throw `pauseAt` of the player (`packages/browser`) on a stepped stage and read
what the page saw: the call's result, how the sound it held ended, and the audio the
context rendered.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from tests.support.browser_player_support import (
    SOUND_SECONDS,
    audible_seconds,
    last_ramp_end,
    quantum_seconds,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from tests.support.browser_player_support import SteppedStage
    from tests.support.player_snapshot_support import PlayerSnapshot

# A position well inside the long sound and past the first chunk of its streamed form.
HOLD_AT = 2.0
LONG_SECONDS = SOUND_SECONDS["long.wav"]


def held_at(position: object) -> dict[str, object]:
    """A held call's result at `position`, a number or `pytest.approx` of one."""
    return {"kind": "held", "playedSeconds": position}


def silent_from(seen: PlayerSnapshot, at: float) -> bool:
    """Whether every quantum that starts from `at` of the clock was silent."""
    return audible_seconds(seen, at, math.inf) == 0


async def mute(stage: SteppedStage) -> None:
    await stage.set_muted(muted=True)


async def throw_hold(stage: SteppedStage, hold: str, position: float) -> None:
    """Throw the app's hold: `pauseAt` at `position`, or `pause`."""
    if hold == "pauseAt":
        await stage.pause_at(0, position)
    else:
        await stage.act("pause")


async def step_past_the_fade(stage: SteppedStage, seconds: float) -> PlayerSnapshot:
    """Render in one step to `seconds` past the last fade to silence; the page after.

    A negative `seconds` stops that long before the fade's end.
    """
    thrown = await stage.snapshot()
    await stage.step_for(last_ramp_end(thrown, 0) + seconds - thrown["contextNow"])
    return await stage.snapshot()


async def mute_during_the_fade(stage: SteppedStage) -> None:
    two_quanta = 2 * quantum_seconds(await stage.snapshot())
    await step_past_the_fade(stage, -two_quanta)
    await mute(stage)


# The switch the app throws while a call waits, and how the sound it ends reads.
SWITCHES: dict[str, tuple[Callable[[SteppedStage], Awaitable[None]], str]] = {
    "stop": (lambda stage: stage.act("stop"), "stopped"),
    "mute": (mute, "muted"),
    "mute_during_the_fade": (mute_during_the_fade, "muted"),
    "close": (lambda stage: stage.act("close"), "stopped"),
}
