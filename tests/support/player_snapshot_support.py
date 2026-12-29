"""What the player's page reports, checked where the test reads it.

`window.playerPage.snapshot()` and `step()` of `tests/fixtures/browser/player_page.js`
answer these shapes, `play()` the sounds' ids and a cell's condition on a snapshot a
bool. A missing or mistyped value fails the read; a key the page adds is kept, so the
record of a failed cell holds all the page said.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, NotRequired, TypedDict

from pydantic import ConfigDict, Strict, TypeAdapter, with_config

if TYPE_CHECKING:
    from collections.abc import Mapping

    from playwright.async_api import Page

# Strict: a mistyped value fails the read instead of being converted.
PAGE_RECORD = ConfigDict(extra="allow", strict=True)
# A page's pair arrives as a list, which strict mode would not take for a tuple.
_Pair = Annotated[tuple[float, float], Strict(strict=False)]


@with_config(PAGE_RECORD)
class SoundStart(TypedDict):
    """Where a sound started on the context's clock."""

    contextTime: float
    onThePlayersContext: bool


@with_config(PAGE_RECORD)
class PageSound(TypedDict):
    """One sound the app handed to the player."""

    id: int
    startedValue: str | None
    startedCount: int
    endedValue: str | None
    endedCount: int
    endedAt: float | None
    peakTapRms: float
    playedSeconds: float | None
    start: SoundStart | None


@with_config(PAGE_RECORD)
class LogEntry(TypedDict):
    """A sound's start or end as the page was told of it."""

    event: str
    id: int
    value: str
    at: float


# A connection between two audio nodes; `from` is a keyword, so no class syntax.
Edge = with_config(PAGE_RECORD)(
    TypedDict(
        "Edge",
        {"from": int, "fromKind": str, "to": int | None, "toKind": str},
    )
)

# The span of the context's clock in which the page's task was blocked.
Stall = with_config(PAGE_RECORD)(TypedDict("Stall", {"from": float, "to": float}))


@with_config(PAGE_RECORD)
class ByteLengths(TypedDict):
    """The length of bytes the page handed over, before and after."""

    before: int
    after: int | None


@with_config(PAGE_RECORD)
class ScheduledChunk(TypedDict):
    """A source's start call: when it plays and for how long."""

    start: float
    seconds: float


@with_config(PAGE_RECORD)
class Action(TypedDict):
    """A switch of the app and when it was thrown."""

    name: str
    at: float


@with_config(PAGE_RECORD)
class Ramp(TypedDict):
    """A ramp of the player's volume."""

    target: float
    endsAt: float


@with_config(PAGE_RECORD)
class StateChange(TypedDict):
    """A state the context entered."""

    state: str
    at: float


@with_config(PAGE_RECORD)
class PauseAtResult(TypedDict):
    """How a `pauseAt` ended."""

    kind: str
    playedSeconds: NotRequired[float]


@with_config(PAGE_RECORD)
class PauseAtCall(TypedDict):
    """A `pauseAt` the app threw."""

    target: int | str
    seconds: float
    result: PauseAtResult | None
    resolvedAt: float | None


@with_config(PAGE_RECORD)
class PlayerSnapshot(TypedDict):
    """What the page saw, at one instant of the context's clock."""

    exportNames: list[str]
    sounds: list[PageSound]
    log: list[LogEntry]
    errors: list[str]
    edges: list[Edge]
    bytes: dict[str, ByteLengths]
    analysersCreated: int
    sourcesCreated: int
    sourcesStarted: int
    scheduledChunks: list[ScheduledChunk]
    stalls: list[Stall]
    sourcesEnded: int
    instrumentStops: int
    decodesCalled: int
    decodesSettled: int
    resumesCalled: int
    endedAtAction: list[str | None] | None
    playedSeries: list[float]
    heardOnsets: list[float]
    heardPeaks: list[_Pair]
    heardSpikes: list[_Pair]
    contextAtAction: float | None
    actions: list[Action]
    ramps: list[Ramp]
    stateChanges: list[StateChange]
    pauseAts: list[PauseAtCall]
    readPastStop: NotRequired[float]
    contextStates: list[str]
    sampleRate: int
    contextNow: float
    playedNow: list[float]
    renderQuantumFrames: int
    gainValue: float
    tapRms: float | None
    hasBeenActive: bool


@with_config(PAGE_RECORD)
class StepReply(TypedDict):
    """The frames the stepped context has rendered, at its rate."""

    frames: int
    sampleRate: int


_SNAPSHOT = TypeAdapter(PlayerSnapshot)
_STEP_REPLY = TypeAdapter(StepReply)
_SOUND_IDS = TypeAdapter(list[int])
_HOLDS = TypeAdapter(bool)


async def snapshot_answer(page: Page) -> object:
    """The page's snapshot answer now, unchecked, for a failed cell's record."""
    return await page.evaluate("window.playerPage.snapshot()")


def parse_snapshot(answer: object) -> PlayerSnapshot:
    """The page's answer as a snapshot; fails on any other shape."""
    return _SNAPSHOT.validate_python(answer)


async def read_snapshot(page: Page) -> PlayerSnapshot:
    """The page's snapshot now."""
    return parse_snapshot(await snapshot_answer(page))


async def read_step(page: Page, quanta: int) -> StepReply:
    """Render `quanta` render quanta on the page's stepped context."""
    return _STEP_REPLY.validate_python(
        await page.evaluate("quanta => window.playerPage.step(quanta)", quanta)
    )


async def play_sounds(
    page: Page, sounds: tuple[Mapping[str, str | int], ...]
) -> list[int]:
    """Hand the sounds to the player in one task; their ids on the page."""
    return _SOUND_IDS.validate_python(
        await page.evaluate(
            "sounds => window.playerPage.play(...sounds)", list(sounds)
        ),
        strict=True,
    )


async def read_condition(page: Page, function: str) -> bool:
    """What the page function `function` answers now."""
    return _HOLDS.validate_python(await page.evaluate(function), strict=True)
