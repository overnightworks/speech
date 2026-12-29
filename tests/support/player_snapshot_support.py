"""What the player's page reports, checked where the test reads it.

`window.playerPage.snapshot()` and `step()` of `tests/fixtures/browser/player_page.js`
answer these shapes. A missing or mistyped key fails the read; a key the page adds is
kept, so the record of a failed cell holds all the page said.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NotRequired, TypedDict

from pydantic import ConfigDict, TypeAdapter, with_config

if TYPE_CHECKING:
    from playwright.async_api import Page

_KEEP_ADDED_KEYS = ConfigDict(extra="allow")


@with_config(_KEEP_ADDED_KEYS)
class SoundStart(TypedDict):
    """Where a sound started on the context's clock."""

    contextTime: float
    onThePlayersContext: bool


@with_config(_KEEP_ADDED_KEYS)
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


@with_config(_KEEP_ADDED_KEYS)
class LogEntry(TypedDict):
    """A sound's start or end as the page was told of it."""

    event: str
    id: int
    value: str
    at: float


# A connection between two audio nodes; `from` is a keyword, so no class syntax.
Edge = with_config(_KEEP_ADDED_KEYS)(
    TypedDict(
        "Edge",
        {"from": int, "fromKind": str, "to": int | None, "toKind": str},
    )
)

# The span of the context's clock in which the page's task was blocked.
Stall = with_config(_KEEP_ADDED_KEYS)(TypedDict("Stall", {"from": float, "to": float}))


@with_config(_KEEP_ADDED_KEYS)
class ByteLengths(TypedDict):
    """The length of bytes the page handed over, before and after."""

    before: int
    after: int | None


@with_config(_KEEP_ADDED_KEYS)
class ScheduledChunk(TypedDict):
    """A source's start call: when it plays and for how long."""

    start: float
    seconds: float


@with_config(_KEEP_ADDED_KEYS)
class Action(TypedDict):
    """A switch of the app and when it was thrown."""

    name: str
    at: float


@with_config(_KEEP_ADDED_KEYS)
class Ramp(TypedDict):
    """A ramp of the player's volume."""

    target: float
    endsAt: float


@with_config(_KEEP_ADDED_KEYS)
class StateChange(TypedDict):
    """A state the context entered."""

    state: str
    at: float


@with_config(_KEEP_ADDED_KEYS)
class PauseAtResult(TypedDict):
    """How a `pauseAt` ended."""

    kind: str
    playedSeconds: NotRequired[float]


@with_config(_KEEP_ADDED_KEYS)
class PauseAtCall(TypedDict):
    """A `pauseAt` the app threw."""

    target: int | str
    seconds: float
    result: PauseAtResult | None
    resolvedAt: float | None


@with_config(_KEEP_ADDED_KEYS)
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
    heardPeaks: list[tuple[float, float]]
    heardSpikes: list[tuple[float, float]]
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


@with_config(_KEEP_ADDED_KEYS)
class StepReply(TypedDict):
    """The frames the stepped context has rendered, at its rate."""

    frames: int
    sampleRate: int


_SNAPSHOT = TypeAdapter(PlayerSnapshot)
_STEP_REPLY = TypeAdapter(StepReply)


async def read_snapshot(page: Page) -> PlayerSnapshot:
    """The page's snapshot now."""
    return _SNAPSHOT.validate_python(
        await page.evaluate("window.playerPage.snapshot()")
    )


async def read_step(page: Page, quanta: int) -> StepReply:
    """Render `quanta` render quanta on the page's stepped context."""
    return _STEP_REPLY.validate_python(
        await page.evaluate("quanta => window.playerPage.step(quanta)", quanta)
    )
