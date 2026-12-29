"""An app lets the player play on unheard and be heard again.

The flows run in Chromium on the stand-in app's page, on a context the test steps: the
ear listens behind the `setHeard` switch, an analyser reads `tap` before it.
"""

from __future__ import annotations

import asyncio
import math
from typing import TYPE_CHECKING

import pytest

from tests.support.browser_pause_at_support import step_past_the_fade, throw_hold
from tests.support.browser_player_support import (
    ALL_ENDED,
    AUDIBLE_RMS,
    CLICK_STEP,
    FULL_PEAK,
    INTO_THE_EDGE_QUANTA,
    LONG,
    NATURAL,
    OTHER,
    SHORT,
    SILENT_PEAK,
    SOUND_SECONDS,
    STRETCH_SECONDS,
    SUSPENDED,
    action_times,
    bytes_of,
    ends,
    events,
    full_throughout,
    largest_step,
    loudest_peak,
    peaks_between,
    quantum_seconds,
    reversal_peaks,
    silent_throughout,
    start_of,
    starts,
    stepped,
    url,
)
from tests.support.browser_support import STREAMED_PATH

if TYPE_CHECKING:
    from pathlib import Path

    from tests.support.browser_player_support import SteppedStage
    from tests.support.player_snapshot_support import PlayerSnapshot

pytestmark = [pytest.mark.browser, pytest.mark.integration]

# The position `pauseAt` holds the long sound at, past what the cell has played.
HOLD_AT = 0.5
# Render quanta before a fade's end at which the switch is thrown into it: in the last
# third of the edge, so that the hold cuts the switch's own edge well above silence.
BEFORE_THE_END_QUANTA = 3


@pytest.mark.parametrize(
    "route", [SHORT, f"{STREAMED_PATH}/short.wav"], ids=["whole", "streamed"]
)
def test_a_sound_unheard_from_its_start_is_silent_while_the_tap_reads_it(
    tmp_path: Path, route: str
) -> None:
    async def scenario() -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.act("readTap")
            await stage.set_heard(heard=False)
            await stage.hand_over(url(route))
            # A streamed sound has its start before the app lets the rest of it go.
            await stage.until("s.sounds[0].start !== null")
            stage.side.held_release.set()
            return await stage.finish()

    seen = asyncio.run(scenario())

    assert silent_throughout(seen, 0, math.inf)
    assert seen["sounds"][0]["peakTapRms"] > AUDIBLE_RMS
    assert starts(seen) == ["playing"]
    assert ends(seen) == ["played"]
    assert seen["sounds"][0]["playedSeconds"] == pytest.approx(
        SOUND_SECONDS["short.wav"]
    )


@pytest.mark.parametrize("heard", [True, False], ids=["heard", "unheard"])
def test_the_switch_and_the_next_sound_in_one_task_change_the_whole_of_that_sound(
    tmp_path: Path, *, heard: bool
) -> None:
    async def scenario() -> tuple[PlayerSnapshot, PlayerSnapshot]:
        async with stepped(tmp_path) as stage:
            await stage.set_heard(heard=not heard)
            await stage.prepare_bytes(OTHER, OTHER)
            await stage.hand_over(url(SHORT))
            await stage.finish()
            await stage.step_for(STRETCH_SECONDS)
            between = await stage.snapshot()
            await stage.act("setHeardThenPlay", heard, bytes_of(OTHER))
            return between, await stage.finish()

    between, seen = asyncio.run(scenario())

    [thrown] = action_times(seen, "switch+play")
    assert between["contextStates"][0] == "running"
    assert ends(seen) == ["played", "played"]
    if heard:
        assert silent_throughout(seen, 0, thrown)
        start = start_of(seen, 1)
        assert full_throughout(seen, start, start + SOUND_SECONDS["other.wav"] / 2)
    else:
        assert loudest_peak(between, 0) >= FULL_PEAK
        assert silent_throughout(seen, thrown, math.inf)


@pytest.mark.parametrize("heard", [True, False], ids=["to_heard", "to_unheard"])
def test_the_switch_in_the_middle_of_a_sound_takes_a_click_free_edge(
    tmp_path: Path, *, heard: bool
) -> None:
    async def scenario() -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.set_heard(heard=not heard)
            await stage.play_decoded(NATURAL)
            await stage.set_heard(heard=heard)
            return await stage.finish()

    seen = asyncio.run(scenario())

    [*_, thrown] = action_times(seen, "heard" if heard else "unheard")
    start = start_of(seen)
    after = thrown + STRETCH_SECONDS
    end = start + SOUND_SECONDS["natural.wav"]
    if heard:
        assert silent_throughout(seen, 0, thrown)
        assert full_throughout(seen, after, end)
    else:
        assert full_throughout(seen, start, thrown)
        assert silent_throughout(seen, after, math.inf)
    edge = peaks_between(seen, thrown - quantum_seconds(seen), after)
    assert largest_step(edge) < CLICK_STEP
    assert any(SILENT_PEAK < peak < FULL_PEAK for peak in edge)
    assert ends(seen) == ["played"]
    assert seen["playedSeries"] == sorted(seen["playedSeries"])
    assert seen["sounds"][0]["playedSeconds"] == pytest.approx(
        SOUND_SECONDS["natural.wav"]
    )


@pytest.mark.parametrize("over_by", ["stop", "mute_unmute", "natural_end"])
@pytest.mark.parametrize("heard", [True, False], ids=["to_heard", "to_unheard"])
def test_a_switch_whose_edge_outlives_its_sound_holds_for_the_next_sound(
    tmp_path: Path, *, heard: bool, over_by: str
) -> None:
    async def scenario() -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.set_heard(heard=not heard)
            await stage.play_decoded(SHORT if over_by == "natural_end" else LONG)
            if over_by == "natural_end":
                seen = await stage.snapshot()
                left = start_of(seen) + SOUND_SECONDS["short.wav"] - seen["contextNow"]
                await stage.step(stage.quanta_for(left) - INTO_THE_EDGE_QUANTA)
                await stage.set_heard(heard=heard)
            elif over_by == "stop":
                await stage.act("stop")
                await stage.step(INTO_THE_EDGE_QUANTA)
                await stage.set_heard(heard=heard)
            else:
                await stage.set_heard(heard=heard)
                await stage.step(INTO_THE_EDGE_QUANTA)
                await stage.set_muted(muted=True)
                await stage.set_muted(muted=False)
            await stage.step_for(STRETCH_SECONDS)
            await stage.until("s.sounds[0].endedValue !== null")
            await stage.hand_over_decoded(SHORT)
            return await stage.finish()

    seen = asyncio.run(scenario())

    start = start_of(seen, 1)
    if heard:
        assert full_throughout(seen, start, start + SOUND_SECONDS["short.wav"] / 2)
    else:
        assert silent_throughout(seen, start, math.inf)


async def held_stopped_and_followed(stage: SteppedStage) -> None:
    """A `pauseAt`, a resume, a pause, a resume, a stop and a next sound to its end.

    A step does not wait for a source's `ended`, from which the player ends a sound and
    starts the next. So the stage steps fixed stretches and waits for each end without
    page time, and no start or clock read depends on the step the event fell into.
    """
    await stage.play_decoded(LONG)
    await stage.pause_at(0, HOLD_AT)
    await stage.until_resolved()
    await stage.act("resume")
    await stage.step_for(STRETCH_SECONDS)
    await stage.paused()
    await stage.act("resume")
    await stage.step_for(STRETCH_SECONDS)
    await stage.act("stop")
    await stage.step_for(STRETCH_SECONDS)
    await stage.until("s.sounds[0].endedValue !== null")
    await stage.hand_over_decoded(SHORT)
    await stage.step_for(SOUND_SECONDS["short.wav"] + STRETCH_SECONDS)
    await stage.until(ALL_ENDED)


def behaviour(seen: PlayerSnapshot) -> dict[str, object]:
    """What the app reads of its sounds, and when on the context's clock it did."""
    return {
        "events": events(seen),
        "starts": [sound["start"] for sound in seen["sounds"]],
        "ends": [
            (sound["endedValue"], sound["playedSeconds"]) for sound in seen["sounds"]
        ],
        "positions": seen["playedSeries"],
        "holds": seen["pauseAts"],
        "switches": [action["at"] for action in seen["actions"]],
        "fades": seen["ramps"],
        "clock": seen["contextNow"],
    }


def test_holds_positions_and_ends_are_the_same_unheard_as_heard(tmp_path: Path) -> None:
    async def scenario(*, heard: bool) -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.set_heard(heard=heard)
            await held_stopped_and_followed(stage)
            return await stage.snapshot()

    heard = asyncio.run(scenario(heard=True))
    unheard = asyncio.run(scenario(heard=False))

    assert behaviour(unheard) == behaviour(heard)
    assert ends(heard) == ["stopped", "played"]
    assert loudest_peak(heard, 0) >= FULL_PEAK
    assert silent_throughout(unheard, 0, math.inf)


def after_resume(seen: PlayerSnapshot) -> list[float]:
    """The peaks of the first stretch after the resume.

    Every run renders this much, while how far it runs on depends on the step its
    sound's `ended` fell into.
    """
    [resumed] = action_times(seen, "resume")
    return peaks_between(seen, resumed, resumed + STRETCH_SECONDS)


@pytest.mark.parametrize(
    ("hold", "then_stopped"),
    [("pause", False), ("pauseAt", False), ("pause", True)],
    ids=[
        "resume_after_a_pause",
        "resume_after_a_pause_at_hold",
        "stop_a_new_sound_and_resume",
    ],
)
@pytest.mark.parametrize("heard", [True, False], ids=["to_heard", "to_unheard"])
def test_an_edge_that_a_hold_cuts_off_is_complete_when_the_player_sounds(
    tmp_path: Path, hold: str, *, then_stopped: bool, heard: bool
) -> None:
    async def scenario(*, before: bool) -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.set_heard(heard=before)
            await stage.play_decoded(LONG)
            await throw_hold(stage, hold, HOLD_AT)
            quantum = quantum_seconds(await stage.snapshot())
            await step_past_the_fade(stage, -BEFORE_THE_END_QUANTA * quantum)
            await stage.set_heard(heard=heard)
            await stage.step_until(SUSPENDED, within_seconds=STRETCH_SECONDS)
            if then_stopped:
                await stage.act("stop")
                await stage.hand_over_decoded(OTHER)
            await stage.stand_still_for(STRETCH_SECONDS)
            await stage.act("resume")
            return await stage.finish()

    seen = asyncio.run(scenario(before=not heard))

    [*_, thrown] = action_times(seen, "heard" if heard else "unheard")
    [resumed] = action_times(seen, "resume")
    # The context stood still before the switch's own edge was over.
    assert resumed - thrown <= 2 * BEFORE_THE_END_QUANTA * quantum_seconds(seen)
    if heard:
        assert silent_throughout(seen, 0, thrown)
        # Complete: the pause's own fade in, as when the player was heard throughout.
        throughout = asyncio.run(scenario(before=True))
        fade_in = after_resume(seen)
        assert fade_in == pytest.approx(after_resume(throughout), abs=SILENT_PEAK)
        assert largest_step(fade_in) < CLICK_STEP
        assert max(fade_in) >= FULL_PEAK
    else:
        assert loudest_peak(seen, 0) >= FULL_PEAK
        assert silent_throughout(seen, resumed, math.inf)
    assert ends(seen) == (["stopped", "played"] if then_stopped else ["played"])


@pytest.mark.parametrize("heard", [True, False], ids=["to_heard", "to_unheard"])
def test_the_switch_while_paused_is_whole_when_the_player_resumes(
    tmp_path: Path, *, heard: bool
) -> None:
    async def scenario(*, before: bool) -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.set_heard(heard=before)
            await stage.play_decoded(NATURAL)
            await stage.paused()
            await stage.set_heard(heard=heard)
            await stage.act("resume")
            return await stage.finish()

    switched = asyncio.run(scenario(before=not heard))
    never_switched = asyncio.run(scenario(before=heard))

    # The pause's own fade in when heard, silence when not.
    assert after_resume(switched) == pytest.approx(
        after_resume(never_switched), abs=SILENT_PEAK
    )
    if heard:
        assert max(after_resume(switched)) >= FULL_PEAK
    else:
        [resumed] = action_times(switched, "resume")
        assert silent_throughout(switched, resumed, math.inf)


@pytest.mark.parametrize(
    ("before", "while_muted"),
    [(True, None), (False, None), (False, True), (True, False)],
    ids=[
        "heard_through_mute",
        "unheard_through_mute",
        "set_heard_while_muted",
        "set_unheard_while_muted",
    ],
)
def test_mute_wins_and_the_switch_keeps_its_last_value(
    tmp_path: Path, *, before: bool, while_muted: bool | None
) -> None:
    async def scenario() -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.set_heard(heard=before)
            await stage.play_decoded(NATURAL)
            await stage.set_muted(muted=True)
            if while_muted is not None:
                await stage.set_heard(heard=while_muted)
            await stage.hand_over(url(SHORT))
            await stage.step_for(STRETCH_SECONDS)
            await stage.set_muted(muted=False)
            await stage.hand_over_decoded(OTHER)
            return await stage.finish()

    seen = asyncio.run(scenario())

    muted_at, unmuted_at = action_times(seen, "mute")
    assert ends(seen) == ["muted", "muted", "played"]
    assert silent_throughout(seen, muted_at, unmuted_at)
    if before if while_muted is None else while_muted:
        assert loudest_peak(seen, unmuted_at) >= FULL_PEAK
    else:
        assert silent_throughout(seen, unmuted_at, math.inf)


def seconds_to_silence(seen: PlayerSnapshot, since: float) -> float:
    """The seconds from `since` of the context clock to the first silent quantum."""
    return next(
        at - since
        for at, peak in seen["heardPeaks"]
        if at >= since and peak <= SILENT_PEAK
    )


def test_a_repeated_call_leaves_the_edge_of_the_first(tmp_path: Path) -> None:
    async def scenario() -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.play_decoded(LONG)
            await stage.set_heard(heard=False)
            await stage.step_for(STRETCH_SECONDS)
            await stage.set_heard(heard=True)
            await stage.step_for(STRETCH_SECONDS)
            await stage.set_heard(heard=False)
            await stage.step(INTO_THE_EDGE_QUANTA)
            await stage.set_heard(heard=False)
            await stage.step_for(STRETCH_SECONDS)
            return await stage.snapshot()

    seen = asyncio.run(scenario())

    once, repeated, _ = action_times(seen, "unheard")
    assert seconds_to_silence(seen, repeated) == pytest.approx(
        seconds_to_silence(seen, once), abs=quantum_seconds(seen)
    )


def test_a_reversal_within_the_edge_continues_from_the_level_reached(
    tmp_path: Path,
) -> None:
    async def scenario() -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.play_decoded(LONG)
            await stage.set_heard(heard=False)
            await stage.step(INTO_THE_EDGE_QUANTA)
            await stage.set_heard(heard=True)
            await stage.step_for(STRETCH_SECONDS)
            return await stage.snapshot()

    seen = asyncio.run(scenario())

    turn = reversal_peaks(seen, "unheard", "heard")
    assert largest_step(turn) < CLICK_STEP
    assert SILENT_PEAK < min(turn) < FULL_PEAK
    [turned] = action_times(seen, "heard")
    assert full_throughout(seen, turned + STRETCH_SECONDS / 2, seen["contextNow"])


def test_a_call_after_close_is_ignored(tmp_path: Path) -> None:
    async def scenario() -> PlayerSnapshot:
        async with stepped(tmp_path) as stage:
            await stage.play_decoded(SHORT)
            await stage.act("close")
            await stage.set_heard(heard=False)
            await stage.set_heard(heard=True)
            return await stage.snapshot()

    seen = asyncio.run(scenario())

    assert seen["contextStates"] == ["closed"]
    assert ends(seen) == ["stopped"]
