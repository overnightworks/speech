"""The player cells' support records a failed cell, without Chromium."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, cast

import pytest
from pydantic import ValidationError

from tests.support import browser_player_support
from tests.support.browser_player_support import (
    PAUSED_SOUND,
    Recording,
    Stage,
    SteppedStage,
    action_times,
    heard_start_of,
    quantum_seconds,
    start_of,
    take_recordings,
)
from tests.support.browser_support import AppSide

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from playwright.async_api import Page


class StalledPage:
    """A page whose script never answers."""

    async def evaluate(self, *_: object) -> None:
        """Wait for ever."""
        await asyncio.Event().wait()


def test_the_record_of_a_failed_cell_marks_gaps_repeats_late_starts_and_suspends(
    tmp_path: Path,
) -> None:
    seen = json.loads(PAUSED_SOUND.read_text())
    reports = seen["heardPeaks"]
    gap_after, gap_before = 9, 14
    seen["heardPeaks"] = [
        *(
            report
            for index, report in enumerate(reports)
            if not gap_after < index < gap_before
        ),
        reports[-1],
    ]

    path = Recording(tmp_path / "records", seen).write("tests/test_x.py::test_y[case]")

    record = json.loads(path.read_text())
    step = quantum_seconds(seen)
    assert path.name == "tests_test_x.py_test_y_case_.json"
    assert record["cell"] == "tests/test_x.py::test_y[case]"
    assert record["snapshot"]["sampleRate"] == seen["sampleRate"]
    assert record["markers"]["quantumReports"] == [
        {
            "kind": "gap",
            "after": reports[gap_after][0],
            "before": reports[gap_before][0],
            "missing": gap_before - gap_after - 1,
        },
        {"kind": "duplicate", "at": reports[-1][0]},
    ]
    [started] = record["markers"]["heardStarts"]
    assert started["announced"] == start_of(seen)
    assert started["heard"] == heard_start_of(seen)
    assert started["announced"] + started["lateSeconds"] == pytest.approx(
        started["heard"]
    )
    assert started["lateSeconds"] >= -step
    [pause] = record["markers"]["pauses"]
    assert pause["pausedAt"] == action_times(seen, "pause")[0]
    assert pause["suspendSeconds"] > 0
    assert pause["pausedAt"] + pause["suspendSeconds"] == pytest.approx(
        pause["suspendedAt"]
    )


class AnsweringPage:
    """A page whose script answers `answer`."""

    def __init__(self, answer: object) -> None:
        """Keep what the page will answer."""
        self.answer = answer

    async def evaluate(self, *_: object) -> object:
        """Answer at once."""
        return self.answer


async def _taken_on_failure(page: AnsweringPage, recording: Recording) -> None:
    await recording.take_if_none(cast("Page", page))


async def _read_by_the_cell(page: AnsweringPage, recording: Recording) -> None:
    stage = Stage(AppSide.new(), cast("Page", page), "", recording)
    with pytest.raises(ValidationError):
        await stage.snapshot()


async def _read_by_a_held_step(page: AnsweringPage, recording: Recording) -> None:
    stage = SteppedStage(AppSide.new(), cast("Page", page), "", recording)
    wrong, page.answer = page.answer, json.loads(PAUSED_SOUND.read_text())
    await stage.snapshot()
    page.answer = wrong
    with pytest.raises(ValidationError):
        await stage.stand_still_for(0.1)
    await recording.take_if_none(cast("Page", page))


@pytest.mark.parametrize(
    "read", [_taken_on_failure, _read_by_the_cell, _read_by_a_held_step]
)
def test_the_record_keeps_all_a_page_said_in_a_snapshot_of_another_shape(
    tmp_path: Path, read: Callable[[AnsweringPage, Recording], Awaitable[None]]
) -> None:
    answer = {**json.loads(PAUSED_SOUND.read_text()), "tapRms": "off"}
    recording = Recording(tmp_path)

    asyncio.run(read(AnsweringPage(answer), recording))

    record = json.loads(recording.write("cell").read_text())
    assert record["snapshot"] == answer
    assert record["markers"] is None
    assert "tapRms" in record["note"]


def test_a_cell_that_opened_two_stages_keeps_the_recording_of_each(
    tmp_path: Path,
) -> None:
    take_recordings()
    first, second = Recording(tmp_path), Recording(tmp_path)
    browser_player_support.keep_for_report(first)
    browser_player_support.keep_for_report(second)

    assert take_recordings() == [first, second]
    assert take_recordings() == []


def test_a_step_the_page_does_not_end_fails_naming_the_step(tmp_path: Path) -> None:
    stage = SteppedStage(
        AppSide.new(), cast("Page", StalledPage()), "", Recording(tmp_path)
    )

    rendering = stage.render(7, within_seconds=0.01)

    with pytest.raises(TimeoutError, match="step of 7 render quanta"):
        asyncio.run(rendering)
