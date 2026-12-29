"""C2's scheduling at its boundaries, with an injected clock and a level detector."""

from typing import TYPE_CHECKING

import pytest

from speech_service.hearing_session import (
    DEFAULT_LIVE_SILENCE_SECONDS,
    MAX_TURN_SECONDS,
    HearingSession,
    SpeechStart,
    TurnEnd,
    TurnEndedBy,
)
from speech_service.pcm import BYTES_PER_SAMPLE
from speech_service.pcm import HEARING_SAMPLE_RATE as SAMPLE_RATE
from speech_service.voice_windows import (
    PRE_ROLL_SECONDS,
    START_WINDOWS,
    WINDOW_SAMPLES,
    WINDOW_SECONDS,
)
from tests.support.clock_support import FakeClock
from tests.support.detector_support import (
    LOUD_LEVEL,
    LevelDetector,
    ScriptedDetector,
)
from tests.support.hearing_session_support import (
    SILENT_WINDOWS,
    ends,
    level_session,
    quiet,
    seconds,
    speech,
)

BYTES_PER_SECOND = SAMPLE_RATE * BYTES_PER_SAMPLE
PRE_ROLL_MS = int(PRE_ROLL_SECONDS * 1000)

if TYPE_CHECKING:
    from speech_service.hearing_session import SchedulerEvent


def test_speech_starts_a_turn_once_it_is_confirmed_at_the_first_window_of_it() -> None:
    """WIRE-70: a turn starts at the first window of the speech that Silero confirms."""
    session, _ = level_session()
    session.add(quiet(16))

    unconfirmed = session.add(speech(START_WINDOWS - 1))
    confirmed = session.add(speech(1))
    later = session.add(speech(5))

    assert unconfirmed == []
    assert confirmed == [SpeechStart(audio_ms=round(16 * WINDOW_SECONDS * 1000))]
    assert later == []


def test_a_window_of_noise_between_speech_windows_restarts_the_confirmation() -> None:
    session, _ = level_session()

    events = session.add(
        speech(START_WINDOWS - 1) + quiet(1) + speech(START_WINDOWS - 1)
    )

    assert events == []


def test_a_turn_ends_once_the_silence_is_complete_and_not_a_window_before() -> None:
    """WIRE-66: a turn ends once its silence is complete and not a window before."""
    session, _ = level_session()
    session.add(speech(30))

    one_window_short = session.add(quiet(SILENT_WINDOWS - 1))
    complete = session.add(quiet(1))

    assert one_window_short == []
    (ended,) = ends(complete)
    assert ended.ended_by is TurnEndedBy.SILENCE


def test_a_turn_ended_by_silence_names_that_silence_and_the_others_name_none() -> None:
    session, _ = level_session()
    session.add(speech(30))
    (by_silence,) = ends(session.add(quiet(SILENT_WINDOWS)))
    session.add(speech(30))
    by_client = session.commit()

    assert by_silence.silence_ms == round(SILENT_WINDOWS * WINDOW_SECONDS * 1000)
    assert by_client is not None
    assert by_client.silence_ms == 0


def test_the_turn_is_silent_from_its_first_quiet_window_until_speech_returns() -> None:
    session, _ = level_session()

    session.add(speech(30))
    speaking = session.silent
    session.add(quiet(1))
    waiting = session.silent
    session.add(speech(1))
    resumed = session.silent
    session.add(quiet(SILENT_WINDOWS))

    assert (speaking, waiting, resumed, session.silent) == (False, True, False, False)


def test_a_turn_ends_after_the_configured_silence_and_not_the_default() -> None:
    longer = DEFAULT_LIVE_SILENCE_SECONDS * 3
    session = HearingSession(FakeClock().now, LevelDetector(), longer)
    long_windows = round(longer / WINDOW_SECONDS + 0.5)
    session.add(speech(30))

    after_the_default = session.add(quiet(SILENT_WINDOWS))
    after_the_configured = session.add(quiet(long_windows - SILENT_WINDOWS))

    assert ends(after_the_default) == []
    assert len(ends(after_the_configured)) == 1


def test_a_dip_shorter_than_the_silence_does_not_end_the_turn() -> None:
    session, _ = level_session()

    events = session.add(speech(30) + quiet(SILENT_WINDOWS - 1) + speech(30))

    assert ends(events) == []


def test_a_turn_holds_its_voiced_seconds_and_not_its_silence() -> None:
    session, _ = level_session()
    session.add(speech(30) + quiet(5) + speech(10))

    (ended,) = ends(session.add(quiet(SILENT_WINDOWS)))

    assert ended.voiced_seconds == pytest.approx(40 * WINDOW_SECONDS)


@pytest.mark.parametrize("leading", [10, 30])
def test_a_turn_counts_the_voiced_windows_of_its_pre_roll_and_no_older_ones(
    leading: int,
) -> None:
    """Windows from the end threshold up are voiced, confirmed or not."""
    faint, speech = 0.4, 0.9
    probabilities = [faint] * leading + [speech] * 50 + [0.0] * SILENT_WINDOWS
    session = HearingSession(
        FakeClock().now, ScriptedDetector(probabilities), DEFAULT_LIVE_SILENCE_SECONDS
    )

    (ended,) = ends(session.add(quiet(len(probabilities))))

    pre_roll_windows = int(PRE_ROLL_SECONDS / WINDOW_SECONDS)
    assert ended.voiced_seconds == pytest.approx(
        (min(leading, pre_roll_windows) + 50) * WINDOW_SECONDS
    )


def test_a_turn_starts_a_pre_roll_before_its_speech_and_drops_older_audio() -> None:
    """WIRE-66: the audio of a turn starts a pre-roll before its speech."""
    session, _ = level_session()
    session.add(quiet(100))
    speech_ms = round(100 * WINDOW_SECONDS * 1000)

    (ended,) = ends(session.add(speech(30) + quiet(SILENT_WINDOWS)))

    held = len(ended.pcm) / BYTES_PER_SECOND
    assert ended.end_ms - held * 1000 == pytest.approx(speech_ms - PRE_ROLL_MS, abs=1)
    assert held == pytest.approx(
        PRE_ROLL_SECONDS + (30 + SILENT_WINDOWS) * WINDOW_SECONDS, abs=WINDOW_SECONDS
    )


def test_a_turn_after_a_gap_counts_its_place_in_the_session_audio() -> None:
    """WIRE-70: positions count the session's audio, the dropped audio included."""
    session, _ = level_session()
    session.add(speech(30) + quiet(SILENT_WINDOWS))
    session.add(quiet(200))

    (ended,) = ends(session.add(speech(30) + quiet(SILENT_WINDOWS)))

    first_end_ms = round((30 + SILENT_WINDOWS) * WINDOW_SECONDS * 1000)
    speech_ms = first_end_ms + round(200 * WINDOW_SECONDS * 1000)
    held_ms = len(ended.pcm) / BYTES_PER_SECOND * 1000
    assert ended.end_ms - held_ms == pytest.approx(speech_ms - PRE_ROLL_MS, abs=1)
    assert ended.end_ms == pytest.approx(
        speech_ms + (30 + SILENT_WINDOWS) * WINDOW_SECONDS * 1000, abs=1
    )


def test_a_long_quiet_holds_no_more_than_a_pre_roll() -> None:
    session, _ = level_session()
    session.add(seconds(60.0, 0))

    held = session.commit()

    assert isinstance(held, TurnEnd)
    assert len(held.pcm) / BYTES_PER_SECOND <= PRE_ROLL_SECONDS + WINDOW_SECONDS
    assert held.voiced_seconds == 0.0


def test_audio_that_crosses_the_cap_ends_the_turn_at_the_cap_and_opens_the_next() -> (
    None
):
    """WIRE-66: audio that crosses the cap ends the turn at the cap."""
    session, _ = level_session()

    events = session.add(seconds(31.0, LOUD_LEVEL))

    (ended,) = ends(events)
    assert len(ended.pcm) == round(MAX_TURN_SECONDS * BYTES_PER_SECOND)
    assert ended.end_ms == round(MAX_TURN_SECONDS * 1000)
    assert ended.ended_by is TurnEndedBy.CAP
    rest = session.commit()
    assert isinstance(rest, TurnEnd)
    rest_ms = len(rest.pcm) / BYTES_PER_SECOND * 1000
    assert rest.end_ms - rest_ms == pytest.approx(ended.end_ms, abs=1)
    assert len(rest.pcm) / BYTES_PER_SECOND == pytest.approx(1.0, abs=WINDOW_SECONDS)


def test_a_chunking_of_the_audio_does_not_change_its_turns() -> None:
    audio = quiet(40) + speech(60) + quiet(40) + speech(20) + quiet(40)
    whole, _ = level_session()
    expected = whole.add(audio)

    for size in (1, 333, WINDOW_SAMPLES * 2, 1999):
        session, _ = level_session()
        events: list[SchedulerEvent] = []
        for start in range(0, len(audio), size):
            events += session.add(audio[start : start + size])
        assert events == expected


def test_no_partial_is_due_before_four_tenths_of_a_second_of_audio() -> None:
    session, _ = level_session()
    session.add(speech(START_WINDOWS))

    before = session.partial_due()
    session.add(speech(12))

    assert before is None
    assert session.partial_due() is not None


def test_a_partial_carries_the_voiced_seconds_of_the_turn_so_far() -> None:
    session, _ = level_session()
    session.add(quiet(4) + speech(20))

    partial = session.partial_due()

    assert partial is not None
    assert partial.voiced_seconds == pytest.approx(20 * WINDOW_SECONDS)


def test_a_partial_is_due_only_every_four_tenths_of_a_second() -> None:
    session, clock = level_session()
    session.add(speech(20))
    session.partial_started()
    session.add(speech(3))

    clock.jump(0.39)
    too_soon = session.partial_due()
    clock.jump(0.01)

    assert too_soon is None
    assert session.partial_due() is not None


def test_a_partial_waits_for_new_audio() -> None:
    session, clock = level_session()
    session.add(speech(20))
    session.partial_started()

    clock.jump(10.0)

    assert session.partial_due() is None


def test_a_partial_is_not_due_before_speech() -> None:
    session, _ = level_session()
    session.add(quiet(60))

    assert session.partial_due() is None


def test_a_commit_ends_the_open_turn_at_once_for_the_client() -> None:
    """WIRE-63: a commit ends the open turn at once for the client."""
    session, _ = level_session()
    session.add(speech(20))

    ended = session.commit()

    assert ended is not None
    assert ended.voiced_seconds == pytest.approx(20 * WINDOW_SECONDS)
    assert ended == TurnEnd(
        pcm=speech(20),
        end_ms=round(20 * WINDOW_SECONDS * 1000),
        voiced_seconds=ended.voiced_seconds,
        ended_by=TurnEndedBy.CLIENT,
    )


def test_a_commit_with_no_audio_since_the_last_turn_ended_is_nothing() -> None:
    session, _ = level_session()
    session.add(speech(20))
    session.commit()

    assert session.commit() is None


def test_a_turn_ended_by_the_client_leaves_the_next_to_start_at_its_end() -> None:
    session, _ = level_session()
    session.add(speech(20))
    first = session.commit()
    session.add(speech(20))

    second = session.commit()

    assert isinstance(first, TurnEnd)
    assert isinstance(second, TurnEnd)
    second_ms = len(second.pcm) / BYTES_PER_SECOND * 1000
    assert second.end_ms - second_ms == pytest.approx(first.end_ms, abs=1)
