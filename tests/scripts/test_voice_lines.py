"""The voice lines command judges by the slowest warm run and prints one JSON."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

import voice_lines
from hearing_figures import LiveTurn
from shipped_catalogue import CATALOGUE, ON_DEMAND_VOICES, PIPER_VOICES, first_language
from speech_client.wire import Language
from tests.support.answer_support import returning
from tests.support.hearing_service_support import service_at
from tests.support.record_support import entry, mapping, sequence
from wav_audio import wav_of

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Iterator
    from pathlib import Path

    import hearing_client
    from speech_client.wire import VoiceId

pytestmark = pytest.mark.integration

RATE = 24000
LOUD = 8000
VOICE = PIPER_VOICES[0]
DEVICE_ARGUMENTS = ["--voice", VOICE, "--hearing-model", "small", "--device", "cpu"]


def wav(seconds: float, *, silent_seconds: float = 0.0) -> bytes:
    count = round(seconds * RATE)
    samples = np.full(count, LOUD, dtype="<i2")
    samples[: round(silent_seconds * RATE)] = 0
    return wav_of(samples.tobytes())


@dataclass
class Speaker:
    """A speak whose first-byte times are given, one per request."""

    firsts: list[float]
    total: float = 1.0
    seconds: float = 2.0
    requests: int = 0
    spoken: list[tuple[str, Language]] = field(
        default_factory=list[tuple[str, Language]]
    )

    def __call__(
        self, text: str, _voice: VoiceId, language: Language
    ) -> tuple[bytes, float, float]:
        """Record the request and answer with its audio, first byte and total."""
        self.requests += 1
        self.spoken.append((text, language))
        return wav(self.seconds, silent_seconds=0.5), self.firsts.pop(0), self.total


def arguments(**changes: object) -> argparse.Namespace:
    given = {
        "voice": VOICE,
        "hearing_model": "small",
        "device": "cpu",
        "language": first_language(VOICE),
        "runs": 3,
        "clip_seconds": 5.0,
        "first_audio_max": None,
        "rtf_max": None,
        "final_max": None,
        "two_halves": False,
        "warmups": 1,
        "route": "file",
        "sessions": 1,
    }
    return argparse.Namespace(**{**given, **changes})


def finals(*seconds: float) -> Callable[[], float]:
    values = iter(seconds)
    return lambda: next(values)


def test_a_line_is_judged_by_the_slowest_warm_run_not_the_median() -> None:
    result = voice_lines.measure(
        arguments(first_audio_max=0.1),
        Speaker([9.0, 0.05, 0.06, 0.3]),
        finals(1, 1, 1, 1),
    ).document

    figure = entry(result, "halves", "single", "first_audio_seconds")
    assert entry(figure, "median") == pytest.approx(0.06)
    assert entry(figure, "max") == pytest.approx(0.3)
    assert entry(result, "lines", "first_audio_seconds", "met") is False
    assert entry(result, "met") is False


def test_the_warm_up_is_not_a_run() -> None:
    result = voice_lines.measure(
        arguments(), Speaker([9.0, 0.1, 0.1, 0.1]), finals(9, 1, 1, 1)
    ).document

    figure = entry(result, "halves", "single", "first_audio_seconds")
    assert entry(figure, "runs") == [0.1, 0.1, 0.1]
    assert entry(result, "halves", "single", "final_seconds", "runs") == [1, 1, 1]


def test_the_real_time_factor_is_total_time_over_audio_time() -> None:
    result = voice_lines.measure(
        arguments(rtf_max=0.6),
        Speaker([0.1] * 4, total=1.0, seconds=2.0),
        finals(1, 1, 1, 1),
    ).document

    single = entry(result, "halves", "single")
    assert entry(single, "real_time_factor", "max") == pytest.approx(0.5)
    assert entry(single, "total_seconds", "max") == pytest.approx(1.0)
    assert entry(single, "audio_seconds", "max") == pytest.approx(2.0)
    assert entry(result, "lines", "real_time_factor") == {"limit": 0.6, "met": True}


def test_the_first_audible_sample_is_reported_after_the_first_byte() -> None:
    result = voice_lines.measure(
        arguments(), Speaker([0.1] * 4), finals(1, 1, 1, 1)
    ).document

    audible = entry(result, "halves", "single", "first_audible_seconds", "median")
    assert audible == pytest.approx(0.1 + 0.5)


def test_a_figure_without_a_threshold_is_reported_and_not_judged() -> None:
    result = voice_lines.measure(
        arguments(final_max=2.0), Speaker([0.1] * 4), finals(5, 1, 1, 1)
    ).document

    assert set(mapping(result, "lines")) == {"final_seconds"}
    assert "first_audio_seconds" in mapping(result, "halves", "single")
    assert entry(result, "met") is True


def test_a_speak_without_an_audible_sample_fails_the_run() -> None:
    def silent(
        _text: str, _voice: VoiceId, _language: Language
    ) -> tuple[bytes, float, float]:
        return wav_of(bytes(4800)), 0.1, 1.0

    parsed = arguments()
    final_source = finals(1, 1, 1, 1)

    with pytest.raises(SystemExit) as raised:
        voice_lines.measure(parsed, silent, final_source)

    assert raised.value.code != 0


def test_the_loaded_half_starts_only_after_the_signal_and_is_the_one_judged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    events: list[str] = []
    firsts = iter([0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5])

    def speak(
        _text: str, _voice: VoiceId, _language: Language
    ) -> tuple[bytes, float, float]:
        events.append("speak")
        return wav(2.0), next(firsts), 1.0

    result = voice_lines.measure(
        arguments(two_halves=True, first_audio_max=0.3),
        speak,
        lambda: 1.0,
        host=voice_lines.HostPorts(wait=lambda: events.append("wait")),
    ).document

    warm_up_and_idle_runs = 1 + 3
    assert events.index("wait") == warm_up_and_idle_runs
    assert voice_lines.HALF_SIGNAL in capsys.readouterr().err
    assert entry(
        result, "halves", "idle", "first_audio_seconds", "max"
    ) == pytest.approx(0.1)
    assert entry(
        result, "halves", "loaded", "first_audio_seconds", "max"
    ) == pytest.approx(0.5)
    assert entry(result, "lines", "first_audio_seconds", "met") is False


def live_turn(stopped: float, completed: float) -> LiveTurn:
    return LiveTurn(5.0, (), (), completed, "text", Language.DE, stopped)


def test_the_warm_ups_are_reported_with_their_figures_and_never_judged() -> None:
    result = voice_lines.measure(
        arguments(warmups=2, first_audio_max=0.2, final_max=2.0),
        Speaker([9.0, 8.0, 0.1, 0.1, 0.1]),
        finals(7, 6, 1, 1, 1),
    ).document

    warmups = sequence(result, "warmups")
    assert [entry(warm, "first_audio_seconds") for warm in warmups] == [9.0, 8.0]
    assert [entry(warm, "final_seconds") for warm in warmups] == [7, 6]
    assert set(mapping(warmups[0], "host")) == {
        "load_start",
        "load_end",
        "cpu_busy_share",
    }
    assert entry(result, "halves", "single", "final_seconds", "runs") == [1, 1, 1]
    assert entry(result, "met") is True


def test_the_live_route_reports_its_own_final_and_names_each_route() -> None:
    result = voice_lines.measure(
        arguments(route="both", runs=2),
        Speaker([0.1] * 3),
        finals(1, 1, 1),
        live=finals(2.5, 2.6, 2.7),
    ).document

    single = entry(result, "halves", "single")
    assert entry(single, "final_seconds", "runs") == [1, 1]
    assert entry(single, "live_final_seconds", "runs") == [2.6, 2.7]
    assert entry(result, "final_routes") == {
        "final_seconds": "file",
        "live_final_seconds": "live",
    }


@pytest.mark.parametrize(
    ("route", "judged_lines", "met"),
    [
        ("file", {"final_seconds"}, True),
        ("live", {"live_final_seconds"}, False),
        ("both", {"final_seconds", "live_final_seconds"}, False),
    ],
)
def test_the_final_limit_judges_each_route_the_run_names(
    route: str, judged_lines: set[str], *, met: bool
) -> None:
    result = voice_lines.measure(
        arguments(route=route, runs=1, final_max=2.0),
        Speaker([0.1] * 2),
        finals(1, 1),
        live=finals(3, 3),
    ).document

    assert set(mapping(result, "lines")) == judged_lines
    assert entry(result, "met") is met


def test_a_run_samples_the_host_before_and_after_with_its_load_and_busy_share() -> None:
    readings = iter(
        [
            voice_lines.HostReading(load=2.0, busy_ticks=100, total_ticks=400),
            voice_lines.HostReading(load=3.0, busy_ticks=160, total_ticks=500),
        ]
    )

    result = voice_lines.measure(
        arguments(runs=1, warmups=0),
        Speaker([0.1]),
        finals(1),
        host=voice_lines.HostPorts(reading=lambda: next(readings)),
    ).document

    host = entry(result, "halves", "single", "host")
    assert entry(host, "load_start", "runs") == [2.0]
    assert entry(host, "load_end", "runs") == [3.0]
    assert entry(host, "cpu_busy_share", "runs") == [pytest.approx(0.6)]


def test_the_host_reading_comes_from_the_proc_files_it_is_pointed_at(
    tmp_path: Path,
) -> None:
    (tmp_path / "loadavg").write_text("1.50 2.00 3.00 1/100 999\n")
    (tmp_path / "stat").write_text(
        "cpu  10 0 20 60 10 0 0 0 0 0\ncpu0 1 1 1 1 1 1 1 1\n"
    )

    reading = voice_lines.host_reading(tmp_path)

    assert reading.load == pytest.approx(1.5)
    assert (reading.busy_ticks, reading.total_ticks) == (30, 100)


def test_two_halves_with_the_live_route_signal_wait_and_judge_only_the_live_final(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pipe: tuple[int, int],
) -> None:
    read, write = pipe
    os.write(write, b"go\n")
    fake = FakeService(Speaker([0.1] * 10))
    parsed = arguments(route="live", two_halves=True, runs=2, warmups=1, final_max=1.5)

    async def live(*_: object) -> LiveTurn:
        return live_turn(stopped=4.0, completed=6.5)

    ports = fake.ports()
    with os.fdopen(read, closefd=False) as stdin, monkeypatch.context() as patched:
        patched.setattr(sys, "stdin", stdin)
        with pytest.raises(SystemExit) as raised:
            voice_lines.prove(parsed, replace(ports, live=live))

    captured = capsys.readouterr()
    assert raised.value.code == voice_lines.MISSED_EXIT
    assert voice_lines.HALF_SIGNAL in captured.err
    result = json.loads(captured.out)
    assert set(mapping(result, "lines")) == {"live_final_seconds"}
    assert entry(result, "halves", "loaded", "live_final_seconds", "runs") == [2.5, 2.5]
    assert "final_seconds" not in mapping(result, "halves", "idle")


@pytest.fixture
def pipe() -> Iterator[tuple[int, int]]:
    read, write = os.pipe()
    yield read, write
    for descriptor in (read, write):
        with contextlib.suppress(OSError):
            os.close(descriptor)


def test_the_wait_for_the_caller_ends_on_its_line(pipe: tuple[int, int]) -> None:
    read, write = pipe
    os.write(write, b"go\n")

    with os.fdopen(read, closefd=False) as stream:
        voice_lines.wait_for_caller(stream, 5.0)


def test_a_silent_caller_ends_the_wait_with_an_exit(pipe: tuple[int, int]) -> None:
    read, _write = pipe

    with os.fdopen(read, closefd=False) as stream, pytest.raises(SystemExit):
        voice_lines.wait_for_caller(stream, 0.05)


def test_a_gone_caller_ends_the_wait_with_an_exit(pipe: tuple[int, int]) -> None:
    read, write = pipe
    os.close(write)

    with os.fdopen(read, closefd=False) as stream, pytest.raises(SystemExit):
        voice_lines.wait_for_caller(stream, 5.0)


def test_only_a_gpu_voice_is_told_to_load_at_start() -> None:
    assert voice_lines.start_settings(ON_DEMAND_VOICES[0])
    assert voice_lines.start_settings(PIPER_VOICES[0]) == {}


@dataclass
class FakeService:
    """The ports `prove` takes; the service prints noise on stdout."""

    speaker: Speaker

    @contextlib.contextmanager
    def service(self, *_: object) -> Generator[hearing_client.Service]:
        """Start noisily and yield the started service."""
        sys.stdout.write("noise from the service\n")
        yield service_at("")

    def speak(
        self,
        _url: str,
        text: str,
        voice: VoiceId,
        _minting: object,
        *,
        language: Language,
    ) -> tuple[bytes, float, float]:
        """Speak through the scripted speaker."""
        return self.speaker(text, voice, language)

    def hear(self, *_: object) -> tuple[float, str]:
        """Hear one second and the word `text`."""
        return 1.0, "text"

    def ports(self) -> voice_lines.ServicePorts:
        """This fake as the ports `prove` takes."""
        return voice_lines.ServicePorts(
            service=self.service,
            speak=self.speak,
            hear=self.hear,
            clip=returning(b""),
        )


@pytest.fixture(autouse=True)
def no_load_at_start(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in (
        voice_lines.LOAD_AT_START_SETTING,
        voice_lines.MAX_SESSIONS_SETTING,
    ):
        monkeypatch.setenv(variable, "")
        monkeypatch.delenv(variable)


def test_the_command_refuses_without_a_device(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        voice_lines.parse_arguments(["--voice", VOICE, "--hearing-model", "small"])

    assert raised.value.code != 0
    assert "--device" in capsys.readouterr().err


@pytest.mark.parametrize(("limit", "exit_status"), [(None, 0), (5.0, 0), (0.01, 3)])
def test_the_command_prints_only_json_and_exits_by_the_lines(
    capsys: pytest.CaptureFixture[str],
    limit: float | None,
    exit_status: int,
) -> None:
    fake = FakeService(Speaker([0.1] * 4))
    parsed = arguments(first_audio_max=limit)
    ports = fake.ports()

    with pytest.raises(SystemExit) as raised:
        voice_lines.prove(parsed, ports)

    assert raised.value.code == exit_status
    assert json.loads(capsys.readouterr().out)["voice"] == VOICE


def missed_lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """The stderr lines that name a missed line; the service's noise is no report."""
    return [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("missed line")
    ]


@pytest.mark.parametrize("limit", [None, 5.0], ids=["no limit", "kept"])
def test_a_command_that_misses_no_line_writes_no_missed_line_report(
    capsys: pytest.CaptureFixture[str], limit: float | None
) -> None:
    fake = FakeService(Speaker([0.1] * 4))

    parsed = arguments(first_audio_max=limit)
    ports = fake.ports()

    with pytest.raises(SystemExit):
        voice_lines.prove(parsed, ports)

    assert missed_lines(capsys) == []


def test_a_missed_line_is_named_on_stderr_with_its_limit_and_measure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeService(Speaker([0.1] * 4))

    parsed = arguments(first_audio_max=0.01)
    ports = fake.ports()

    with pytest.raises(SystemExit) as raised:
        voice_lines.prove(parsed, ports)

    reported = missed_lines(capsys)
    assert raised.value.code == voice_lines.MISSED_EXIT
    assert reported == ["missed line first_audio_seconds: limit 0.01, measured 0.1"]


def test_each_missed_line_of_concurrent_sessions_is_named_on_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeService(Speaker([]))
    turns = scripted_turns("busy", 2.0, 9.0, 9.0)

    def live(*_: object) -> Awaitable[LiveTurn]:
        return turns()

    ports = replace(fake.ports(), live=live)

    parsed = concurrent_arguments(final_max=3.0)

    with pytest.raises(SystemExit) as raised:
        voice_lines.prove(parsed, ports)

    reported = missed_lines(capsys)
    assert raised.value.code == voice_lines.MISSED_EXIT
    assert [line.split(":")[0] for line in reported] == [
        "missed line every_turn_final",
        "missed line live_final_seconds",
    ]
    assert "busy" in reported[0]
    assert reported[1] == "missed line live_final_seconds: limit 3.0, measured 9.0"


def test_a_gone_caller_ends_the_command_before_the_loaded_half(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pipe: tuple[int, int],
) -> None:
    read, write = pipe
    os.close(write)
    fake = FakeService(Speaker([0.1] * 4))
    parsed = arguments(two_halves=True, runs=1)
    ports = fake.ports()

    with os.fdopen(read, closefd=False) as stdin, monkeypatch.context() as patched:
        patched.setattr(sys, "stdin", stdin)
        with pytest.raises(SystemExit) as raised:
            voice_lines.prove(parsed, ports)

    assert raised.value.code != 0
    warm_up_and_idle_run = 1 + 1
    assert fake.speaker.requests == warm_up_and_idle_run
    assert capsys.readouterr().out == ""


def test_the_speak_gets_the_named_language_and_its_sentence_and_the_json_names_it() -> (
    None
):
    speaker = Speaker([0.1] * 4)

    result = voice_lines.measure(
        arguments(language=Language.EN), speaker, lambda: 1.0
    ).document

    assert set(speaker.spoken) == {(voice_lines.SENTENCES[Language.EN], Language.EN)}
    assert entry(result, "language") == Language.EN


def test_the_language_defaults_to_the_first_the_voice_offers() -> None:
    parsed = voice_lines.parse_arguments(DEVICE_ARGUMENTS)

    assert parsed.language == first_language(VOICE)


def test_a_language_the_voice_does_not_offer_is_refused_before_a_service_starts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    offered = CATALOGUE[VOICE].languages
    unoffered = next(language for language in Language if language not in offered)

    with pytest.raises(SystemExit) as raised:
        voice_lines.parse_arguments([*DEVICE_ARGUMENTS, "--language", unoffered])

    assert raised.value.code != 0
    assert all(language in capsys.readouterr().err for language in offered)


@pytest.mark.parametrize(
    "unusable",
    [("--runs", "0"), ("--clip-seconds", "0"), ("--warmups", "-1")],
    ids=["no runs", "no clip", "negative warm-ups"],
)
def test_a_count_or_length_that_cannot_be_measured_is_refused_before_a_service_starts(
    capsys: pytest.CaptureFixture[str], unusable: tuple[str, str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        voice_lines.parse_arguments([*DEVICE_ARGUMENTS, *unusable])

    assert raised.value.code != 0
    assert "must be positive" in capsys.readouterr().err


SESSIONS = 2


def concurrent_arguments(**changes: object) -> argparse.Namespace:
    given = {"route": "live", "sessions": SESSIONS, "warmups": 1, "runs": 2}
    return arguments(**{**given, **changes})


def scripted_turns(*finals_per_turn: float | str) -> Callable[[], Awaitable[LiveTurn]]:
    """Live turns that end after the given seconds.

    A string is a failed session, an integer an exit request.
    """
    values = iter(finals_per_turn)

    async def turn() -> LiveTurn:
        value = next(values)
        if isinstance(value, float):
            return live_turn(1.0, 1.0 + value)
        raise SystemExit(value)

    return turn


def test_concurrent_sessions_report_each_sessions_warm_finals_and_hold_the_line() -> (
    None
):
    result = voice_lines.measure_sessions(
        concurrent_arguments(final_max=3.0), scripted_turns(*[2.0] * 6)
    ).document

    assert (
        entry(result, "sessions")
        == [{"warmups": [2.0], "live_final_seconds": [2.0, 2.0]}] * 2
    )
    assert entry(result, "met") is True


def test_a_turn_that_asks_to_exit_ends_the_command_and_fails_no_session() -> None:
    arguments = concurrent_arguments()
    turn = scripted_turns(2.0, 0)

    with pytest.raises(SystemExit) as raised:
        voice_lines.measure_sessions(arguments, turn)

    assert raised.value.code == 0


def test_a_session_refused_busy_misses_the_line_and_is_named() -> None:
    result = voice_lines.measure_sessions(
        concurrent_arguments(), scripted_turns(2.0, "busy", 2.0, 2.0, 2.0)
    ).document

    line = entry(result, "lines", "every_turn_final")
    assert entry(line, "met") is False
    assert any("busy" in str(failure) for failure in sequence(line, "failures"))
    assert entry(result, "met") is False


FIRST_FINAL = 2.0
LIMIT_SEARCH_STEPS = 10_000


def final_at_the_limit_of(tolerance: float) -> tuple[float, float]:
    """A first final and the next float above first x tolerance that quotient to it.

    The line is judged by the quotient it prints, not by a product: the last final
    exceeds first x tolerance and still prints exactly the tolerance.
    """
    first = FIRST_FINAL
    for _ in range(LIMIT_SEARCH_STEPS):
        last = math.nextafter(first * tolerance, math.inf)
        if last > first * tolerance and last / first == tolerance:
            return first, last
        first = math.nextafter(first, math.inf)
    message = (
        f"no limit pair for the tolerance {tolerance} in {LIMIT_SEARCH_STEPS} floats"
    )
    raise LookupError(message)


GROWTH_TOLERANCE = voice_lines.GROWTH_TOLERANCE
STEADY_GROWTH = (1.0 + GROWTH_TOLERANCE) / 2
BACKLOG_GROWTH = 2 * GROWTH_TOLERANCE
LIMIT_FIRST, LIMIT_LAST = final_at_the_limit_of(GROWTH_TOLERANCE)


def test_a_tolerance_with_no_limit_pair_fails_naming_it() -> None:
    with pytest.raises(LookupError, match=r"tolerance 2\.0"):
        final_at_the_limit_of(2.0)


@pytest.mark.parametrize(
    ("first_final", "last_final", "kept", "growth"),
    [
        (FIRST_FINAL, FIRST_FINAL * STEADY_GROWTH, True, STEADY_GROWTH),
        (FIRST_FINAL, FIRST_FINAL * BACKLOG_GROWTH, False, BACKLOG_GROWTH),
        (0.0, 0.0, True, 0.0),
        (0.0, 1.0, False, math.inf),
        (LIMIT_FIRST, LIMIT_LAST, True, GROWTH_TOLERANCE),
    ],
    ids=["steady", "backlog", "instant", "backlog from instant", "at the limit"],
)
def test_finals_that_grow_from_the_first_warm_turn_to_the_last_are_a_backlog(
    first_final: float, last_final: float, growth: float, *, kept: bool
) -> None:
    measurement = voice_lines.measure_sessions(
        concurrent_arguments(sessions=1),
        scripted_turns(2.0, first_final, last_final),
    )

    assert entry(measurement.document, "lines", "no_backlog", "met") is kept
    assert measurement.lines["no_backlog"].measured == pytest.approx(growth)


def test_the_final_limit_judges_each_sessions_slowest_warm_final() -> None:
    result = voice_lines.measure_sessions(
        concurrent_arguments(final_max=2.5),
        scripted_turns(9.0, 2.0, 2.0, 9.0, 2.0, 3.0),
    ).document

    assert entry(result, "lines", "live_final_seconds", "met") is False


def test_the_service_starts_with_the_session_bound_only_above_one_session() -> None:
    assert voice_lines.start_settings(PIPER_VOICES[0], 4) == {
        voice_lines.MAX_SESSIONS_SETTING: "4"
    }
    assert voice_lines.start_settings(PIPER_VOICES[0]) == {}


def test_the_command_runs_concurrent_sessions_and_exits_by_their_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeService(Speaker([]))

    def live(*_: object) -> Awaitable[LiveTurn]:
        return scripted_turns(*[2.0] * 6)()

    ports = replace(fake.ports(), live=live)
    parsed = concurrent_arguments()

    with pytest.raises(SystemExit) as raised:
        voice_lines.prove(parsed, ports)

    assert raised.value.code == 0
    assert len(sequence(json.loads(capsys.readouterr().out), "sessions")) == SESSIONS


@pytest.mark.parametrize(
    "unusable",
    [
        ("--sessions", "0"),
        ("--sessions", "2"),
        ("--sessions", "2", "--route", "live", "--two-halves"),
    ],
    ids=["no sessions", "sessions without live", "sessions with two halves"],
)
def test_sessions_that_cannot_be_measured_are_refused_before_a_service_starts(
    unusable: tuple[str, ...],
) -> None:
    with pytest.raises(SystemExit) as raised:
        voice_lines.parse_arguments([*DEVICE_ARGUMENTS, *unusable])

    assert raised.value.code != 0
