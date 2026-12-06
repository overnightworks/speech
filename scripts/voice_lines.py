"""The voice's absolute lines, measured through the service's real entry point.

One service starts with a voice and a hearing model both ready. After
`--warmups` discarded runs (reported, never judged), the command speaks and
hears one request at a time and prints one JSON document on stdout; every other
line goes to stderr. `--route` names the hearing route of the final: the file
route, the live-hearing socket (its final runs from `speech_stopped` to
`transcript.completed`) or both. Each run samples the host's load and CPU busy
share at its start and end. With `--two-halves` it measures an idle half,
writes `HALF_SIGNAL` on stderr, waits for one line on stdin (the caller's own
load has started) and measures a loaded half. Given lines are judged on the
last half by the slowest warm run, each final on the routes named.
`--sessions N` (live route only, not with `--two-halves`) starts the service with
`SPEECH_MAX_HEARING_SESSIONS` set to N and runs N live sessions at once, each
speaking the clip for `--warmups` discarded turns and then `--runs` turns, and
prints each session's warm live finals. The line N holds is that every turn of
every session ends with a final (none is refused `busy`, none fails), that no
session's last final exceeds its first by more than `GROWTH_TOLERANCE` (decoding
keeps up with the audio) and, with `--final-max`, that each session's slowest
final stays within it. The service reports no decode wait on the wire, so the
document carries none. The bench takes no memory option: run the command in a
scope with the memory bound that holds the service and its sessions, for example
`systemd-run --user --scope -p MemoryMax=3G uv run --locked python
scripts/voice_lines.py ...`; a service the bound kills ends the run as a missed line.
Exit 0: every given line met. Exit 3: a line missed; stderr then carries one
`missed line NAME: ...` line for each, with its limit and measured value (the
failures for `every_turn_final`). Exit 1: a run failed.
"""

# ruff: noqa: T201 - the command's stderr carries its one machine-readable signal

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import json
import math
import os
import select
import statistics
import sys
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, TextIO

import numpy as np

import speaking_figures as figures
from hearing_client import hear_file, hear_live
from hearing_figures import LIVE_INPUT_RATE, LiveTurn, final_after_speech_stopped
from proof_runtime import (
    SENTENCES,
    enter_proof,
    run_under_probe_run,
    speak_measured,
)
from prove_hearing import GERMAN_LONG_TURN, german_clip, hearing_service
from shipped_catalogue import CATALOGUE, ON_DEMAND_VOICES, first_language
from speech_client.wire import Language, VoiceId
from speech_service.config import setting_variable
from speech_service.hearing_models import HearingModel
from speech_service.pcm import BYTES_PER_SAMPLE
from wav_audio import pcm_from_wav

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from contextlib import AbstractContextManager

    from hearing_client import Service

HALF_SIGNAL: Final = "VOICE_LINES_IDLE_HALF_MEASURED"
"""The line on stderr that tells the caller to start its load."""
CALLER_WAIT_SECONDS: Final = 900.0
"""How long the command waits for the caller's line before it ends its service."""
MISSED_EXIT: Final = 3
GROWTH_TOLERANCE: Final = 1.25
"""The factor a session's last final may exceed its first by; more is a backlog."""
AUDIBLE_SAMPLE: Final = 1000
LOAD_AT_START_SETTING: Final = setting_variable("load_gpu_voices_at_start")
MAX_SESSIONS_SETTING: Final = setting_variable("max_hearing_sessions")
FIGURES: Final = (
    "first_audio_seconds",
    "first_audible_seconds",
    "real_time_factor",
    "total_seconds",
    "audio_seconds",
    "final_seconds",
    "live_final_seconds",
)
HOST_FIGURES: Final = ("load_start", "load_end", "cpu_busy_share")
PROC: Final = Path("/proc")
FINAL_ROUTES: Final = {"final_seconds": "file", "live_final_seconds": "live"}

type Speak = Callable[[str, VoiceId, Language], tuple[bytes, float, float]]
type Hear = Callable[[], float]


class Route(StrEnum):
    """The hearing routes whose final a run measures."""

    FILE = "file"
    LIVE = "live"
    BOTH = "both"


@dataclass(frozen=True)
class HostReading:
    """The host at one instant: its 1-minute load and its CPU ticks."""

    load: float
    busy_ticks: int
    total_ticks: int


@dataclass(frozen=True)
class HostSample:
    """The host over one run: its load at both ends and the CPU share it was busy."""

    load_start: float
    load_end: float
    cpu_busy_share: float

    def document(self) -> dict[str, object]:
        """The host sample as the command prints it."""
        return asdict(self)


@dataclass(frozen=True)
class Run:
    """The figures of one run; a final is `None` on a route the run did not take."""

    first_audio_seconds: float
    first_audible_seconds: float
    real_time_factor: float
    total_seconds: float
    audio_seconds: float
    final_seconds: float | None
    live_final_seconds: float | None
    host: HostSample

    def document(self) -> dict[str, object]:
        """The run as the command prints it."""
        return {**asdict(self), "host": self.host.document()}


@dataclass(frozen=True)
class Figure:
    """One figure over a half's runs."""

    median: float
    max: float
    runs: list[float]

    def document(self) -> dict[str, object]:
        """The figure as the command prints it."""
        return asdict(self)


@dataclass(frozen=True)
class Summary:
    """A half's figures and its host figures."""

    figures: dict[str, Figure]
    host: dict[str, Figure]


def host_reading(proc: Path = PROC) -> HostReading:
    """The load and CPU ticks from `proc`'s `loadavg` and `stat`."""
    load = float((proc / "loadavg").read_text().split()[0])
    cpu = [
        int(ticks) for ticks in (proc / "stat").read_text().splitlines()[0].split()[1:9]
    ]
    idle = cpu[3] + cpu[4]
    return HostReading(load, sum(cpu) - idle, sum(cpu))


def host_sample(start: HostReading, end: HostReading) -> HostSample:
    """The host's load at both readings and the busy share of the ticks between."""
    ticks = end.total_ticks - start.total_ticks
    busy = (end.busy_ticks - start.busy_ticks) / ticks if ticks else 0.0
    return HostSample(start.load, end.load, busy)


def first_audible_seconds(spoken: figures.Spoken) -> float:
    """The first byte's time plus the audio position of the first audible sample."""
    _rate, pcm = pcm_from_wav(spoken.wav)
    audible = np.flatnonzero(np.abs(np.frombuffer(pcm, "<i2")) > AUDIBLE_SAMPLE)
    if not len(audible):
        message = "the speak held no audible sample"
        raise SystemExit(message)
    return spoken.first_audio_seconds + audible[0] / spoken.rate


def measure_run(
    speak: Callable[[], tuple[bytes, float, float]],
    host: Callable[[], HostReading],
    file: Hear | None,
    live: Hear | None,
) -> Run:
    """Speak, then hear on each route given, one request at a time."""
    started = host()
    spoken = figures.spoken_of(speak())
    file_final = file() if file else None
    live_final = live() if live else None
    return Run(
        spoken.first_audio_seconds,
        first_audible_seconds(spoken),
        spoken.real_time_factor,
        spoken.total_seconds,
        spoken.audio_seconds,
        file_final,
        live_final,
        host_sample(started, host()),
    )


def figure_of(values: Sequence[float]) -> Figure:
    """Median, maximum and every value."""
    return Figure(statistics.median(values), max(values), list(values))


def summarised(runs: Sequence[Run]) -> Summary:
    """Median, maximum and every value of each figure the runs took."""
    result: dict[str, Figure] = {}
    for name in FIGURES:
        values = [getattr(run, name) for run in runs]
        if None not in values:
            result[name] = figure_of(values)
    host = {
        name: figure_of([getattr(run.host, name) for run in runs])
        for name in HOST_FIGURES
    }
    return Summary(result, host)


@dataclass(frozen=True)
class Line:
    """One judged line: its limit, what was measured, and the failures it names."""

    met: bool
    limit: float | None = None
    measured: float | None = None
    failures: list[str] | None = None

    def as_json(self) -> dict[str, object]:
        """The line as the document prints it; the measured value stays on stderr."""
        printed: dict[str, object] = {}
        if self.limit is not None:
            printed["limit"] = self.limit
        printed["met"] = self.met
        if self.failures is not None:
            printed["failures"] = self.failures
        return printed

    def missed_report(self, name: str) -> str:
        """The stderr line that names this missed line, its limit and its measure."""
        if self.failures:
            return f"missed line {name}: {'; '.join(self.failures)}"
        return f"missed line {name}: limit {self.limit}, measured {self.measured}"


def limit_line(limit: float, slowest: float) -> Line:
    """A limit with whether the slowest run kept it."""
    return Line(met=slowest <= limit, limit=limit, measured=slowest)


def all_met(lines: Mapping[str, Line]) -> bool:
    """Whether every judged line is met."""
    return all(line.met for line in lines.values())


def lines_document(lines: Mapping[str, Line]) -> dict[str, dict[str, object]]:
    """The lines as the JSON document prints them."""
    return {name: line.as_json() for name, line in lines.items()}


def missed_reports(lines: Mapping[str, Line]) -> list[str]:
    """One stderr line for each missed line."""
    return [line.missed_report(name) for name, line in lines.items() if not line.met]


def judged(
    half: Mapping[str, Figure], limits: Mapping[str, float | None]
) -> dict[str, Line]:
    """Each given limit with whether the half's slowest run kept it."""
    return {
        name: limit_line(limit, half[name].max)
        for name, limit in limits.items()
        if limit is not None
    }


def wait_for_caller(stream: TextIO, seconds: float) -> None:
    """Wait for one line on `stream`; a silent or gone caller ends the command."""
    ready, _, _ = select.select([stream], [], [], seconds)
    if not ready or not stream.readline():
        message = "the caller sent no line to start the loaded half"
        raise SystemExit(message)


def start_settings(voice: VoiceId, sessions: int = 1) -> dict[str, str]:
    """What the service needs to load `voice` and carry `sessions` live sessions."""
    settings = {LOAD_AT_START_SETTING: "1"} if voice in ON_DEMAND_VOICES else {}
    if sessions > 1:
        settings[MAX_SESSIONS_SETTING] = str(sessions)
    return settings


def clip_of(service: Service, seconds: float) -> bytes:
    """German speech of exactly `seconds`, made through the service."""
    needed = round(seconds * LIVE_INPUT_RATE) * BYTES_PER_SAMPLE
    pcm = b""
    while len(pcm) < needed:
        pcm += german_clip(service, GERMAN_LONG_TURN)
    return pcm[:needed]


def live_final(live_turn: Callable[[], LiveTurn]) -> Hear:
    """The live final of each call: `speech_stopped` to `transcript.completed`."""
    return lambda: final_after_speech_stopped(live_turn())


@dataclass(frozen=True)
class Measurement:
    """The command's JSON document with the lines it was judged by."""

    document: dict[str, object]
    lines: Mapping[str, Line]


def document(
    arguments: argparse.Namespace,
    warmups: list[Run],
    halves: dict[str, Summary],
    lines: Mapping[str, Line],
) -> Measurement:
    """The command's JSON document for the measured runs and their judged lines."""
    last = list(halves.values())[-1].figures
    printed: dict[str, object] = {
        "voice": arguments.voice,
        "hearing_model": arguments.hearing_model,
        "device": arguments.device,
        "language": arguments.language,
        "runs": arguments.runs,
        "warmups": [run.document() for run in warmups],
        "route": arguments.route,
        "final_routes": {
            name: FINAL_ROUTES[name] for name in FINAL_ROUTES if name in last
        },
        "clip_seconds": arguments.clip_seconds,
        "halves": {
            half: {
                **{name: figure.document() for name, figure in summary.figures.items()},
                "host": {
                    name: figure.document() for name, figure in summary.host.items()
                },
            }
            for half, summary in halves.items()
        },
        "lines": lines_document(lines),
        "met": all_met(lines),
    }
    return Measurement(printed, lines)


@dataclass(frozen=True)
class SessionTurns:
    """One session's turns: its warm-up finals, its measured finals, why it stopped."""

    warmups: list[float]
    finals: list[float]
    failure: str | None


class SessionFailedError(Exception):
    """One concurrent session's turn failed; the other sessions go on."""


async def session_final(live_turn: Callable[[], Awaitable[LiveTurn]]) -> float:
    """The next turn's final; a turn that fails with a message fails only its session.

    A turn that asks the command to exit, with a status and no message, still does.
    """
    try:
        return final_after_speech_stopped(await live_turn())
    except SystemExit as failed:
        if not isinstance(failed.code, str):
            raise
        raise SessionFailedError(failed.code) from failed


async def session_turns(
    live_turn: Callable[[], Awaitable[LiveTurn]], warmups: int, runs: int
) -> SessionTurns:
    """Take `warmups` and then `runs` live turns; a failed turn ends the session."""
    finals: list[float] = []
    failure = None
    try:
        for _ in range(warmups + runs):
            finals += [await session_final(live_turn)]
    except SessionFailedError as failed:
        failure = str(failed)
    return SessionTurns(finals[:warmups], finals[warmups:], failure)


def growth(finals: Sequence[float]) -> float:
    """How many times a session's last final exceeds its first."""
    if finals[0] > 0:
        return finals[-1] / finals[0]
    return math.inf if finals[-1] > 0 else 0.0


def concurrent_lines(
    sessions: Sequence[SessionTurns], runs: int, final_max: float | None
) -> dict[str, Line]:
    """The lines N concurrent sessions hold: every final, no backlog, the limit."""
    failures = [
        f"session {index}: {session.failure}"
        for index, session in enumerate(sessions)
        if session.failure is not None
    ]
    lines = {"every_turn_final": Line(met=not failures, failures=failures)}
    complete = [session.finals for session in sessions if len(session.finals) == runs]
    worst_growth = max((growth(finals) for finals in complete), default=0.0)
    lines["no_backlog"] = Line(
        met=worst_growth <= GROWTH_TOLERANCE,
        limit=GROWTH_TOLERANCE,
        measured=worst_growth,
    )
    if final_max is not None:
        lines["live_final_seconds"] = limit_line(
            final_max, max((max(finals) for finals in complete), default=0.0)
        )
    return lines


def measure_sessions(
    arguments: argparse.Namespace, live_turn: Callable[[], Awaitable[LiveTurn]]
) -> Measurement:
    """The JSON document of `arguments.sessions` live sessions run at once."""

    async def together() -> list[SessionTurns]:
        return await asyncio.gather(
            *(
                session_turns(live_turn, arguments.warmups, arguments.runs)
                for _ in range(arguments.sessions)
            )
        )

    sessions = asyncio.run(together())
    lines = concurrent_lines(sessions, arguments.runs, arguments.final_max)
    printed: dict[str, object] = {
        "voice": arguments.voice,
        "hearing_model": arguments.hearing_model,
        "device": arguments.device,
        "route": arguments.route,
        "sessions": [
            {"warmups": session.warmups, "live_final_seconds": session.finals}
            for session in sessions
        ],
        "runs": arguments.runs,
        "warmups": arguments.warmups,
        "clip_seconds": arguments.clip_seconds,
        "lines": lines_document(lines),
        "met": all_met(lines),
    }
    return Measurement(printed, lines)


@dataclass(frozen=True)
class HostPorts:
    """What `measure` asks of its surroundings: the caller's go and the host's load."""

    wait: Callable[[], None] = lambda: wait_for_caller(sys.stdin, CALLER_WAIT_SECONDS)
    reading: Callable[[], HostReading] = host_reading


@dataclass(frozen=True)
class ServicePorts:
    """The boundaries `prove` crosses, each one a test replaces."""

    service: Callable[..., AbstractContextManager[Service]] = hearing_service
    speak: Callable[..., tuple[bytes, float, float]] = speak_measured
    hear: Callable[[Service, Language, bytes], tuple[float, str]] = hear_file
    clip: Callable[[Service, float], bytes] = clip_of
    live: Callable[[Service, tuple[Language, ...], bytes], Awaitable[LiveTurn]] = (
        hear_live
    )


def measure(
    arguments: argparse.Namespace,
    speak: Speak,
    hear: Hear,
    *,
    live: Hear | None = None,
    host: HostPorts | None = None,
) -> Measurement:
    """The command's JSON document for a started service's `speak` and `hear`.

    `hear` is the file route's final, `live` the live route's.
    """
    ports = host or HostPorts()
    voice = arguments.voice
    file = hear if arguments.route in {Route.FILE, Route.BOTH} else None
    live_route = live if arguments.route in {Route.LIVE, Route.BOTH} else None

    language = arguments.language

    def speak_it() -> tuple[bytes, float, float]:
        return speak(SENTENCES[language], voice, language)

    def take(count: int) -> list[Run]:
        return [
            measure_run(speak_it, ports.reading, file, live_route) for _ in range(count)
        ]

    warmups = take(arguments.warmups)
    halves: dict[str, Summary] = {}
    if arguments.two_halves:
        halves["idle"] = summarised(take(arguments.runs))
        print(HALF_SIGNAL, file=sys.stderr, flush=True)
        ports.wait()
        halves["loaded"] = summarised(take(arguments.runs))
    else:
        halves["single"] = summarised(take(arguments.runs))
    last = list(halves.values())[-1].figures
    lines = judged(
        last,
        {
            "first_audio_seconds": arguments.first_audio_max,
            "real_time_factor": arguments.rtf_max,
            **{name: arguments.final_max for name in FINAL_ROUTES if name in last},
        },
    )
    return document(arguments, warmups, halves, lines)


def parse_arguments(arguments: list[str]) -> argparse.Namespace:
    """Read the command line before anything starts."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--voice", type=VoiceId, choices=list(VoiceId), required=True)
    parser.add_argument(
        "--hearing-model", type=HearingModel, choices=list(HearingModel), required=True
    )
    parser.add_argument("--language", type=Language, choices=list(Language))
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--clip-seconds", type=float, default=12.5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--route", type=Route, choices=list(Route), default=Route.FILE)
    for name in ("first-audio-max", "rtf-max", "final-max"):
        parser.add_argument(f"--{name}", type=float, help="the line, in its unit")
    parser.add_argument("--two-halves", action="store_true")
    parser.add_argument("--sessions", type=int, default=1)
    parsed = parser.parse_args(arguments)
    offered = CATALOGUE[parsed.voice].languages
    parsed.language = parsed.language or first_language(parsed.voice)
    if parsed.language not in offered:
        parser.error(
            f"{parsed.voice} does not offer {parsed.language}; "
            f"it offers {', '.join(offered)}"
        )
    if parsed.runs < 1 or parsed.clip_seconds <= 0 or parsed.warmups < 0:
        parser.error(
            "--runs and --clip-seconds must be positive, --warmups not negative"
        )
    if parsed.sessions < 1:
        parser.error("--sessions must be positive")
    if parsed.sessions > 1 and (parsed.route != Route.LIVE or parsed.two_halves):
        parser.error("--sessions above 1 needs --route live and no --two-halves")
    return parsed


def measured(
    arguments: argparse.Namespace, ports: ServicePorts, started: Service, clip: bytes
) -> Measurement:
    """The document of one live bench through a started service, or of N at once."""
    live_turn = functools.partial(ports.live, started, (Language.DE,), clip)
    if arguments.sessions > 1:
        return measure_sessions(arguments, live_turn)
    return measure(
        arguments,
        lambda text, voice, language: ports.speak(
            started.base_url, text, voice, started.minting, language=language
        ),
        lambda: ports.hear(started, Language.DE, clip)[0],
        live=live_final(lambda: asyncio.run(live_turn())),
    )


def prove(arguments: argparse.Namespace, ports: ServicePorts | None = None) -> None:
    """Start the service, measure, print the document and exit with its verdict."""
    ports = ports or ServicePorts()
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        os.environ.update(start_settings(arguments.voice, arguments.sessions))
        with ports.service(
            arguments.device, arguments.hearing_model, arguments.voice
        ) as started:
            spoken_clip = ports.clip(started, arguments.clip_seconds)
            result = measured(arguments, ports, started, spoken_clip)
    json.dump(result.document, output)
    output.write("\n")
    for report in missed_reports(result.lines):
        print(report, file=sys.stderr)
    raise SystemExit(0 if result.document["met"] else MISSED_EXIT)


def main() -> None:
    """Run the command under `probe-run` unless the caller is already inside it."""
    enter_proof(
        functools.partial(run_under_probe_run, script=Path(__file__)),
        prove,
        parse_arguments,
    )


if __name__ == "__main__":
    main()
