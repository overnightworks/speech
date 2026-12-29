"""The runtime every stage proof shares: start, waits, stop, environment, tools."""

from __future__ import annotations

import functools
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

import proof_runtime
import prove_hearing
import prove_speech
import voice_lines
from shipped_catalogue import ON_DEMAND_VOICES, PIPER_VOICES, first_language
from speech_client.outcomes import Unreachable
from speech_client.wire import Health, VoiceId
from speech_service.config import Settings
from speech_service.hearing_models import HearingModel
from speech_service.onnxruntime_telemetry import ONNXRUNTIME_TELEMETRY_SWITCH
from tests.support.clock_support import FakeClock
from tests.support.poll_support import wait_until
from tests.support.speaking_health_support import health_of

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from contextlib import AbstractContextManager
    from types import ModuleType
    from typing import IO

    from proof_identity import ProofIdentity
    from speech_client.health import HealthOutcome

PIPE_BYTES = 65536
SERVICE_START_SECONDS = 60


@pytest.mark.parametrize(
    ("log", "texts", "leaked"),
    [
        ("INFO started\nINFO text: Hallo Welt", ["Hallo Welt"], ["Hallo Welt"]),
        ("INFO started\nINFO speaking done", ["Hallo Welt", "Die Kamera"], []),
        ("INFO started", ["", "  "], []),
    ],
)
def test_the_log_check_reports_only_the_texts_the_log_holds(
    log: str, texts: list[str], leaked: list[str]
) -> None:
    assert proof_runtime.spoken_in_log(log, texts) == leaked


FLEET_BUDGET_SECONDS = 1830


@pytest.fixture
def restored_terminate_handler() -> Iterator[None]:
    """Put the TERM handler back after a test that lets the proof install its own."""
    previous = signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGTERM, previous)


@pytest.fixture
def terminate_handler() -> Iterator[None]:
    """Install the proof's TERM handler for one test and put the old one back."""
    previous = signal.getsignal(signal.SIGTERM)
    proof_runtime.exit_on_terminate()
    yield
    signal.signal(signal.SIGTERM, previous)


FAKE_PROBE_RUN_STATUS = 5
HEARING_MODEL = next(iter(HearingModel)).value
VOICE = next(iter(VoiceId)).value


def run_returning(
    status: int,
) -> Callable[..., subprocess.CompletedProcess[bytes]]:
    """A fake for the re-exec: the `probe-run` command ends with this status."""

    def run(
        command: list[str],
        env: dict[str, str],
        *,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        assert not check
        del env
        return subprocess.CompletedProcess(command, status)

    return run


def test_a_script_runs_under_the_fleets_probe_run_with_its_own_cap() -> None:
    script = Path("/scripts/other_proof.py")

    command = proof_runtime.fleet_command(["--device", "cpu"], script)

    assert command == [
        proof_runtime.PROBE_RUN,
        "-k",
        str(proof_runtime.KILL_GRACE_SECONDS),
        str(proof_runtime.CAP_SECONDS),
        sys.executable,
        str(script),
        "--device",
        "cpu",
    ]


def test_the_cap_and_kill_grace_fit_the_fleet_budget() -> None:
    assert (
        proof_runtime.CAP_SECONDS + proof_runtime.KILL_GRACE_SECONDS
        <= FLEET_BUDGET_SECONDS
    )


def test_a_run_outside_probe_run_hands_over_to_the_fleet_form() -> None:
    started: list[list[str]] = []
    environments: list[dict[str, str]] = []

    def run(
        command: list[str], env: dict[str, str], *, check: bool
    ) -> subprocess.CompletedProcess[bytes]:
        assert not check
        started.append(command)
        environments.append(env)
        return subprocess.CompletedProcess(command, 0)

    other = Path("/scripts/other_proof.py")

    status = proof_runtime.run_under_probe_run(
        ["--help"],
        run,
        which=lambda _: "/bin/probe-run",
        environment={"X": "1"},
        script=other,
    )

    assert status == 0
    assert started == [proof_runtime.fleet_command(["--help"], other)]
    assert proof_runtime.UNDER_PROBE_RUN_ENV in environments[0]
    assert environments[0]["X"] == "1"


def test_a_missing_probe_run_fails_the_run_naming_it() -> None:
    run = run_returning(0)

    with pytest.raises(SystemExit) as failure:
        proof_runtime.run_under_probe_run(
            [],
            run,
            which=lambda _: None,
            script=Path("/scripts/other_proof.py"),
        )

    assert proof_runtime.PROBE_RUN in str(failure.value)


def test_a_failed_proof_under_probe_run_keeps_its_own_exit_status() -> None:
    status = 3

    assert (
        proof_runtime.run_under_probe_run(
            [],
            run_returning(status),
            which=lambda _: "/bin/probe-run",
            script=Path("/scripts/other_proof.py"),
        )
        == status
    )


def wait_with(
    answers: Iterator[HealthOutcome],
    exit_status: Callable[[], int | None] = lambda: None,
    clock: FakeClock | None = None,
    ready: Callable[[Health], Health | None] | None = None,
) -> Health:
    clock = clock or FakeClock()
    return proof_runtime.wait_for_health(
        "http://127.0.0.1:1",
        exit_status,
        ready or (lambda health: health if health.speaking.ready else None),
        "the wait",
        proof_runtime.HealthReads(lambda _: next(answers), clock.now, clock.jump),
    )


def test_a_wait_returns_the_health_the_decision_ends_with() -> None:
    first, second = health_of(speaking=False), health_of()
    ended_with = health_of(speaking=False)

    health = wait_with(
        iter([first, second]),
        ready=lambda answer: ended_with if answer is second else None,
    )

    assert health is ended_with


def test_the_speaking_wait_ends_with_the_first_health_that_shows_speaking_ready() -> (
    None
):
    answers = iter([health_of(speaking=False), health_of()])
    clock = FakeClock()

    health = proof_runtime.wait_for_speaking_ready(
        "http://127.0.0.1:1",
        lambda: None,
        fetch=lambda _: next(answers),
        clock=clock.now,
        sleep=clock.jump,
    )

    assert health.speaking.ready


def test_a_wait_ends_at_once_with_the_last_health_when_the_server_exited() -> None:
    clock = FakeClock()
    polls = iter([None, None, 1])
    never_ready = health_of(speaking=False)
    answers = iter([never_ready] * 3)

    with pytest.raises(SystemExit, match="exited with status 1") as failure:
        wait_with(answers, lambda: next(polls), clock)

    assert str(never_ready) in str(failure.value)
    assert clock.now() < proof_runtime.READY_TIMEOUT_SECONDS


def test_a_wait_with_slow_health_answers_still_ends_at_its_time_limit() -> None:
    clock = FakeClock()
    slow_seconds = 35.0

    def slow_health() -> HealthOutcome:
        clock.jump(slow_seconds)
        return health_of(speaking=False)

    answers = iter(slow_health, None)

    with pytest.raises(SystemExit, match="the wait within"):
        wait_with(answers, clock=clock)

    assert clock.now() < proof_runtime.READY_TIMEOUT_SECONDS + slow_seconds + 1


@pytest.mark.parametrize(
    ("answer", "reported"),
    [
        pytest.param(
            health_of(),
            ["health speaking_ready=True card_memory_mb=0"],
            id="reports each health it reads",
        ),
        pytest.param(Unreachable(), [], id="reports nothing for an unreachable answer"),
    ],
)
def test_a_reporting_fetch_reports_only_the_health_it_reads(
    answer: HealthOutcome, reported: list[str]
) -> None:
    lines: list[str] = []
    fetch = proof_runtime.reporting_health(lines.append, lambda _: answer)

    assert fetch("http://127.0.0.1:1") is answer
    assert lines == reported


def a_server_whose_log_holds(text: str) -> Callable[..., Mock]:
    """A fake start whose service has logged `text` and exits at once."""

    def start(*_: object, stdout: IO[str], **__: object) -> Mock:
        stdout.write(text)
        stdout.flush()
        return Mock(returncode=0)

    return start


def speech_server_logging(tmp_path: Path, text: str) -> AbstractContextManager[object]:
    return proof_runtime.speech_server(
        {},
        tmp_path,
        wait_ready=lambda _: health_of(),
        report=print,
        start=a_server_whose_log_holds(text),
    )


def test_a_passed_proof_whose_service_log_holds_a_spoken_text_fails(
    tmp_path: Path,
) -> None:
    running = speech_server_logging(tmp_path, proof_runtime.SENTENCE)

    with pytest.raises(SystemExit, match="holds 1 spoken text"), running:
        pass


def raise_the_proofs_own_error() -> None:
    message = "the proof's own error"
    raise RuntimeError(message)


def test_a_failed_proof_reports_a_spoken_text_in_the_log_without_hiding_its_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    running = speech_server_logging(tmp_path, proof_runtime.SENTENCE)

    with pytest.raises(RuntimeError, match="the proof's own error"), running:
        raise_the_proofs_own_error()

    assert "holds 1 spoken text" in capsys.readouterr().out


def test_a_child_that_ignores_term_is_killed_after_the_grace() -> None:
    ignores_term = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        " print('armed', flush=True); time.sleep(600)"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", ignores_term], stdout=subprocess.PIPE, text=True
    )
    assert child.stdout is not None
    try:
        assert child.stdout.readline().strip() == "armed"

        proof_runtime.stop_process(child, grace_seconds=0.2)

        assert child.returncode == -signal.SIGKILL
    finally:
        child.kill()
        child.wait()
        child.stdout.close()


def test_the_default_wait_ends_at_once_when_the_server_exited(tmp_path: Path) -> None:
    def never_waits(_: float) -> None:
        pytest.fail("the wait went on after the server exited")

    server = Mock(stdout=None, returncode=3)
    server.poll.return_value = 3
    running = proof_runtime.speech_server(
        {},
        tmp_path,
        start=lambda *_, **__: server,
        report=print,
        wait_ready=functools.partial(
            proof_runtime.wait_for_speaking_ready,
            "http://127.0.0.1:1",
            fetch=lambda _: health_of(speaking=False),
            sleep=never_waits,
        ),
    )

    with pytest.raises(SystemExit, match="exited with status 3"), running:
        pass


@pytest.mark.usefixtures("terminate_handler")
def test_term_stops_the_speech_server_through_its_teardown(tmp_path: Path) -> None:
    server = Mock(stdout=None, returncode=0)
    running = proof_runtime.speech_server(
        {},
        tmp_path,
        start=lambda *_, **__: server,
        wait_ready=lambda _: health_of(),
        report=print,
    )

    def term_while_running() -> None:
        with running:
            os.kill(os.getpid(), signal.SIGTERM)

    with pytest.raises(SystemExit):
        term_while_running()

    server.terminate.assert_called_once_with()


@pytest.mark.usefixtures("restored_terminate_handler")
def test_term_during_the_proof_under_probe_run_runs_its_teardown() -> None:
    torn_down: list[bool] = []

    def proof_body() -> None:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        finally:
            torn_down.append(True)

    with pytest.raises(SystemExit):
        proof_runtime.prove_under_probe_run(proof_body)

    assert torn_down == [True]


@pytest.mark.usefixtures("restored_terminate_handler")
@pytest.mark.parametrize(
    ("before", "expected"),
    [(None, "1"), ("0", "0")],
    ids=["unset_is_switched_off", "operator_value_stays"],
)
def test_the_proof_body_runs_with_onnxruntime_telemetry_off_unless_named(
    monkeypatch: pytest.MonkeyPatch, before: str | None, expected: str
) -> None:
    if before is None:
        monkeypatch.delenv(ONNXRUNTIME_TELEMETRY_SWITCH, raising=False)
    else:
        monkeypatch.setenv(ONNXRUNTIME_TELEMETRY_SWITCH, before)
    seen: list[str | None] = []

    proof_runtime.prove_under_probe_run(
        lambda: seen.append(os.environ.get(ONNXRUNTIME_TELEMETRY_SWITCH))
    )

    assert seen == [expected]


def test_an_entry_outside_probe_run_exits_with_the_status_of_its_reexec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["proof"])
    monkeypatch.delenv(proof_runtime.UNDER_PROBE_RUN_ENV, raising=False)
    status = 7
    proved: list[bool] = []

    with pytest.raises(SystemExit) as exit_request:
        proof_runtime.enter_proof(
            lambda _: status, lambda _arguments: proved.append(True)
        )

    assert exit_request.value.code == status
    assert proved == []


@pytest.fixture
def fake_probe_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    install_tool: Callable[..., Path],
) -> Path:
    """A `probe-run` first on PATH that records its command line and exits 5."""
    bin_directory = tmp_path / "bin"
    bin_directory.mkdir()
    record = tmp_path / "probe-run-argv"
    script = (
        f'#!/bin/sh\nprintf "%s\\n" "$@" > "{record}"\nexit {FAKE_PROBE_RUN_STATUS}\n'
    )
    install_tool(proof_runtime.PROBE_RUN, script, bin_directory)
    monkeypatch.delenv(proof_runtime.UNDER_PROBE_RUN_ENV, raising=False)
    return record


@pytest.mark.parametrize(
    ("script", "arguments"),
    [
        pytest.param(prove_speech, [], id="prove_speech"),
        pytest.param(
            prove_hearing,
            [
                "--device",
                "cpu",
                "--hearing-model",
                HEARING_MODEL,
                "--record",
                "r.json",
            ],
            id="prove_hearing",
        ),
        pytest.param(
            voice_lines,
            ["--voice", VOICE, "--hearing-model", HEARING_MODEL, "--device", "cpu"],
            id="voice_lines",
        ),
    ],
)
def test_an_entry_outside_probe_run_reexecutes_its_own_script_with_its_arguments(
    fake_probe_run: Path,
    monkeypatch: pytest.MonkeyPatch,
    script: ModuleType,
    arguments: list[str],
) -> None:
    assert script.__file__ is not None
    monkeypatch.setattr(sys, "argv", [script.__file__, *arguments])

    with pytest.raises(SystemExit) as exit_request:
        script.main()

    assert exit_request.value.code == FAKE_PROBE_RUN_STATUS
    command = fake_probe_run.read_text(encoding="utf-8").splitlines()
    assert command[-len(arguments) - 2 :] == [
        sys.executable,
        str(Path(script.__file__).resolve()),
        *arguments,
    ]


@pytest.mark.usefixtures("restored_terminate_handler")
def test_an_entry_inside_probe_run_runs_the_proof_not_the_reexec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["proof"])
    monkeypatch.setenv(proof_runtime.UNDER_PROBE_RUN_ENV, "1")
    proved: list[bool] = []

    proof_runtime.enter_proof(
        Mock(side_effect=AssertionError), lambda _arguments: proved.append(True)
    )

    assert proved == [True]


def test_a_service_ends_when_the_thread_that_started_it_ends() -> None:
    sleeps_until_told = "import time; print('up', flush=True); time.sleep(600)"
    started: list[subprocess.Popen[str]] = []

    def start_and_wait_until_up() -> None:
        child = proof_runtime.start_with_parent_death(
            [sys.executable, "-c", sleeps_until_told],
            stdout=subprocess.PIPE,
            text=True,
        )
        started.append(child)
        assert child.stdout is not None
        child.stdout.readline()

    thread = threading.Thread(target=start_and_wait_until_up)
    thread.start()
    thread.join()
    child = started[0]
    assert child.stdout is not None
    try:
        assert child.wait(timeout=30) == -signal.SIGTERM
    finally:
        child.kill()
        child.wait()
        child.stdout.close()


FAKE_SERVICE = """
import os, sys
for number in range(LINES):
    print("log line", number, "x" * 100, flush=True)
print("last line", flush=True)
with open(os.environ["SERVICE_LOGGED_FILE"], "w") as logged:
    logged.write("done")
import threading
threading.Event().wait()
"""


def test_the_default_start_never_blocks_a_service_that_logs_past_the_pipe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "packages" / "speech_service"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "__main__.py").write_text(
        FAKE_SERVICE.replace("LINES", str(PIPE_BYTES // 100 * 2))
    )
    logged = tmp_path / "logged"
    env = {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(tmp_path / "packages"),
        "SERVICE_LOGGED_FILE": str(logged),
    }

    def wait_until_logged(_exit_status: Callable[[], int | None]) -> Health:
        wait_until(
            lambda: logged.exists() and logged.read_text() == "done",
            within=SERVICE_START_SECONDS,
            waited_for=f"the fake service to write {logged.name} after its last line",
        )
        return health_of()

    with proof_runtime.speech_server(
        env, tmp_path, wait_ready=wait_until_logged, report=print
    ):
        pass

    output = capsys.readouterr().out
    assert "last line" in output
    assert "server_exit" in output


@pytest.mark.parametrize(
    ("health", "detail_in_message"),
    [
        (health_of(speaking=False), True),
        (None, False),
    ],
    ids=["the last health is named", "no health ever answered"],
)
def test_a_wait_that_runs_out_names_the_last_health_it_saw(
    health: Health | None,
    *,
    detail_in_message: bool,
) -> None:
    answer = Unreachable() if health is None else health
    answers = iter(lambda: answer, None)

    with pytest.raises(SystemExit, match="the wait within") as failure:
        wait_with(answers)

    assert ("card_memory_mb" in str(failure.value)) is detail_in_message


def test_a_child_whose_parent_is_not_its_starter_never_runs(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "ran"

    child = proof_runtime.start_with_parent_death(
        [sys.executable, "-c", f"open({str(marker)!r}, 'w')"],
        parent_pid=1,
    )

    assert child.wait(timeout=30) == 1
    assert not marker.exists()


def test_every_piper_voice_has_a_proof_sentence_in_its_language() -> None:
    assert all(
        first_language(voice) in proof_runtime.SENTENCES for voice in PIPER_VOICES
    )


def test_every_piper_voice_has_a_marks_text_in_its_language() -> None:
    assert all(
        first_language(voice) in proof_runtime.MARKED_TEXTS for voice in PIPER_VOICES
    )


@pytest.mark.parametrize(
    "offered",
    [{*PIPER_VOICES}, {*PIPER_VOICES, ON_DEMAND_VOICES[0]}, {ON_DEMAND_VOICES[0]}],
    ids=["the Piper voices", "with the GPU voice", "the GPU voice alone"],
)
def test_the_offer_the_proof_sets_is_the_offer_the_service_reads(
    offered: set[VoiceId], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPEECH_VOICES", proof_runtime.offer_setting(offered))

    assert Settings().voices == offered


def test_prove_points_the_service_at_the_repository_provider_environments(
    monkeypatch: pytest.MonkeyPatch, identity: ProofIdentity
) -> None:
    monkeypatch.delenv("SPEECH_PROVIDER_ROOT", raising=False)

    environment = proof_runtime.speech_environment(8080, PIPER_VOICES, identity)

    provider_root = Path(environment["SPEECH_PROVIDER_ROOT"])
    assert provider_root.is_absolute()
    assert (provider_root / "qwen" / "pyproject.toml").is_file()


@pytest.mark.parametrize(
    "offered",
    [
        frozenset(PIPER_VOICES),
        frozenset({ON_DEMAND_VOICES[0]}),
        frozenset({*PIPER_VOICES, ON_DEMAND_VOICES[0]}),
    ],
    ids=["piper", "gpu", "both"],
)
def test_prove_speaks_the_gpu_voice_the_offer_names_else_piper(
    offered: frozenset[VoiceId],
) -> None:
    on_demand = offered - set(PIPER_VOICES)

    assert proof_runtime.proof_voice(offered) is next(
        iter(on_demand), proof_runtime.PIPER_PROOF_VOICE
    )


def test_prove_keeps_a_provider_root_the_caller_set(
    monkeypatch: pytest.MonkeyPatch, identity: ProofIdentity
) -> None:
    monkeypatch.setenv("SPEECH_PROVIDER_ROOT", "/elsewhere")

    environment = proof_runtime.speech_environment(8080, PIPER_VOICES, identity)

    assert environment["SPEECH_PROVIDER_ROOT"] == "/elsewhere"


@pytest.mark.parametrize(
    ("exported", "started_with"),
    [(None, "false"), ("true", "true")],
    ids=["unset", "exported"],
)
def test_prove_starts_a_hearing_service_with_sounds_off_unless_exported(
    monkeypatch: pytest.MonkeyPatch,
    identity: ProofIdentity,
    exported: str | None,
    started_with: str,
) -> None:
    monkeypatch.delenv("SPEECH_SOUND_EVENTS", raising=False)
    if exported is not None:
        monkeypatch.setenv("SPEECH_SOUND_EVENTS", exported)

    environment = proof_runtime.speech_environment(
        8080, PIPER_VOICES, identity, hearing_model="small"
    )

    assert environment["SPEECH_SOUND_EVENTS"] == started_with


def test_prove_leaves_the_sound_switch_alone_without_a_hearing_model(
    monkeypatch: pytest.MonkeyPatch, identity: ProofIdentity
) -> None:
    monkeypatch.delenv("SPEECH_SOUND_EVENTS", raising=False)

    environment = proof_runtime.speech_environment(8080, PIPER_VOICES, identity)

    assert "SPEECH_SOUND_EVENTS" not in environment


def test_prove_defaults_to_the_card_proof(
    monkeypatch: pytest.MonkeyPatch, identity: ProofIdentity
) -> None:
    for name in ("SPEECH_DEVICE", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)

    environment = proof_runtime.speech_environment(8080, PIPER_VOICES, identity)

    assert environment["SPEECH_DEVICE"] == "cuda"
    assert "CUDA_VISIBLE_DEVICES" not in environment


def test_prove_takes_the_device_and_hides_the_card_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch, identity: ProofIdentity
) -> None:
    monkeypatch.setenv("SPEECH_DEVICE", "cpu")

    environment = proof_runtime.speech_environment(8080, PIPER_VOICES, identity)

    assert environment["SPEECH_DEVICE"] == "cpu"
    assert environment["CUDA_VISIBLE_DEVICES"] == ""


@pytest.mark.parametrize("arguments", [["--help"], ["--measure"], ["extra"]])
def test_prove_exits_before_any_start_on_help_or_an_unknown_argument(
    arguments: list[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        proof_runtime.parse_arguments(arguments)

    assert (exit_info.value.code == 0) == (arguments == ["--help"])


def test_prove_hands_the_service_its_configuration_and_the_proofs_ca(
    identity: ProofIdentity,
) -> None:
    environment = proof_runtime.speech_environment(8080, PIPER_VOICES, identity)

    assert environment["SPEECH_CONFIG_FILE"] == str(identity.configuration_path)
    assert environment["SSL_CERT_FILE"] == str(identity.ca_path)


def test_prove_binds_the_service_to_the_loopback_port_it_picked(
    identity: ProofIdentity,
) -> None:
    port = proof_runtime.free_local_port()

    environment = proof_runtime.speech_environment(port, PIPER_VOICES, identity)

    assert environment["SPEECH_HOST"] == "127.0.0.1"
    assert environment["SPEECH_PORT"] == str(port)


def test_a_tool_runs_with_its_input_environment_and_work_directory(
    tmp_path: Path, install_tool: Callable[..., Path]
) -> None:
    install_tool(
        "echoing-tool", '#!/bin/sh\ncat\necho "|$PROOF_TOOL_SETTING|$(pwd)|$1"\n'
    )
    work = tmp_path / "work"
    work.mkdir()

    completed = proof_runtime.run_tool(
        "echoing-tool",
        "argument",
        stdin="given",
        environment={**os.environ, "PROOF_TOOL_SETTING": "set"},
        work_directory=work,
    )

    assert completed.stdout == f"given|set|{work.resolve()}|argument\n"


def test_a_tool_that_fails_raises_when_it_is_told_to_check(
    install_tool: Callable[..., Path],
) -> None:
    install_tool("failing-tool", "#!/bin/sh\nexit 3\n")

    assert proof_runtime.run_tool("failing-tool").returncode != 0
    with pytest.raises(subprocess.CalledProcessError):
        proof_runtime.run_tool("failing-tool", check=True)
