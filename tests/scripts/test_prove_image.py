"""The image proof's entry point and the files it keeps honest."""

from __future__ import annotations

import json
import re
import runpy
import sys
import tomllib
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

import pytest

import prove_image
from speech_service.catalogue import PACKAGED_CATALOGUE
from tests.support.answer_support import returning

if TYPE_CHECKING:
    from pathlib import Path

INSPECT_IMAGE = prove_image.FIXTURES / "inspect_image.py"
PRIVATE_KEY = b"-----BEGIN PRIVATE KEY-----"


def test_every_job_the_quality_gate_waits_for_is_named_in_its_needs() -> None:
    workflow = (prove_image.REPOSITORY / ".github" / "workflows" / "ci.yml").read_text()
    jobs, _, gate = workflow.partition("\n  quality:\n")
    jobs = jobs.partition("\njobs:\n")[2]
    needs = set(re.findall(r"^      - (\S+)$", gate.split("if:")[0], re.MULTILINE))

    assert needs == set(re.findall(r"^  ([a-z-]+):$", jobs, re.MULTILINE))


def test_every_local_workflow_a_job_calls_exists() -> None:
    workflow = (prove_image.REPOSITORY / ".github" / "workflows" / "ci.yml").read_text()
    called = re.findall(r"^    uses: \$/(\S+\.ya?ml)$", workflow, re.MULTILINE)

    assert called
    assert all((prove_image.REPOSITORY / path).is_file() for path in called)


def test_no_job_but_the_gate_can_end_skipped() -> None:
    workflow = (prove_image.REPOSITORY / ".github" / "workflows" / "ci.yml").read_text()
    jobs = workflow.partition("\njobs:\n")[2]

    assert re.findall(r"^    if: (.+)$", jobs, re.MULTILINE) == ["always()"]


def test_every_mandatory_job_is_named_as_github_lists_its_check() -> None:
    workflow = (prove_image.REPOSITORY / ".github" / "workflows" / "ci.yml").read_text()
    jobs = workflow.partition("\njobs:\n")[2]
    listed = set(re.findall(r'^    name: "?([^"\n]+)"?$', jobs, re.MULTILINE))
    for caller, path in re.findall(
        r'^    name: "?([^"\n]+)"?\n(?:    .+\n)*?    uses: \$/(\S+\.ya?ml)$',
        jobs,
        re.MULTILINE,
    ):
        called = (prove_image.REPOSITORY / path).read_text()
        listed.discard(caller)
        listed.update(
            f"{caller} / {name}"
            for name in re.findall(r"^    name: (.+)$", called, re.MULTILINE)
        )
    config = tomllib.loads(
        (prove_image.REPOSITORY / "quality" / "config.toml").read_text()
    )

    assert set(config["gate"]["mandatory_jobs"]) <= listed


def test_the_build_context_admits_only_files_the_image_copies() -> None:
    admitted = [
        line.removeprefix("!")
        for line in (prove_image.REPOSITORY / ".dockerignore").read_text().splitlines()
        if line.startswith("!")
    ]
    dockerfile = (prove_image.REPOSITORY / "Dockerfile").read_text()
    copied = {
        source
        for line in re.findall(r"^COPY (?!--from)(.+)$", dockerfile, re.MULTILINE)
        for source in line.split()[:-1]
    }

    assert all(
        any(PurePosixPath(path).is_relative_to(source) for source in copied)
        for path in admitted
    )


def dockerignore_lines() -> list[str]:
    lines = (prove_image.REPOSITORY / ".dockerignore").read_text().splitlines()
    return [line for line in lines if line and not line.startswith("#")]


def source_admissions_beyond_python(admissions: list[str]) -> list[str]:
    """The admissions into a `src` tree that take more than Python source."""
    return [
        admission
        for admission in admissions
        if "src" in admission.removeprefix("!").split("/")
        and not admission.endswith(
            ("/*.py", "/py.typed", f"/{PACKAGED_CATALOGUE.name}")
        )
    ]


@pytest.mark.parametrize(
    ("admissions", "beyond"),
    [
        pytest.param(["!src/**/*.py"], [], id="python source"),
        pytest.param(["!packages/client/src/**/py.typed"], [], id="py.typed"),
        pytest.param(
            [f"!src/pkg/{PACKAGED_CATALOGUE.name}"], [], id="the packaged catalogue"
        ),
        pytest.param(["!src/**"], ["!src/**"], id="the whole top tree"),
        pytest.param(["!src"], ["!src"], id="the tree itself"),
        pytest.param(["!pkg/src/**/*.pem"], ["!pkg/src/**/*.pem"], id="a key suffix"),
    ],
)
def test_an_admission_into_a_source_tree_is_refused_unless_it_is_python_source(
    admissions: list[str], beyond: list[str]
) -> None:
    assert source_admissions_beyond_python(admissions) == beyond


def test_the_source_trees_admit_python_source_and_py_typed_and_nothing_else() -> None:
    lines = dockerignore_lines()

    assert any("src" in line.split("/") for line in lines)
    assert not source_admissions_beyond_python(
        [line for line in lines if line.startswith("!")]
    )


def test_a_private_key_in_a_python_file_of_the_packages_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    site_packages = tmp_path / "site-packages"
    package = site_packages / "speech_service"
    package.mkdir(parents=True)
    (package / "leaked.py").write_bytes(b'KEY = """' + PRIVATE_KEY + b'"""')
    (package / "clean.py").write_text("VALUE = 1")
    voices = tmp_path / "voices"
    voices.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sysconfig.get_paths", returning({"purelib": str(site_packages)})
    )
    monkeypatch.setattr(
        sys, "argv", [str(INSPECT_IMAGE), str(voices), str(tmp_path / "hub"), "small"]
    )

    runpy.run_path(str(INSPECT_IMAGE), run_name="__main__")

    report = json.loads(capsys.readouterr().out)
    assert report["package_files_with_private_keys"] == ["speech_service/leaked.py"]
    assert report["package_stray_files"] == []


def test_a_failed_removal_of_the_temporary_files_fails_the_proof_loudly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class StoppedCompose:
        def __init__(self, *_: object) -> None:
            pass

        def run(self, *_: object, **__: object) -> object:
            message = "stopped"
            raise SystemExit(message)

    directory = tmp_path / "proof"
    stuck = directory / "stuck"
    stuck.mkdir(parents=True)
    (stuck / "file").write_text("x")
    stuck.chmod(0o500)
    monkeypatch.setenv(prove_image.PROJECT_ENV, "a-run")
    monkeypatch.setattr(prove_image.tempfile, "mkdtemp", returning(str(directory)))
    monkeypatch.setattr(prove_image, "Compose", StoppedCompose)
    monkeypatch.setattr(
        prove_image,
        "teardown",
        returning(prove_image.Teardown(tail=None, left=[])),
    )
    try:
        with pytest.raises(PermissionError):
            prove_image.prove()
    finally:
        stuck.chmod(0o700)

    assert "PROOF_OK" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("outcome", "stdout_starts", "stderr"),
    [
        pytest.param(
            prove_image.Teardown(tail=None, left=[]), "torn_down", "", id="clean"
        ),
        pytest.param(
            prove_image.Teardown(tail="a log line\nan error", left=[]),
            "a log line\nan error\ntorn_down",
            "",
            id="a failed proof prints its log tail before torn_down",
        ),
        pytest.param(
            prove_image.Teardown(tail=None, left=["compose down failed: busy"]),
            "",
            "teardown left something:\ncompose down failed: busy\n",
            id="a removal that failed is named on stderr",
        ),
    ],
)
def test_the_teardown_prints_its_outcome_in_order(
    capsys: pytest.CaptureFixture[str],
    outcome: prove_image.Teardown,
    stdout_starts: str,
    stderr: str,
) -> None:
    prove_image.print_teardown(outcome, "a-run")

    captured = capsys.readouterr()
    assert captured.out.startswith(stdout_starts)
    assert ("torn_down" in captured.out) is (not stderr)
    assert captured.err == stderr


def test_the_image_built_for_a_run_is_removed_when_the_drive_fails() -> None:
    removed: list[str] = []
    built: list[str] = []

    def refused(*_: object, **__: object) -> int:
        message = "the drive failed"
        raise SystemExit(message)

    with pytest.raises(SystemExit):
        prove_image.build_then_drive(
            [], built.append, removed.append, refused, lambda _: "/bin/probe-run"
        )

    assert built
    assert removed == built


def test_a_host_without_probe_run_refuses_before_building_the_image() -> None:
    built: list[str] = []

    with pytest.raises(SystemExit, match=prove_image.PROBE_RUN):
        prove_image.build_then_drive(
            [], built.append, lambda _: None, lambda *_, **__: 0, lambda _: None
        )

    assert built == []


def test_two_runs_never_share_a_project_name() -> None:
    first = prove_image.new_project()
    second = prove_image.new_project()

    assert first != second


def test_the_wait_for_speaking_alone_retries_a_health_that_is_not_up_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Session:
        def __init__(self) -> None:
            self.answers = [
                prove_image.ProofFailureError("down"),
                {"speaking": {"ready": True}, "hearing": {"ready": False}},
            ]

        def health(self) -> dict[str, dict[str, bool]]:
            answer = self.answers.pop(0)
            if isinstance(answer, prove_image.ProofFailureError):
                raise answer
            return answer

    monkeypatch.setattr(prove_image.time, "sleep", returning(None))
    session = Session()

    prove_image.wait_until_speaking_alone(session)

    assert session.answers == []


def test_a_failed_image_build_ends_the_proof_with_its_message() -> None:
    removed: list[str] = []

    def failing_build(_project: str) -> None:
        message = "docker build failed: no space left"
        raise prove_image.ProofFailureError(message)

    with pytest.raises(SystemExit, match="docker build failed: no space left"):
        prove_image.end_with_failure_message(
            lambda: prove_image.build_then_drive(
                [],
                failing_build,
                removed.append,
                lambda *_, **__: 0,
                lambda _: "/bin/probe-run",
            )
        )

    assert len(removed) == 1


def test_a_health_that_never_shows_speaking_alone_fails_after_the_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Session:
        asked = 0

        def health(self) -> dict[str, dict[str, bool]]:
            self.asked += 1
            return {"speaking": {"ready": True}, "hearing": {"ready": True}}

    monkeypatch.setattr(prove_image.time, "sleep", returning(None))
    session = Session()

    with pytest.raises(SystemExit, match="never showed speaking ready"):
        prove_image.wait_until_speaking_alone(session)

    assert session.asked == prove_image.ANSWER_WAIT_SECONDS


def test_a_public_name_that_does_not_resolve_ends_the_proof_naming_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unresolvable(*_: object, **__: object) -> None:
        raise prove_image.socket.gaierror

    monkeypatch.setattr(prove_image.socket, "getaddrinfo", unresolvable)

    with pytest.raises(SystemExit, match=re.escape(prove_image.PUBLIC_NAME)):
        prove_image.public_addresses()


def test_the_public_addresses_hold_the_host_resolved_address_and_the_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = "203.0.113.7"
    monkeypatch.setattr(
        prove_image.socket,
        "getaddrinfo",
        returning([(prove_image.socket.AF_INET, 1, 6, "", (resolved, 443))]),
    )

    assert prove_image.public_addresses() == (
        f"{resolved}:443",
        f"{prove_image.PUBLIC_NAME}:443",
    )
