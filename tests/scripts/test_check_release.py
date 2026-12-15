"""The release check names the version fields that are off, package.json included."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from check_release import (
    REPOSITORY_ROOT,
    HostPin,
    main,
    release_faults,
    release_rows,
)

RELEASE = "3.4.5"
OTHER = "9.9.9"


def _write_project(root: Path, directory: str, name: str, version: str) -> None:
    project = root / directory
    project.mkdir(parents=True, exist_ok=True)
    package = name.replace("-", "_")
    (project / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\n\n'
        f'[tool.hatch.build.targets.wheel]\npackages = ["src/{package}"]\n'
    )


def _write_package(root: Path, directory: str, version: str) -> None:
    package = root / directory
    package.mkdir(parents=True, exist_ok=True)
    (package / "package.json").write_text(json.dumps({"version": version}))


def _write_root(
    root: Path,
    version: str,
    *,
    members: tuple[str, ...] = (),
    sources: tuple[str, ...] = (),
) -> None:
    _write_project(root, ".", "root-service", version)
    declared = (root / "pyproject.toml").read_text()
    declared += f"\n[tool.uv.workspace]\nmembers = {list(members)!r}\n".replace(
        "'", '"'
    )
    declared += "\n[tool.uv.sources]\n"
    declared += "".join(
        f'{path.replace("/", "-")} = {{ path = "{path}", editable = true }}\n'
        for path in sources
    )
    (root / "pyproject.toml").write_text(declared)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    _write_root(
        tmp_path,
        RELEASE,
        members=("libs/client",),
        sources=("libs/contract",),
    )
    _write_project(tmp_path, "libs/client", "the-client", RELEASE)
    _write_project(tmp_path, "libs/contract", "the-contract", RELEASE)
    _write_package(tmp_path, "packages/web", RELEASE)
    return tmp_path


def test_the_distributions_of_this_repository_stand_in_lockstep() -> None:
    assert release_faults(REPOSITORY_ROOT, None) == []


def test_a_wrong_input_fails_the_command_for_this_repository(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([OTHER]) == 1
    assert "pyproject.toml" in capsys.readouterr().out


def test_the_rows_of_this_repository_name_a_package_that_exists() -> None:
    rows = release_rows(REPOSITORY_ROOT)

    assert len(rows) > 1
    for row in rows:
        assert (REPOSITORY_ROOT / row.directory / "src" / row.package).is_dir()


def test_the_rows_print_for_the_workflow(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tree / "libs/client" / "pyproject.toml"
    project.write_text(
        project.read_text().replace(
            "[tool.hatch",
            'dependencies = ["overnightworks-logline>=0.4"]\n\n'
            "[tool.uv.sources]\n"
            'overnightworks-logline = { git = "https://example.test/logline", '
            'tag = "v0.4.0" }\n\n'
            "[tool.hatch",
            1,
        )
    )
    monkeypatch.setattr("check_release.REPOSITORY_ROOT", tree)

    assert main(["--rows"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "root-service|.|root_service",
        (
            "the-client|libs/client|the_client|overnightworks-logline"
            "|https://example.test/logline|v0.4.0"
        ),
        "the-contract|libs/contract|the_contract",
    ]


def test_the_host_pins_of_this_repository_are_its_tag_sources() -> None:
    pinned = 0
    for row in release_rows(REPOSITORY_ROOT):
        pyproject = REPOSITORY_ROOT / row.directory / "pyproject.toml"
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        sources = project.get("tool", {}).get("uv", {}).get("sources", {})
        for pin in row.host_pins:
            assert sources[pin.name]["git"] == pin.git
            assert sources[pin.name]["tag"] == pin.tag
            pinned += 1

    assert pinned


def test_a_tree_in_lockstep_passes_for_its_own_version(tree: Path) -> None:
    assert release_faults(tree, RELEASE) == []
    assert release_faults(tree, None) == []


def test_the_rows_hold_the_root_and_every_declared_project_once(tree: Path) -> None:
    assert {(row.name, row.directory, row.package) for row in release_rows(tree)} == {
        ("root-service", ".", "root_service"),
        ("the-client", "libs/client", "the_client"),
        ("the-contract", "libs/contract", "the_contract"),
    }


def test_a_project_declared_both_ways_is_one_row(tree: Path) -> None:
    _write_root(
        tree,
        RELEASE,
        members=("libs/client",),
        sources=("libs/client", "libs/contract"),
    )

    names = [row.name for row in release_rows(tree)]
    assert sorted(names) == sorted(set(names))
    assert "the-client" in names


@pytest.mark.parametrize(
    ("off", "project_file"),
    [
        (".", "pyproject.toml"),
        ("libs/client", "libs/client/pyproject.toml"),
        ("libs/contract", "libs/contract/pyproject.toml"),
        ("packages/web", "packages/web/package.json"),
    ],
)
def test_a_field_that_is_off_is_named(tree: Path, off: str, project_file: str) -> None:
    if off == ".":
        _write_root(tree, OTHER, members=("libs/client",), sources=("libs/contract",))
    elif off.startswith("packages/"):
        _write_package(tree, off, OTHER)
    else:
        _write_project(tree, off, Path(off).name, OTHER)

    for expected in (None, RELEASE):
        faults = release_faults(tree, expected)
        assert any(fault.startswith(f"{project_file} ") for fault in faults)


def test_a_wrong_input_names_every_field(tree: Path) -> None:
    faults = release_faults(tree, OTHER)

    assert all(
        any(fault.startswith(f"{project} ") for fault in faults)
        for project in (
            "pyproject.toml",
            "libs/client/pyproject.toml",
            "libs/contract/pyproject.toml",
            "packages/web/package.json",
        )
    )


@pytest.mark.parametrize("declaration", ["workspace member", "path source"])
def test_a_further_project_at_another_version_is_named_and_listed(
    tree: Path, declaration: str
) -> None:
    members = (
        ("libs/client", "libs/extra")
        if declaration == "workspace member"
        else ("libs/client",)
    )
    sources = (
        ("libs/contract",)
        if declaration == "workspace member"
        else ("libs/contract", "libs/extra")
    )
    _write_root(tree, RELEASE, members=members, sources=sources)
    _write_project(tree, "libs/extra", "the-extra", OTHER)

    assert any(
        "libs/extra/pyproject.toml" in fault for fault in release_faults(tree, None)
    )
    assert any(
        "libs/extra/pyproject.toml" in fault for fault in release_faults(tree, RELEASE)
    )
    assert "the-extra" in {row.name for row in release_rows(tree)}


def test_a_package_json_without_a_version_fails_loud(tree: Path) -> None:
    (tree / "packages/web/package.json").write_text("{}")

    with pytest.raises(KeyError):
        release_faults(tree, None)


LOGLINE_GIT = "https://example.test/logline"
LOGLINE_TAG = "v0.4.0"
LOGLINE_PIN = HostPin("overnightworks-logline", LOGLINE_GIT, LOGLINE_TAG)
LOGLINE_SOURCE = (
    f'overnightworks-logline = {{ git = "{LOGLINE_GIT}", tag = "{LOGLINE_TAG}",'
    ' group = "dev" }'
)


def _declare_dependencies(
    root: Path, directory: str, dependencies: list[str], sources: list[str]
) -> None:
    pyproject = root / directory / "pyproject.toml"
    text = pyproject.read_text().replace(
        f'version = "{RELEASE}"\n',
        f'version = "{RELEASE}"\ndependencies = {json.dumps(dependencies)}\n',
        1,
    )
    pyproject.write_text(text + "\n[tool.uv.sources]\n" + "\n".join(sources) + "\n")


@pytest.mark.parametrize(
    ("dependencies", "sources", "expected"),
    [
        pytest.param(
            ["overnightworks-logline>=0.4,<0.5", "pydantic>=2"],
            [LOGLINE_SOURCE],
            (LOGLINE_PIN,),
            id="a name-only dependency carries the pin of its Git source",
        ),
        pytest.param(
            ["Overnightworks_Logline>=0.4,<0.5"],
            [
                LOGLINE_SOURCE.replace(
                    "overnightworks-logline", "Overnightworks_Logline"
                )
            ],
            (LOGLINE_PIN,),
            id="the dependency and its source match by normalised name",
        ),
        pytest.param(
            ["overnightworks-logline>=0.4,<0.5", "pydantic>=2"],
            [],
            (),
            id="a name-only dependency without a source stays a registry dependency",
        ),
        pytest.param(
            ["pydantic>=2"],
            [LOGLINE_SOURCE],
            (),
            id="a Git source no runtime dependency names is no host pin",
        ),
        pytest.param(
            [f"overnightworks-logline @ git+{LOGLINE_GIT}@{LOGLINE_TAG}"],
            [LOGLINE_SOURCE],
            (),
            id="a runtime dependency that already carries a URL",
        ),
        pytest.param(
            ["overnightworks-contract>=0.4,<0.5"],
            ['overnightworks-contract = { path = "../contract" }'],
            (),
            id="a source that is not a Git entry",
        ),
    ],
)
def test_a_name_only_dependency_is_pinned_by_its_git_source(
    tree: Path,
    dependencies: list[str],
    sources: list[str],
    expected: tuple[HostPin, ...],
) -> None:
    _declare_dependencies(tree, "libs/client", dependencies, sources)

    pins = {row.name: row.host_pins for row in release_rows(tree)}
    assert pins["the-client"] == expected
    assert pins["the-contract"] == ()
