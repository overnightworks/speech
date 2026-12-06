"""Fixtures for the proof scripts' tests: one throwaway identity per test."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from proof_identity import ProofIdentity, proof_identity
from proof_minting import Minting, load_minting

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


@pytest.fixture
def identity(tmp_path: Path) -> Iterator[ProofIdentity]:
    with proof_identity(tmp_path) as running:
        yield running


@pytest.fixture
def minting(identity: ProofIdentity) -> Minting:
    return load_minting(identity.minting_path)


@pytest.fixture
def install_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., Path]:
    """Write an executable shell script and put its directory first on PATH."""

    def install(name: str, script: str, directory: Path | None = None) -> Path:
        directory = directory or tmp_path
        executable = directory / name
        executable.write_text(script, encoding="utf-8")
        executable.chmod(0o755)
        monkeypatch.setenv("PATH", f"{directory}{os.pathsep}{os.environ['PATH']}")
        return executable

    return install
