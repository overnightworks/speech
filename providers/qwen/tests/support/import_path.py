"""Puts a directory of fake packages where the next import finds it first."""

import importlib
import sys
from pathlib import Path

import pytest


def prepend_to_import_path(monkeypatch: pytest.MonkeyPatch, directory: Path) -> None:
    """Search `directory` for imports before anything else, until the test ends."""
    monkeypatch.setattr(sys, "path", [str(directory), *sys.path])
    importlib.invalidate_caches()
