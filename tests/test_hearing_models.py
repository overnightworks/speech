"""The pinned hearing models: found in the cache without the network, or fetched."""

import re
from typing import TYPE_CHECKING

import pytest

from speech_service.hearing_models import (
    HearingModel,
    HearingModelMissingError,
    fetch_model,
    model_directory,
    voiced_floor,
)
from tests.support.transcription_support import write_snapshot

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.mark.parametrize("model", list(HearingModel))
def test_every_catalogue_model_names_a_positive_voiced_floor(
    model: HearingModel,
) -> None:
    assert voiced_floor(model) > 0


@pytest.fixture
def requested_revisions() -> list[str]:
    """The revisions the downloader is asked for; it writes the files of each."""
    return []


@pytest.fixture
def download(requested_revisions: list[str]) -> Callable[..., str]:
    """The downloader: it records each revision and writes the files of it."""

    def download(
        repository: str, *, revision: str, cache_dir: Path, allow_patterns: list[str]
    ) -> str:
        requested_revisions.append(revision)
        return write_snapshot(
            repository,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=allow_patterns,
        )

    return download


@pytest.mark.parametrize("model", list(HearingModel))
def test_a_model_that_was_not_fetched_stops_the_start_naming_the_setting(
    tmp_path: Path, model: HearingModel
) -> None:
    with pytest.raises(HearingModelMissingError, match="SPEECH_HEARING_MODEL"):
        model_directory(model, tmp_path)


@pytest.mark.parametrize("model", list(HearingModel))
def test_a_fetched_model_is_found_where_it_was_fetched(
    tmp_path: Path, download: Callable[..., str], model: HearingModel
) -> None:
    fetched = fetch_model(model, tmp_path, download)

    assert model_directory(model, tmp_path) == fetched
    assert (fetched / "model.bin").is_file()


@pytest.mark.parametrize("model", list(HearingModel))
def test_a_model_is_fetched_at_a_commit_not_a_branch(
    tmp_path: Path,
    download: Callable[..., str],
    requested_revisions: list[str],
    model: HearingModel,
) -> None:
    fetch_model(model, tmp_path, download)

    assert re.fullmatch("[0-9a-f]{40}", requested_revisions[0])
