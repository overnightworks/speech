"""The catalogue is one file: the shipped one loads, others bend names and pins."""

from typing import TYPE_CHECKING

import pytest

from shipped_catalogue import CATALOGUE
from speech_client.wire import VOICES, VoiceId
from speech_service.catalogue import PACKAGED_CATALOGUE, CatalogueError, load_catalogue
from tests.support.catalogue_support import (
    PiperPin,
    piper_table,
    qwen_table,
    write_catalogue,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_the_shipped_catalogue_loads_every_voice_of_the_wire() -> None:
    assert load_catalogue(PACKAGED_CATALOGUE).keys() == set(VoiceId)


def test_the_client_catalogue_and_the_shipped_one_agree_through_the_wire_model() -> (
    None
):
    shipped = {
        voice: (
            entry.engine.wire_model,
            entry.name,
            entry.languages,
            entry.engine.takes_instructions,
        )
        for voice, entry in CATALOGUE.items()
    }
    client = {
        voice: (entry.model, entry.name, entry.languages, entry.takes_instructions)
        for voice, entry in VOICES.items()
    }

    assert shipped == client


@pytest.mark.parametrize(
    ("table", "field"),
    [
        (piper_table(engine="espeak"), "voices.de_DE-thorsten-medium.*engine"),
        (piper_table(pin=PiperPin(model_sha256="xyz")), "pin.model.sha256"),
        (piper_table(pin=PiperPin(metadata_sha256="B" * 64)), "pin.metadata.sha256"),
        (piper_table(pin=PiperPin(revision="main")), "pin.revision"),
        (piper_table(languages="[]"), "languages"),
        (piper_table(languages='["fr"]'), "languages"),
        (piper_table(name=""), "name"),
        (piper_table(voice="not-a-voice"), "voices.not-a-voice.*id"),
        (
            piper_table().replace('engine = "piper"\n', 'engine = "piper"\nid = "x"\n'),
            "voices.de_DE-thorsten-medium.id",
        ),
        (qwen_table().replace('"Ryan"', '"Nobody"', 1), "pin.speaker"),
        (piper_table() + piper_table(), "de_DE-thorsten-medium"),
        ("", "voices"),
        ("voices = 3\n", "voices"),
        ("[voices]\nryan = 3\n", "voices.ryan"),
    ],
)
def test_a_malformed_entry_fails_loud_naming_the_field(
    tmp_path: Path, table: str, field: str
) -> None:
    path = write_catalogue(tmp_path, table)

    with pytest.raises(CatalogueError, match=field):
        load_catalogue(path)


def test_an_unreadable_catalogue_fails_loud_naming_the_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.toml"

    with pytest.raises(CatalogueError, match=r"missing\.toml"):
        load_catalogue(path)


def test_a_catalogue_that_is_not_toml_fails_loud_naming_the_file(
    tmp_path: Path,
) -> None:
    path = write_catalogue(tmp_path, "voices = [")

    with pytest.raises(CatalogueError, match=r"catalogue\.toml"):
        load_catalogue(path)
