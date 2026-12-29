"""The caller configuration: what the service trusts, and how it refuses a bad file."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from speech_service.config import Settings, load_caller_config
from tests.support.identity_support import (
    APP,
    ISSUER,
    MINTING,
    caller_config,
    caller_configuration_text,
    callers_over,
    callers_trusting,
    write_caller_configuration,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from pathlib import Path

SENTINEL = "SENTINEL-KEY-SET-CREDENTIAL"
HTTP_ADDRESS = f"http://identity.test/certs?credential={SENTINEL}"
QUIZ_TABLE = f'[apps.{APP}]\nworkload_client = "{MINTING.client_id}"\n'


def test_the_file_is_read_into_the_identity_and_the_apps(tmp_path: Path) -> None:
    """WIRE-113, WIRE-114: the file is read into the identity and the apps."""
    config = load_caller_config(write_caller_configuration(tmp_path))

    assert config.identity.issuer == ISSUER
    assert config.identity.service_group == MINTING.service_group
    assert config.apps[APP].workload_client == MINTING.client_id


@pytest.mark.parametrize(
    ("field", "text"),
    [
        ("surprise", caller_configuration_text(identity="surprise = 1")),
        ("extra", caller_configuration_text(apps=QUIZ_TABLE + "\n[extra]\n")),
        (
            "workload_client",
            caller_configuration_text(
                apps=QUIZ_TABLE
                + f'\n[apps.second]\nworkload_client = "{MINTING.client_id}"\n'
            ),
        ),
        ("apps", caller_configuration_text(apps="")),
        (
            "workload_client",
            caller_configuration_text(apps=f"[apps.{APP}]\nworkload_client = 7\n"),
        ),
        ("leeway_seconds", caller_configuration_text(identity="leeway_seconds = 0")),
        (
            "apps",
            caller_configuration_text(apps='[apps."a/b"]\nworkload_client = "other"\n'),
        ),
        (
            "apps",
            caller_configuration_text(apps='[apps." a"]\nworkload_client = "other"\n'),
        ),
    ],
    ids=[
        "unknown identity key",
        "unknown top-level key",
        "one workload client for two apps",
        "no apps",
        "client id not a string",
        "identity names a leeway",
        "app name of two segments",
        "app name with a space around it",
    ],
)
def test_a_bad_file_fails_naming_the_field_and_not_its_value(
    tmp_path: Path, field: str, text: str
) -> None:
    """WIRE-112, WIRE-113, WIRE-114, WIRE-116: a bad file fails naming the field."""
    path = write_caller_configuration(tmp_path, text)

    with pytest.raises(ValidationError) as failure:
        load_caller_config(path)

    assert field in str(failure.value)
    assert SENTINEL not in str(failure.value)


@pytest.mark.parametrize(
    "malformed",
    [
        "",
        "/",
        "speech-service",
        "/services/",
        "//services",
        "/services//speech",
        "/services/ speech",
        "/services/speech\u0007",
    ],
    ids=[
        "empty",
        "root",
        "no slash",
        "trailing slash",
        "double lead",
        "double mid",
        "space around a segment",
        "control character",
    ],
)
def test_a_service_group_that_is_not_a_group_path_fails_at_startup(
    tmp_path: Path, malformed: str
) -> None:
    """WIRE-112, WIRE-113: a service group that is not a group path fails at startup."""
    text = caller_configuration_text().replace(
        json.dumps(MINTING.service_group), json.dumps(malformed)
    )
    path = write_caller_configuration(tmp_path, text)

    with pytest.raises(ValidationError) as failure:
        load_caller_config(path)

    assert "service_group" in str(failure.value)


def test_a_key_set_address_that_is_not_https_fails_the_start_without_printing_it(
    tmp_path: Path,
) -> None:
    """WIRE-113: a non-https key set address fails the start, unprinted."""
    path = write_caller_configuration(tmp_path, caller_configuration_text(HTTP_ADDRESS))

    with pytest.raises(ValueError, match="jwks_url") as failure:
        callers_trusting(path, MINTING)

    assert SENTINEL not in str(failure.value)


def test_the_key_set_address_stays_out_of_every_repr() -> None:
    """WIRE-113: the key set address stays out of every repr."""
    config = caller_config(jwks_url=HTTP_ADDRESS.replace("http:", "https:"))

    shown = repr(config) + repr(config.identity) + repr(callers_over())

    assert SENTINEL not in shown


def test_the_configuration_file_must_be_absolute() -> None:
    """WIRE-112: the configuration file must be absolute."""
    with pytest.raises(ValidationError):
        Settings.model_validate({"config_file": "relative.toml"})


@pytest.mark.parametrize(
    ("table", "field"),
    [
        (QUIZ_TABLE + 'voices = ["piper"]\n', "voices"),
        (QUIZ_TABLE + "speak = true\n", "speak"),
        (QUIZ_TABLE + "hear = true\n", "hear"),
    ],
    ids=["voices key", "speak flag", "hear flag"],
)
def test_a_bad_app_table_fails_naming_the_key(
    tmp_path: Path, table: str, field: str
) -> None:
    """WIRE-114, WIRE-116: a removed or unknown key in an app table fails naming it."""
    path = write_caller_configuration(tmp_path, caller_configuration_text(apps=table))

    with pytest.raises(ValidationError) as failure:
        load_caller_config(path)

    assert f"apps.{APP}.{field}" in str(failure.value)
