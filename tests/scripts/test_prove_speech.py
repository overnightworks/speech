"""The stage proof's own command line and its contract client call."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from shipped_catalogue import PIPER_VOICES
from tests.support.script_support import script_module
from tests.support.speaking_health_support import health_of

if TYPE_CHECKING:
    from proof_identity import ProofIdentity
    from proof_minting import Minting

CLIENT = script_module("contract_client")
PROVE = script_module("prove_speech")
RUNTIME = script_module("proof_runtime")


def test_the_proof_runs_itself_through_probe_run_with_its_own_cap() -> None:
    command = RUNTIME.fleet_command(["--help"], PROVE.THIS_SCRIPT)

    assert command[:4] == [
        RUNTIME.PROBE_RUN,
        "-k",
        str(RUNTIME.KILL_GRACE_SECONDS),
        str(RUNTIME.CAP_SECONDS),
    ]
    assert command[4] == sys.executable
    assert Path(command[5]) == Path(PROVE.__file__)
    assert command[6:] == ["--help"]


def test_a_health_that_does_not_offer_the_voice_ends_the_proof() -> None:
    health = health_of()

    with pytest.raises(SystemExit, match="does not offer"):
        PROVE.require_speaking(health, PIPER_VOICES[0])


def test_the_contract_client_command_passes_the_minting_file_path_and_no_secret(
    minting: Minting, identity: ProofIdentity
) -> None:
    command = PROVE.contract_client_command(
        "http://127.0.0.1:1", PIPER_VOICES[0], identity.minting_path
    )

    assert str(identity.minting_path) in command
    assert all(
        minting.private_key_pem not in part and "eyJ" not in part for part in command
    )
    options = CLIENT.parse_arguments(command[2:])
    assert options.minting_file == identity.minting_path
    assert options.voice == PIPER_VOICES[0]
