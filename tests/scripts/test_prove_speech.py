"""The stage proof's voice-offer check and its contract client command."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from shipped_catalogue import PIPER_VOICES
from tests.support.script_support import script_module
from tests.support.speaking_health_support import health_of

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from proof_identity import ProofIdentity
    from proof_minting import Minting

CLIENT = script_module("contract_client")
PROVE = script_module("prove_speech")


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
