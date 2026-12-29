"""The proof's throwaway identity mints tokens the service's check can admit."""

from __future__ import annotations

import json
import socket
import ssl
import stat
import time
import tomllib
import urllib.error
import urllib.parse
from typing import TYPE_CHECKING

import jwt
import pytest

from proof_identity import fetch_https, proof_identity
from proof_minting import mint_pair
from tests.support.record_support import sequence

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from pathlib import Path

    from proof_identity import ProofIdentity
    from proof_minting import Minting

PEM_PRIVATE_KEY_HEADER = "-----BEGIN"
REQUIRED_WORKLOAD = ["iss", "aud", "azp", "client_id", "sub", "iat", "exp"]
REQUIRED_PERSON = ["iss", "aud", "azp", "sub", "iat", "exp"]
PAST_EXPIRY_SECONDS = 301
OWNER_ONLY = stat.S_IRUSR | stat.S_IWUSR


def _fetch_key_set(identity: ProofIdentity, context: ssl.SSLContext) -> jwt.PyJWK:
    (key,) = json.loads(fetch_https(identity.jwks_url, context))["keys"]
    return jwt.PyJWK.from_dict(key)


def _verify(
    token: str, key: jwt.PyJWK, minting: Minting, required: list[str]
) -> dict[str, object]:
    return jwt.decode(
        token,
        key,
        algorithms=["RS256"],
        audience=minting.audience,
        issuer=minting.issuer,
        options={"require": required},
    )


def _trusting_only(identity: ProofIdentity) -> ssl.SSLContext:
    return ssl.create_default_context(cafile=str(identity.ca_path))


@pytest.mark.parametrize("url", ["file:///etc/hostname", "http://localhost/key-set"])
def test_fetch_https_refuses_a_scheme_that_is_not_https(url: str) -> None:
    with pytest.raises(urllib.error.URLError, match="unknown url type"):
        fetch_https(url, ssl.create_default_context())


def test_a_minted_pair_verifies_against_the_key_set_served_over_trusted_https(
    identity: ProofIdentity, minting: Minting
) -> None:
    key = _fetch_key_set(identity, _trusting_only(identity))
    pair = mint_pair(minting)

    workload = _verify(pair.workload_token, key, minting, REQUIRED_WORKLOAD)
    person = _verify(pair.person_token, key, minting, REQUIRED_PERSON)

    assert workload["sub"] != person["sub"]
    assert workload["azp"] == person["azp"] == workload["client_id"]
    assert minting.workload_role in sequence(workload, "realm_access", "roles")
    assert {minting.app_group, minting.service_group} <= set(
        sequence(person, minting.group_claim)
    )


def test_a_pair_minted_later_is_valid_when_the_one_minted_before_has_expired(
    identity: ProofIdentity, minting: Minting
) -> None:
    key = _fetch_key_set(identity, _trusting_only(identity))
    now = int(time.time())
    earlier = mint_pair(minting, clock=lambda: now - PAST_EXPIRY_SECONDS)
    later = mint_pair(minting, clock=lambda: now)

    _verify(later.workload_token, key, minting, REQUIRED_WORKLOAD)
    _verify(later.person_token, key, minting, REQUIRED_PERSON)
    for expired in (earlier.workload_token, earlier.person_token):
        with pytest.raises(jwt.ExpiredSignatureError):
            _verify(expired, key, minting, ["exp"])


def test_the_key_set_fetch_fails_on_the_certificate_without_the_proofs_ca(
    identity: ProofIdentity, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    context = ssl.create_default_context()

    with pytest.raises(urllib.error.URLError) as failure:
        _fetch_key_set(identity, context)

    assert isinstance(failure.value.reason, ssl.SSLCertVerificationError)


def test_a_client_withholding_the_tls_handshake_does_not_block_the_key_set(
    identity: ProofIdentity,
) -> None:
    address = urllib.parse.urlsplit(identity.jwks_url)
    with socket.create_connection((address.hostname, address.port)):
        key = _fetch_key_set(identity, _trusting_only(identity))

    assert key.key_id


def test_the_identity_directory_and_every_file_in_it_are_private(
    identity: ProofIdentity,
) -> None:
    directory = identity.configuration_path.parent
    files = list(directory.iterdir())

    assert stat.S_IMODE(directory.stat().st_mode) == stat.S_IRWXU
    assert {identity.configuration_path, identity.minting_path, identity.ca_path} <= {
        *files
    }
    assert all(stat.S_IMODE(path.stat().st_mode) == OWNER_ONLY for path in files)


def test_the_service_configuration_holds_the_proof_app_and_no_key_material(
    identity: ProofIdentity, minting: Minting
) -> None:
    text = identity.configuration_path.read_text()
    configuration = tomllib.loads(text)

    assert PEM_PRIVATE_KEY_HEADER not in text
    assert minting.private_key_pem not in text
    assert configuration["identity"] == {
        "issuer": minting.issuer,
        "jwks_url": identity.jwks_url,
        "audience": minting.audience,
        "workload_role": minting.workload_role,
        "group_claim": minting.group_claim,
        "service_group": minting.service_group,
    }
    assert configuration["apps"] == {"proof": {"workload_client": minting.client_id}}


def test_leaving_the_context_stops_the_key_server(tmp_path: Path) -> None:
    with proof_identity(tmp_path) as identity:
        port = int(identity.jwks_url.split(":")[-1].split("/")[0])

    with (
        pytest.raises(ConnectionRefusedError),
        socket.create_connection(("127.0.0.1", port), timeout=5),
    ):
        pass
