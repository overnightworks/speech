"""The hearing proof's wait for the service to finish loading."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from shipped_catalogue import PIPER_VOICES
from speech_client.outcomes import Unreachable
from tests.support.clock_support import FakeClock
from tests.support.hearing_health_support import (
    HEALTH_LOADING,
    HEALTH_NO_HEARING,
    HEALTH_READY,
)
from tests.support.script_support import script_module
from tests.support.tcp_server_support import free_loopback_port

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from proof_minting import Minting
    from speech_client.wire import Health

HEARING = script_module("prove_hearing")
RUNTIME = script_module("proof_runtime")


def wait_loaded_with(health: Health, *, speaks: bool) -> Health:
    clock = FakeClock()
    return HEARING.wait_loaded(
        "http://127.0.0.1:1",
        lambda: None,
        lambda: speaks,
        RUNTIME.HealthReads(lambda *_: health, clock.now, clock.jump),
    )


@pytest.mark.parametrize(
    ("health", "speaks"),
    [(HEALTH_READY, False), (HEALTH_NO_HEARING, True)],
    ids=["hearing ready", "speaking served after a load without hearing"],
)
def test_the_service_has_loaded_when_hearing_is_ready_or_speaking_is_served(
    health: Health, *, speaks: bool
) -> None:
    assert wait_loaded_with(health, speaks=speaks) == health


@pytest.mark.parametrize(
    ("health", "speaks"),
    [(HEALTH_LOADING, True), (HEALTH_NO_HEARING, False)],
    ids=["still loading", "speaking ready but not served"],
)
def test_a_service_that_never_finishes_loading_fails_the_wait(
    health: Health, *, speaks: bool
) -> None:
    with pytest.raises(SystemExit, match="did not finish loading"):
        wait_loaded_with(health, speaks=speaks)


def test_a_load_whose_fresh_health_fails_waits_on() -> None:
    clock = FakeClock()
    answers = iter([HEALTH_READY, Unreachable(), HEALTH_READY, HEALTH_READY])
    reads = RUNTIME.HealthReads(lambda *_: next(answers), clock.now, clock.jump)

    health = HEARING.wait_loaded(
        "http://127.0.0.1:1", lambda: None, lambda: False, reads
    )

    assert (health, clock.now()) == (HEALTH_READY, RUNTIME.HEALTH_POLL_SECONDS)


def test_a_service_nothing_listens_on_does_not_speak(minting: Minting) -> None:
    base_url = f"http://127.0.0.1:{free_loopback_port()}"

    assert not HEARING.speaks(base_url, minting, PIPER_VOICES[0])
