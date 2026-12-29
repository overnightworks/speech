"""The hearing proof's `Service` against a runtime served over TCP."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import hearing_client
import proof_runtime
from tests.support.hearing_health_support import HEALTH_READY
from tests.support.identity_support import MINTING, callers_trusting
from tests.support.tcp_server_support import serving_over_tcp

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from proof_identity import ProofIdentity
    from proof_minting import Minting
    from speech_client.wire import Health
    from speech_service.service import Runtime


def service_at(
    base_url: str = "http://127.0.0.1:1",
    minting: Minting = MINTING,
    health: Health = HEALTH_READY,
    ready_seconds: float = 1.5,
) -> hearing_client.Service:
    """The proof's `Service` at `base_url` whose process no test looks at."""
    running = proof_runtime.RunningSpeech(0, health, ready_seconds)
    return hearing_client.Service(base_url, minting, running)


@asynccontextmanager
async def service_of(
    runtime: Runtime, minting: Minting, identity: ProofIdentity
) -> AsyncGenerator[hearing_client.Service]:
    """The proof's `Service` for `runtime`, served to callers trusting `minting`."""
    callers = callers_trusting(identity.configuration_path, minting)
    async with serving_over_tcp(runtime, callers) as server:
        yield service_at(server.base_url, minting)
