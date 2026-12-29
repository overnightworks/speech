"""The app hop: a browser socket, an app's route and the real service."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, TypedDict

from fastapi import FastAPI, WebSocket

from speech_client.hearing import (
    CallerTokens,
    HearingBounds,
    HearingOpening,
    HearingSession,
)
from speech_client.realtime_wire import SessionCreated
from speech_client.relay import HOP_FRAME_BYTES
from speech_client.wire import Language
from tests.support.identity_support import valid_tokens
from tests.support.tcp_server_support import serving_asgi, serving_over_tcp
from tests.support.transcription_support import hear_runtime

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from websockets.asyncio.client import ClientConnection

    from tests.support.hear_support import FakeHearing

type RouteBody = Callable[[WebSocket], Awaitable[None]]

DEADLINE_SECONDS = 10
HELD_LIMIT_BYTES = 1024 * 1024


def hearing_bounds(
    service_url: str,
    *,
    deadline_seconds: float = DEADLINE_SECONDS,
    held_limit_bytes: int = HELD_LIMIT_BYTES,
) -> HearingBounds:
    """The bounds of a hearing at the service, with the scenario's usual limits."""
    return HearingBounds(
        service_url,
        deadline_seconds=deadline_seconds,
        held_limit_bytes=held_limit_bytes,
    )


class SessionOptions(TypedDict, total=False):
    """What a test gives `hearing_session` beside the service's address."""

    tokens: CallerTokens | None
    deadline_seconds: float
    held_limit_bytes: int
    traceparent: str | None


def hearing_session(
    service_url: str,
    *,
    tokens: CallerTokens | None = None,
    deadline_seconds: float = DEADLINE_SECONDS,
    held_limit_bytes: int = HELD_LIMIT_BYTES,
    traceparent: str | None = None,
) -> HearingSession:
    """A session at the service for English, with valid tokens unless given."""
    callers = tokens or valid_tokens()

    async def source() -> CallerTokens:
        return callers

    return HearingSession(
        hearing_bounds(
            service_url,
            deadline_seconds=deadline_seconds,
            held_limit_bytes=held_limit_bytes,
        ),
        HearingOpening(source, (Language.EN,)),
        traceparent=traceparent,
    )


async def a_new_session_opens(service_url: str) -> bool:
    """Whether the service takes a session now: its one place is free."""
    async with hearing_session(service_url) as session:
        first = await asyncio.wait_for(anext(session.events()), DEADLINE_SECONDS)
    return isinstance(first, SessionCreated)


async def send_in_hop_frames(browser: ClientConnection, audio: bytes) -> None:
    """Send `audio` in the frames a browser sends."""
    for start in range(0, len(audio), HOP_FRAME_BYTES):
        await browser.send(audio[start : start + HOP_FRAME_BYTES])


@asynccontextmanager
async def app_hop(
    engine: FakeHearing, route_body: Callable[[str], RouteBody]
) -> AsyncGenerator[tuple[str, str]]:
    """Serve the real service hearing with `engine` and an app around `route_body`.

    The app's `/hear` route accepts the browser socket and hands it to
    `route_body(service_url)`. Yields the browser's `ws` URL and the service's URL.
    """
    async with serving_over_tcp(hear_runtime(engine)) as service:
        body = route_body(service.base_url)
        app = FastAPI()

        @app.websocket("/hear")
        async def hear(browser: WebSocket) -> None:
            await browser.accept()
            await body(browser)

        async with serving_asgi(app) as base_url:
            yield f"ws{base_url.removeprefix('http')}/hear", service.base_url
