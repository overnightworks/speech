"""The health fetch against a raw listener: each outcome the wire allows."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from packages.client.tests.support.elapsed_support import well_before
from speech_client._transport import Origin, base_origin
from speech_client.health import UnexpectedStatus, fetch_health
from speech_client.outcomes import (
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Unreachable,
)
from speech_client.wire import (
    AUTHORIZATION_HEADER,
    HEALTH_PATH,
    WORKLOAD_TOKEN_HEADER,
    Health,
    Language,
    SpeakingModel,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    import socket

    from speech_client.health import HealthOutcome
    from support.listener_support import RawListener

DEADLINE_SECONDS = 0.5
# How long a stalling server holds the call: the long wait a deadline must cut short.
HOLD_SECONDS = 30.0
GENEROUS_DEADLINE_SECONDS = 30.0
CAP_BYTES = 64 * 1024
# `GET /health` of image v2026.11.14.6 over fake engines, for one Piper voice.
RELEASED_HEALTH = (
    Path(__file__).parent
    / "fixtures"
    / "released_answers"
    / "v2026.11.14.6"
    / "health.json"
)

_HEALTH = {
    "speaking": {
        "ready": True,
        "voices": {
            "voice-id-unknown-to-this-client": {
                "model": SpeakingModel.PIPER.value,
                "name": "A name",
                "languages": [Language.DE.value],
                "takes_instructions": False,
                "gives_marks": {"words": False, "sounds": False},
                "ready": True,
                "sample_rate": 22050,
            }
        },
    },
    "hearing": {"model": "whisper", "ready": False},
    "card_memory_mb": 4096,
}


def _fetch(
    base_url: str,
    *,
    deadline_seconds: float = GENEROUS_DEADLINE_SECONDS,
    cap_bytes: int = CAP_BYTES,
) -> HealthOutcome:
    return fetch_health(
        base_url, deadline_seconds=deadline_seconds, cap_bytes=cap_bytes
    )


def _response(status: str, body: bytes) -> bytes:
    head = f"HTTP/1.1 {status}\r\nContent-Length: {len(body)}\r\n\r\n"
    return head.encode() + body


def _stalls(connection: socket.socket, stopped: threading.Event) -> None:
    del connection
    stopped.wait(HOLD_SECONDS)


def _ok(document: object) -> bytes:
    return _response("200 OK", json.dumps(document).encode())


def test_a_200_health_with_a_voice_id_unknown_to_this_client_is_the_health(
    raw_listener: RawListener,
) -> None:
    with raw_listener(_ok(_HEALTH)) as (base_url, _):
        outcome = _fetch(base_url)

    assert outcome == Health.model_validate(_HEALTH)


def test_unknown_keys_of_a_200_are_ignored(raw_listener: RawListener) -> None:
    extended = {**_HEALTH, "uptime": 7, "hearing": {**_HEALTH["hearing"], "x": 1}}

    with raw_listener(_ok(extended)) as (base_url, _):
        outcome = _fetch(base_url)

    assert outcome == Health.model_validate(_HEALTH)


@pytest.mark.parametrize(
    "body",
    [b"not json", b"[]", b'{"speaking": {}}', b""],
    ids=["text", "array", "missing-fields", "empty"],
)
def test_a_200_that_is_not_a_health_is_malformed(
    body: bytes, raw_listener: RawListener
) -> None:
    with raw_listener(_response("200 OK", body)) as (base_url, _):
        outcome = _fetch(base_url)

    assert outcome == Malformed()


@pytest.mark.parametrize("status", [503, 404])
def test_any_other_status_is_unexpected(status: int, raw_listener: RawListener) -> None:
    with raw_listener(_response(f"{status} Anything", b"{}")) as (base_url, _):
        outcome = _fetch(base_url)

    assert outcome == UnexpectedStatus(status)


@pytest.mark.parametrize(
    "deadline_seconds",
    [GENEROUS_DEADLINE_SECONDS, threading.TIMEOUT_MAX],
    ids=["generous", "the-longest"],
)
def test_a_port_nothing_listens_on_is_unreachable(
    deadline_seconds: float, refused_url: str
) -> None:
    assert _fetch(refused_url, deadline_seconds=deadline_seconds) == Unreachable()


def test_a_body_that_ends_before_its_length_is_cut(raw_listener: RawListener) -> None:
    raw = b"HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"

    with raw_listener(raw) as (base_url, _):
        outcome = _fetch(base_url)

    assert outcome == Cut()


def test_a_server_that_stalls_is_past_the_deadline(raw_listener: RawListener) -> None:
    with raw_listener(_stalls) as (base_url, _):
        began = time.monotonic()
        outcome = _fetch(base_url, deadline_seconds=DEADLINE_SECONDS)

    assert outcome == PastDeadline()
    assert time.monotonic() - began < well_before(HOLD_SECONDS)


def test_a_body_above_the_cap_is_over_the_cap(raw_listener: RawListener) -> None:
    with raw_listener(_ok(_HEALTH)) as (base_url, _):
        outcome = _fetch(base_url, cap_bytes=len(json.dumps(_HEALTH)) - 1)

    assert outcome == OverCap()


@pytest.mark.parametrize(
    "base_url",
    [
        "https://127.0.0.1:1",
        "HTTP://127.0.0.1:1",
        "127.0.0.1:1",
        "http://:1",
        "http://127.0.0.1:1/health",
        "http://127.0.0.1:1?",
        "http://127.0.0.1:1#",
        "http://127.0.0.1:1\\health",
        "http://made-up-user:made-up-password@127.0.0.1:1",
        "http://made-up-user\uff20127.0.0.1:1",
        " http://127.0.0.1:1",
        "http://127.0.0.1:1\n",
        "http://127.0.0.1\r\n:1",
        "http://127.0.\t0.1:1",
        "http://127.0.0.1\x00.made-up:1",
        "http://made up:1",
        "http://made\xa0up:1",
        "http://made\x9fup:1",
        "http://127.0.0.1:made-up-port",
        "http://127.0.0.1:65536",
        "http://127.0.0.1:0",
        "http://127.0.0.1:",
        "http://[made-up]:1",
        "http://made..up:1",
        f"http://{'a' * 64}:1",
    ],
)
def test_an_origin_that_is_not_plain_http_without_a_path_raises_before_connecting(
    base_url: str,
) -> None:
    with pytest.raises(ValueError, match=r"origin must be") as raised:
        _fetch(base_url)

    # The parser's and the resolver's errors quote the text.
    assert (raised.value.__cause__, raised.value.__context__) == (None, None)


@pytest.mark.parametrize(
    ("base_url", "origin"),
    [
        ("http://speech", Origin("speech", 80)),
        ("http://speech.internal:8000", Origin("speech.internal", 8000)),
        ("http://[::1]:8000", Origin("::1", 8000)),
        ("http://b\xfccher.example:8000", Origin("b\xfccher.example", 8000)),
    ],
    ids=["host", "host-and-port", "ipv6", "international-name"],
)
def test_a_plain_origin_names_its_host_and_port(base_url: str, origin: Origin) -> None:
    assert base_origin(base_url) == origin


@pytest.mark.parametrize(
    "options",
    [
        {"deadline_seconds": 0},
        {"deadline_seconds": -1},
        {"deadline_seconds": math.nan},
        {"deadline_seconds": math.inf},
        {"deadline_seconds": 1e12},
        {"cap_bytes": 0},
        {"cap_bytes": -1},
        {"cap_bytes": math.nan},
        {"cap_bytes": math.inf},
    ],
    ids=str,
)
def test_a_deadline_or_cap_outside_its_bounds_raises_naming_it(
    options: dict[str, float],
) -> None:
    (name,) = options

    with pytest.raises(ValueError, match=rf"{name} must be above 0"):
        _fetch("http://127.0.0.1:1", **options)


def test_the_request_is_a_get_without_a_token_and_logs_nothing(
    raw_listener: RawListener, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        caplog.at_level(logging.DEBUG),
        raw_listener(_ok(_HEALTH)) as (base_url, requests),
    ):
        _fetch(base_url)

    (request,) = requests
    lines = request.partition(b"\r\n\r\n")[0].decode().split("\r\n")
    assert lines[0] == f"GET {HEALTH_PATH} HTTP/1.1"
    sent = {line.partition(":")[0].lower() for line in lines[1:]}
    assert not {WORKLOAD_TOKEN_HEADER.lower(), AUTHORIZATION_HEADER.lower()} & sent
    assert caplog.records == []


def test_the_health_of_the_last_released_image_gives_no_marks(
    raw_listener: RawListener,
) -> None:
    with raw_listener(_response("200 OK", RELEASED_HEALTH.read_bytes())) as (
        base_url,
        _,
    ):
        outcome = _fetch(base_url)

    assert isinstance(outcome, Health)
    assert {
        voice.gives_marks.words or voice.gives_marks.sounds
        for voice in outcome.speaking.voices.values()
    } == {False}
