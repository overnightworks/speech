"""A stop signal drains one of two server processes while the other takes new work."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from proof_identity import proof_identity
from proof_minting import load_minting, mint_pair, minted_tokens
from speech_client.hearing import (
    NEEDED_HOLD_BYTES,
    HearingBounds,
    HearingOpening,
    ReconnectCause,
    Reconnected,
)
from speech_client.realtime_wire import (
    ErrorEvent,
    ServerEvent,
    SessionCreated,
    SpeechStarted,
    SpeechStopped,
    TranscriptCompleted,
    TranscriptFailed,
)
from speech_client.relay import HOP_FRAME_BYTES
from speech_client.utterances import (
    HearingCallbacks,
    SpeechStart,
    Utterance,
    hear_utterances,
)
from speech_client.wire import (
    DRAIN_CLOSE_CODE,
    REALTIME_PATH,
    SPEECH_PATH,
    TRANSCRIPTIONS_PATH,
    Language,
    VoiceId,
    speech_request_headers,
)
from tests.support.balancer_support import balancing, is_ready
from tests.support.drain_server_support import (
    HEARING_ENTERED_SUFFIX,
    HEARING_HOLD_FILE_VARIABLE,
    RELEASE_FILE_VARIABLE,
)
from tests.support.fakes_support import SPEAK_SAMPLE_RATE
from tests.support.hear_support import HEARD_TEXT
from tests.support.live_support import (
    SPEECH_LEVEL,
    append,
    audio,
    read_event,
)
from tests.support.poll_support import wait_until, wait_until_async
from tests.support.speak_support import speak_body
from tests.support.tcp_server_support import free_loopback_port, wait_until_listening
from tests.support.tone_support import recording, sine_pcm
from tests.support.transcription_support import MULTIPART, multipart_body
from wav_audio import pcm_from_wav

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Iterator

    from websockets.asyncio.client import ClientConnection

    from speech_client.hearing import TokenSource

_LOOPBACK = "127.0.0.1"
_WAIT_SECONDS = 30
_SESSION_URL = "ws://{host}:{port}" + f"{REALTIME_PATH}?intent=transcription"


@dataclass(frozen=True, slots=True)
class _Pair:
    """Two server processes of one fake service, and the files that steer them."""

    first: subprocess.Popen[bytes]
    second: subprocess.Popen[bytes]
    first_port: int
    second_port: int
    release_file: Path
    hearing_hold_file: Path
    minting_path: Path

    def token_source(self) -> TokenSource:
        """Freshly minted tokens, as a hearing session's token source."""
        return minted_tokens(load_minting(self.minting_path))

    def headers(self) -> dict[str, str]:
        """The request headers of freshly minted tokens the processes accept."""
        tokens = mint_pair(load_minting(self.minting_path))
        return speech_request_headers(tokens)


@pytest.fixture
def pair(tmp_path: Path) -> Iterator[_Pair]:
    speech_root = Path(__file__).resolve().parents[1]
    release_file = tmp_path / "release-speech"
    hearing_hold_file = tmp_path / "hold-hearing"
    ports = [free_loopback_port(), free_loopback_port()]
    with ExitStack() as processes:
        identity = processes.enter_context(proof_identity(tmp_path))
        environment = {
            **os.environ,
            "SPEECH_CONFIG_FILE": str(identity.configuration_path),
            "SSL_CERT_FILE": str(identity.ca_path),
            RELEASE_FILE_VARIABLE: str(release_file),
            HEARING_HOLD_FILE_VARIABLE: str(hearing_hold_file),
            "PYTHONPATH": os.pathsep.join(
                [str(speech_root), str(speech_root / "scripts")]
            ),
        }
        started = [
            processes.enter_context(
                subprocess.Popen(
                    [sys.executable, "-m", "tests.support.drain_server_support"],
                    env={**environment, "SPEECH_PORT": str(port)},
                    cwd=tmp_path,
                )
            )
            for port in ports
        ]
        processes.callback(lambda: [process.kill() for process in started])
        for process, port in zip(started, ports, strict=True):
            wait_until_listening(process, port)
        wait_until(
            lambda: all(is_ready(port) for port in ports),
            within=_WAIT_SECONDS,
            waited_for="the servers never became ready",
            interval=0.05,
        )
        yield _Pair(
            started[0],
            started[1],
            ports[0],
            ports[1],
            release_file,
            hearing_hold_file,
            identity.minting_path,
        )


async def _received(connection: ClientConnection) -> ServerEvent:
    text = await asyncio.wait_for(connection.recv(), _WAIT_SECONDS)
    assert isinstance(text, str)
    return read_event(text)


async def _until_closed(
    connection: ClientConnection,
) -> tuple[list[ServerEvent], int]:
    """The events that arrive before the server closes, and the code it closes with."""
    events: list[ServerEvent] = []
    while True:
        try:
            events.append(await _received(connection))
        except ConnectionClosed as closed:
            return events, closed.rcvd.code if closed.rcvd else -1


async def _open_session(pair: _Pair, port: int) -> ClientConnection:
    connection = await connect(
        _SESSION_URL.format(host=_LOOPBACK, port=port),
        additional_headers=pair.headers(),
    )
    assert isinstance(await _received(connection), SessionCreated)
    return connection


def _stream_speech(pair: _Pair, port: int) -> tuple[http.client.HTTPResponse, bytes]:
    """Start a speak request and read the first byte of its body."""
    connection = http.client.HTTPConnection(_LOOPBACK, port, timeout=_WAIT_SECONDS)
    connection.request(
        "POST", SPEECH_PATH, body=speak_body(VoiceId.THORSTEN), headers=pair.headers()
    )
    response = connection.getresponse()
    assert response.status == http.HTTPStatus.OK
    return response, response.read(1)


async def _until_entered(pair: _Pair, never: str) -> None:
    """Wait until the hearing holds the turn the hold file stops."""
    entered = pair.hearing_hold_file.with_suffix(HEARING_ENTERED_SUFFIX)
    await wait_until_async(
        entered.exists, within=_WAIT_SECONDS, waited_for=never, interval=0.05
    )


async def _until_not_ready(port: int) -> None:
    await wait_until_async(
        lambda: not is_ready(port),
        within=_WAIT_SECONDS,
        waited_for="the stopped server still reports ready",
        interval=0.05,
    )


def test_a_stopped_process_finishes_its_turn_and_stream_while_another_takes_work(
    pair: _Pair,
) -> None:
    """WIRE-144, WIRE-145, WIRE-146: the stopped process drains, the other serves."""

    async def scenario() -> tuple[list[ServerEvent], int, bytes, int]:
        async with balancing([pair.first_port, pair.second_port]) as entry:
            hearing = await _open_session(pair, entry)
            await hearing.send(append(audio(0.5)))
            assert isinstance(await _received(hearing), SpeechStarted)
            response, first_byte = await asyncio.to_thread(_stream_speech, pair, entry)

            pair.first.send_signal(signal.SIGTERM)
            await _until_not_ready(pair.first_port)

            stopped_url = _SESSION_URL.format(host=_LOOPBACK, port=pair.first_port)
            stopped_headers = pair.headers()
            with pytest.raises(InvalidStatus) as refused:
                await connect(stopped_url, additional_headers=stopped_headers)
            assert (
                refused.value.response.status_code
                == http.HTTPStatus.SERVICE_UNAVAILABLE
            )
            other = await _open_session(pair, entry)
            await other.close()

            await hearing.send(append(audio(1.0, level=0)))
            events, code = await _until_closed(hearing)
            pair.release_file.touch()
            body = first_byte + await asyncio.to_thread(response.read)
            return (
                events,
                code,
                body,
                await asyncio.to_thread(pair.first.wait, _WAIT_SECONDS),
            )

    events, code, speech, exit_code = asyncio.run(scenario())

    types = [type(event) for event in events]
    assert types[-1] is TranscriptCompleted
    assert ErrorEvent not in types
    assert TranscriptFailed not in types
    assert code == DRAIN_CLOSE_CODE
    assert speech.startswith(b"RIFF")
    assert exit_code == 0
    assert pair.second.poll() is None


def test_a_stopped_process_closes_an_idle_session_at_once(pair: _Pair) -> None:
    """WIRE-146: a session with no open turn closes 1012 when the process is stopped."""

    async def scenario() -> tuple[list[ServerEvent], int, int]:
        hearing = await _open_session(pair, pair.first_port)
        pair.first.send_signal(signal.SIGTERM)
        events, code = await _until_closed(hearing)
        return events, code, await asyncio.to_thread(pair.first.wait, _WAIT_SECONDS)

    events, code, exit_code = asyncio.run(scenario())

    assert events == []
    assert code == DRAIN_CLOSE_CODE
    assert exit_code == 0


def _transcribe(pair: _Pair, port: int) -> tuple[int, dict[str, object]]:
    """Post a recording and read the whole answer."""
    connection = http.client.HTTPConnection(_LOOPBACK, port, timeout=_WAIT_SECONDS)
    connection.request(
        "POST",
        TRANSCRIPTIONS_PATH,
        body=multipart_body(file=recording()),
        headers={"content-type": MULTIPART, **pair.headers()},
    )
    response = connection.getresponse()
    return response.status, json.loads(response.read())


def _first_port(pair: _Pair) -> int:
    return pair.first_port


def _second_port(pair: _Pair) -> int:
    return pair.second_port


@pytest.mark.parametrize(
    "serving",
    [
        pytest.param(_first_port, id="first process"),
        pytest.param(_second_port, id="second process"),
    ],
)
def test_each_of_two_service_processes_serves_speaking_and_hearing(
    pair: _Pair, serving: Callable[[_Pair], int]
) -> None:
    port = serving(pair)
    pair.release_file.touch()

    response, first_byte = _stream_speech(pair, port)
    speech = first_byte + response.read()
    status, answer = _transcribe(pair, port)

    assert response.status == http.HTTPStatus.OK
    assert pcm_from_wav(speech) == (SPEAK_SAMPLE_RATE, sine_pcm(0.3, SPEAK_SAMPLE_RATE))
    assert status == http.HTTPStatus.OK
    assert answer["text"] == HEARD_TEXT


def test_a_stopped_process_finishes_a_recording_already_being_heard(
    pair: _Pair,
) -> None:
    """WIRE-145: a recording being heard when the process is stopped is answered."""
    pair.hearing_hold_file.touch()

    async def scenario() -> tuple[int, dict[str, object], int]:
        transcribing = asyncio.create_task(
            asyncio.to_thread(_transcribe, pair, pair.first_port)
        )
        await _until_entered(pair, "the recording was never heard")

        pair.first.send_signal(signal.SIGTERM)
        await _until_not_ready(pair.first_port)
        pair.hearing_hold_file.unlink()
        status, answer = await transcribing
        return status, answer, await asyncio.to_thread(pair.first.wait, _WAIT_SECONDS)

    status, answer, exit_code = asyncio.run(scenario())

    assert status == http.HTTPStatus.OK
    assert answer["text"] == HEARD_TEXT
    assert exit_code == 0


class _Browser:
    """The app's browser socket: frames fed to it arrive in order, in hop frames."""

    def __init__(self) -> None:
        self._frames: asyncio.Queue[bytes] = asyncio.Queue()
        self.fed_ms = 0
        self.closed_with: list[int] = []

    def feed(self, seconds: float, level: int = SPEECH_LEVEL) -> None:
        pcm = base64.b64decode(audio(seconds, level))
        for start in range(0, len(pcm), HOP_FRAME_BYTES):
            self._frames.put_nowait(pcm[start : start + HOP_FRAME_BYTES])
        self.fed_ms += int(seconds * 1000)

    async def receive(self) -> dict[str, object]:
        return {
            "type": "websocket.receive",
            "bytes": await self._frames.get(),
            "text": None,
        }

    async def close(self, code: int) -> None:
        self.closed_with.append(code)


@dataclass
class _Hearing:
    """What the app's callbacks of one hearing saw, and when."""

    utterances: list[Utterance] = field(default_factory=list[Utterance])
    reconnected: list[Reconnected] = field(default_factory=list[Reconnected])
    started: asyncio.Event = field(default_factory=asyncio.Event)
    heard: asyncio.Event = field(default_factory=asyncio.Event)
    reconnected_event: asyncio.Event = field(default_factory=asyncio.Event)
    heard_at: float = 0.0
    reconnected_at: float = 0.0
    ended: asyncio.Event = field(default_factory=asyncio.Event)

    async def on_utterance(self, utterance: Utterance) -> None:
        self.utterances.append(utterance)
        self.heard_at = time.monotonic()
        self.heard.set()

    async def on_speech_started(self, _: SpeechStart) -> None:
        self.started.set()

    async def on_reconnected(self, reconnected: Reconnected) -> None:
        self.reconnected.append(reconnected)
        self.reconnected_at = time.monotonic()
        self.reconnected_event.set()


async def _within(event: asyncio.Event) -> None:
    async with asyncio.timeout(_WAIT_SECONDS):
        await event.wait()


@contextlib.asynccontextmanager
async def _hearing_through_the_balancer(
    pair: _Pair,
    backend_ended: dict[int, float],
    backend_said: Callable[[int, str], None] | None = None,
) -> AsyncGenerator[tuple[_Browser, _Hearing]]:
    """An app hearing a browser through the balancer, until the block ends."""
    browser, hearing = _Browser(), _Hearing()
    async with balancing(
        [pair.first_port, pair.second_port], backend_ended, backend_said
    ) as entry:
        hop = asyncio.create_task(
            hear_utterances(
                browser,
                HearingBounds(
                    f"http://{_LOOPBACK}:{entry}",
                    deadline_seconds=_WAIT_SECONDS * 4,
                    held_limit_bytes=NEEDED_HOLD_BYTES,
                ),
                HearingOpening(pair.token_source(), (Language.DE,)),
                HearingCallbacks(
                    on_utterance=hearing.on_utterance,
                    ended=hearing.ended,
                    on_speech_started=hearing.on_speech_started,
                    on_reconnected=hearing.on_reconnected,
                ),
            )
        )
        try:
            yield browser, hearing
        finally:
            hearing.ended.set()
            await asyncio.wait_for(hop, _WAIT_SECONDS)


def test_a_hearing_goes_on_at_the_other_process_after_a_stopped_one_finished_its_turn(
    pair: _Pair, record_property: Callable[[str, object], None]
) -> None:
    """The drained turn's utterance arrives once, then the hearing goes on."""
    speech_stopped_at: dict[int, float] = {}

    def noting_speech_stopped(port: int, message: str) -> None:
        if isinstance(read_event(message), SpeechStopped):
            speech_stopped_at.setdefault(port, time.monotonic())

    async def scenario() -> tuple[_Hearing, int, dict[int, float], float]:
        backend_ended: dict[int, float] = {}
        async with _hearing_through_the_balancer(
            pair, backend_ended, noting_speech_stopped
        ) as (browser, hearing):
            browser.feed(0.5)
            await _within(hearing.started)
            sigterm_at = time.monotonic()
            pair.first.send_signal(signal.SIGTERM)
            await _until_not_ready(pair.first_port)
            browser.feed(1.0, level=0)
            await _within(hearing.reconnected_event)
            hearing.heard.clear()
            browser.feed(0.5)
            browser.feed(1.0, level=0)
            await _within(hearing.heard)
            return hearing, browser.fed_ms, backend_ended, sigterm_at

    hearing, fed_ms, backend_ended, sigterm_at = asyncio.run(scenario())

    first, second = hearing.utterances
    assert first.text == second.text == HEARD_TEXT
    (reconnected,) = hearing.reconnected
    assert reconnected.cause is ReconnectCause.DRAIN
    assert first.audio_end_ms is not None
    assert reconnected.unheard_start_ms >= first.audio_end_ms
    assert second.audio_start_ms is not None
    assert second.audio_start_ms >= reconnected.unheard_end_ms
    assert second.audio_end_ms is not None
    assert second.audio_end_ms <= fed_ms
    closed_at = backend_ended[pair.first_port]
    span_ms = reconnected.unheard_end_ms - reconnected.unheard_start_ms
    record_property("seconds_sigterm_to_close", closed_at - sigterm_at)
    record_property(
        "seconds_speech_stopped_to_close",
        closed_at - speech_stopped_at[pair.first_port],
    )
    record_property("seconds_close_to_reconnected", hearing.reconnected_at - closed_at)
    record_property("unheard_milliseconds", span_ms)
    assert pair.second.poll() is None


def test_audio_fed_while_the_drained_turn_is_held_is_lost_counted_and_in_the_span(
    pair: _Pair,
) -> None:
    """A burst after the drained turn's end is never heard, and its time is counted."""
    pair.hearing_hold_file.touch()

    async def scenario() -> tuple[_Hearing, int, int]:
        async with _hearing_through_the_balancer(pair, {}) as (browser, hearing):
            browser.feed(0.5)
            await _within(hearing.started)
            pair.first.send_signal(signal.SIGTERM)
            await _until_not_ready(pair.first_port)
            browser.feed(1.0, level=0)
            await _until_entered(pair, "the turn was never decoded")
            burst_from_ms = browser.fed_ms
            browser.feed(0.5)
            burst_to_ms = browser.fed_ms
            hearing.heard.clear()
            pair.hearing_hold_file.unlink()
            await _within(hearing.heard)
            await _within(hearing.reconnected_event)
            heard_before = len(hearing.utterances)
            browser.feed(0.5)
            browser.feed(1.0, level=0)
            hearing.heard.clear()
            await _within(hearing.heard)
            assert heard_before == 1
            return hearing, burst_from_ms, burst_to_ms

    hearing, burst_from_ms, burst_to_ms = asyncio.run(scenario())

    drained, next_turn = hearing.utterances
    (reconnected,) = hearing.reconnected
    assert drained.audio_end_ms is not None
    assert reconnected.unheard_start_ms >= drained.audio_end_ms
    assert reconnected.unheard_start_ms <= burst_from_ms
    assert reconnected.unheard_end_ms >= burst_to_ms
    assert next_turn.audio_start_ms is not None
    assert next_turn.audio_start_ms >= reconnected.unheard_end_ms
