"""A second request waits a configured few seconds and then answers 429.

The gate's own behaviour is in `test_admission_gate`; these drive it through the wire.
"""

import asyncio
import threading
import time
from typing import TYPE_CHECKING

import anyio.to_thread
import pytest
from fastapi.testclient import TestClient
from starlette.status import (
    HTTP_200_OK,
    HTTP_422_UNPROCESSABLE_CONTENT,
    HTTP_429_TOO_MANY_REQUESTS,
    HTTP_503_SERVICE_UNAVAILABLE,
)

from speech_client.wire import RETRY_AFTER_HEADER, RefusalCode, VoiceId
from tests.support.elapsed_support import well_before
from tests.support.fakes_support import (
    GATE_TIMEOUT_SECONDS,
    SPEAK_SAMPLE_RATE,
    FakeSpeaking,
    GatedSpeaking,
    fake_runtime,
)
from tests.support.poll_support import settle
from tests.support.speak_support import (
    ASGI_TIMEOUT_SECONDS,
    SpeakCall,
    app_over,
    assert_call_refusal,
    assert_refusal,
    gate_acquisition_began,
    gate_is_free,
    post_speech,
    speak_body,
    speak_once,
    speaking_runtime,
    status_of,
    synthesis_gate,
)
from wav_audio import pcm_from_wav

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastapi import FastAPI
    from httpx2 import Response

    from speech_service.admission_gate import Lease
    from speech_service.service import Runtime


SHORT_WAIT_SECONDS = 0.2
HELD_SECONDS = 30.0


def _busy(response: Response, wait_header: str) -> None:
    assert_refusal(response, HTTP_429_TOO_MANY_REQUESTS, RefusalCode.BUSY, None)
    assert response.headers[RETRY_AFTER_HEADER] == wait_header


@pytest.mark.parametrize(
    ("wait", "retry_after"), [(0, "1"), (SHORT_WAIT_SECONDS, "1"), (2.5, "3")]
)
def test_a_request_that_finds_the_gate_held_waits_then_is_told_to_retry_after(
    wait: float, retry_after: str
) -> None:
    """WIRE-22, WIRE-24, WIRE-102: a request finding the gate held waits, then busy."""
    runtime = speaking_runtime()
    client = TestClient(app_over(runtime, busy_wait_seconds=wait))
    held = synthesis_gate(runtime).try_acquire()
    assert held is not None
    # A request waiting for the holder rather than its wait ends after `HELD_SECONDS`.
    releasing = threading.Timer(HELD_SECONDS, held.close)
    releasing.start()
    began = time.monotonic()

    response = post_speech(client, speak_body())

    releasing.cancel()
    held.close()
    assert time.monotonic() - began < well_before(HELD_SECONDS)
    _busy(response, retry_after)


def test_a_request_beyond_the_waiting_places_is_told_busy_at_once() -> None:
    """WIRE-23, WIRE-102: a request beyond the waiting places is told busy at once."""

    async def scenario() -> tuple[GatedSpeaking, SpeakCall, SpeakCall]:
        voice = GatedSpeaking()
        runtime = speaking_runtime(voice, VoiceId.RYAN)
        app = app_over(
            runtime, busy_wait_seconds=ASGI_TIMEOUT_SECONDS, max_waiting_requests=1
        )
        running = SpeakCall(app, speak_body(VoiceId.RYAN))
        await asyncio.to_thread(voice.entered_first_step.wait, ASGI_TIMEOUT_SECONDS)
        waiting = SpeakCall(app, speak_body(VoiceId.RYAN))
        await settle()
        beyond = SpeakCall(app, speak_body(VoiceId.RYAN))
        await beyond.status()
        voice.release_all()
        await asyncio.gather(running.finish(), waiting.finish(), beyond.finish())
        return voice, waiting, beyond

    voice, waiting, beyond = asyncio.run(scenario())

    assert_call_refusal(beyond, HTTP_429_TOO_MANY_REQUESTS, RefusalCode.BUSY, None)
    assert beyond.headers[RETRY_AFTER_HEADER.lower()] == "5"
    assert beyond.started_after < well_before(ASGI_TIMEOUT_SECONDS)
    assert waiting.status_code == HTTP_200_OK
    assert voice.most_concurrent_syntheses == 1


def test_a_request_refused_at_once_leaves_no_place_taken_for_the_next() -> None:
    """WIRE-28: a request refused at once leaves no place taken for the next."""

    async def scenario() -> tuple[Runtime, int, int]:
        voice = GatedSpeaking()
        runtime = speaking_runtime(voice, VoiceId.RYAN)
        app = app_over(
            runtime, busy_wait_seconds=ASGI_TIMEOUT_SECONDS, max_waiting_requests=0
        )
        running = SpeakCall(app, speak_body(VoiceId.RYAN))
        await asyncio.to_thread(voice.entered_first_step.wait, ASGI_TIMEOUT_SECONDS)
        refused = await _status_of(SpeakCall(app, speak_body(VoiceId.RYAN)))
        voice.release_all()
        await running.finish()
        return runtime, refused, status_of(await speak_once(app, VoiceId.RYAN))

    runtime, refused, served = asyncio.run(scenario())

    assert refused == HTTP_429_TOO_MANY_REQUESTS
    assert served == HTTP_200_OK
    assert gate_is_free(runtime, VoiceId.RYAN)


def _async_runtime(
    voice: GatedSpeaking | FakeSpeaking, wait: float = SHORT_WAIT_SECONDS
) -> tuple[Runtime, FastAPI]:
    runtime = speaking_runtime(voice, VoiceId.RYAN)
    return runtime, app_over(runtime, busy_wait_seconds=wait)


def test_a_second_request_is_told_busy_within_the_wait_while_the_first_streams() -> (
    None
):
    """WIRE-24, WIRE-102: a second request is told busy within the wait."""

    async def scenario() -> tuple[SpeakCall, SpeakCall, bytes]:
        voice = GatedSpeaking()
        _, app = _async_runtime(voice)
        first = SpeakCall(app, speak_body(VoiceId.RYAN))
        await asyncio.to_thread(voice.entered_first_step.wait, ASGI_TIMEOUT_SECONDS)
        second = SpeakCall(app, speak_body(VoiceId.RYAN))
        await second.status()
        voice.release_all()
        return first, second, await first.finish()

    first, second, first_body = asyncio.run(scenario())

    assert second.status_code == HTTP_429_TOO_MANY_REQUESTS
    assert second.headers[RETRY_AFTER_HEADER.lower()] == "1"
    assert second.started_after < well_before(GATE_TIMEOUT_SECONDS)
    assert first.status_code == HTTP_200_OK
    assert pcm_from_wav(first_body)[0] == SPEAK_SAMPLE_RATE


def test_after_a_busy_refusal_the_next_request_is_served_and_the_gate_is_free() -> None:
    """WIRE-28: after a busy refusal the next request is served and the gate is free."""

    async def scenario() -> tuple[Runtime, int, int]:
        voice = GatedSpeaking()
        runtime, app = _async_runtime(voice)
        first = SpeakCall(app, speak_body(VoiceId.RYAN))
        await asyncio.to_thread(voice.entered_first_step.wait, ASGI_TIMEOUT_SECONDS)
        refused = await _status_of(SpeakCall(app, speak_body(VoiceId.RYAN)))
        voice.release_all()
        await first.finish()
        return (
            runtime,
            refused,
            status_of(await speak_once(app, VoiceId.RYAN)),
        )

    runtime, refused, served = asyncio.run(scenario())

    assert refused == HTTP_429_TOO_MANY_REQUESTS
    assert served == HTTP_200_OK
    assert gate_is_free(runtime, VoiceId.RYAN)


async def _status_of(call: SpeakCall) -> int:
    status = await call.status()
    await call.finish()
    return status


def test_two_requests_within_the_wait_are_served_one_synthesis_at_a_time() -> None:
    """WIRE-21, WIRE-22: two requests within the wait are served in turn."""

    async def scenario() -> tuple[GatedSpeaking, list[int]]:
        voice = GatedSpeaking()
        _, app = _async_runtime(voice, ASGI_TIMEOUT_SECONDS)
        first = SpeakCall(app, speak_body(VoiceId.RYAN))
        await asyncio.to_thread(voice.entered_first_step.wait, ASGI_TIMEOUT_SECONDS)
        second = SpeakCall(app, speak_body(VoiceId.RYAN))
        voice.release_all()
        await asyncio.gather(first.finish(), second.finish())
        return voice, [first.status_code, second.status_code]

    voice, statuses = asyncio.run(scenario())

    assert statuses == [HTTP_200_OK, HTTP_200_OK]
    assert voice.most_concurrent_syntheses == 1


def _leave_gate_free(_runtime: Runtime) -> Lease | None:
    return None


def _stop_the_service(runtime: Runtime) -> Lease | None:
    runtime.begin_shutdown()
    return None


def _hold_gate(runtime: Runtime) -> Lease | None:
    return synthesis_gate(runtime, VoiceId.RYAN).try_acquire()


@pytest.mark.parametrize(
    ("body", "hold_gate", "status"),
    [
        pytest.param(
            b"{}", _leave_gate_free, HTTP_422_UNPROCESSABLE_CONTENT, id="invalid-body"
        ),
        pytest.param(
            speak_body(VoiceId.RYAN),
            _stop_the_service,
            HTTP_503_SERVICE_UNAVAILABLE,
            id="the-service-is-stopping",
        ),
        pytest.param(
            speak_body(VoiceId.RYAN),
            _hold_gate,
            HTTP_429_TOO_MANY_REQUESTS,
            id="gate-is-held",
        ),
    ],
)
def test_a_refusal_leaves_the_gate_free_once_its_holder_lets_go(
    body: bytes,
    hold_gate: Callable[[Runtime], Lease | None],
    status: int,
) -> None:
    """WIRE-28: a refusal leaves the gate free once its holder lets go."""
    runtime = speaking_runtime(FakeSpeaking(), VoiceId.RYAN)
    held = hold_gate(runtime)
    client = TestClient(app_over(runtime, busy_wait_seconds=0))

    response = post_speech(client, body)

    assert response.status_code == status
    if held is not None:
        held.close()
    assert gate_is_free(runtime, VoiceId.RYAN)


def test_a_request_cancelled_while_it_waits_for_the_gate_leaves_nothing_behind() -> (
    None
):
    async def scenario() -> tuple[Runtime, int]:
        runtime = speaking_runtime(FakeSpeaking(), VoiceId.RYAN)
        app = app_over(runtime, busy_wait_seconds=ASGI_TIMEOUT_SECONDS)
        held = synthesis_gate(runtime, VoiceId.RYAN).try_acquire()
        assert held is not None
        waiting_began = gate_acquisition_began(runtime, VoiceId.RYAN)
        waiting = SpeakCall(app, speak_body(VoiceId.RYAN))
        await waiting_began.wait()
        waiting.task.cancel()
        await asyncio.gather(waiting.task, return_exceptions=True)
        held.close()
        return runtime, status_of(await speak_once(app, VoiceId.RYAN))

    runtime, served = asyncio.run(scenario())

    assert served == HTTP_200_OK
    assert gate_is_free(runtime, VoiceId.RYAN)


def test_a_held_voice_leaves_another_voice_spoken_and_not_busy() -> None:
    """WIRE-21: each voice has its own gate."""
    runtime = fake_runtime(voices=(VoiceId.THORSTEN, VoiceId.NORMAN))
    runtime.load()
    held = synthesis_gate(runtime, VoiceId.THORSTEN).try_acquire()
    assert held is not None

    spoken = status_of(asyncio.run(speak_once(app_over(runtime), VoiceId.NORMAN)))
    held.close()

    assert spoken == HTTP_200_OK


def test_a_stream_holding_every_worker_cannot_push_the_busy_answer_past_the_wait() -> (
    None
):
    """WIRE-24, WIRE-102: a busy answer is not pushed past the wait."""

    async def scenario() -> tuple[Runtime, SpeakCall, SpeakCall, int]:
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        voice = GatedSpeaking()
        runtime, app = _async_runtime(voice)
        first = SpeakCall(app, speak_body(VoiceId.RYAN))
        await first.status()
        await asyncio.to_thread(voice.entered_first_step.wait, ASGI_TIMEOUT_SECONDS)
        second = SpeakCall(app, speak_body(VoiceId.RYAN))
        await second.status()
        voice.release_all()
        await asyncio.gather(first.finish(), second.finish())
        return (
            runtime,
            first,
            second,
            status_of(await speak_once(app, VoiceId.RYAN)),
        )

    runtime, first, second, later = asyncio.run(scenario())

    assert_call_refusal(second, HTTP_429_TOO_MANY_REQUESTS, RefusalCode.BUSY, None)
    assert second.started_after < well_before(GATE_TIMEOUT_SECONDS)
    assert second.headers[RETRY_AFTER_HEADER.lower()] == "1"
    assert first.status_code == HTTP_200_OK
    assert later == HTTP_200_OK
    assert gate_is_free(runtime, VoiceId.RYAN)


def test_a_free_gate_answers_within_the_wait_though_every_worker_is_occupied() -> None:
    async def scenario() -> tuple[Runtime, SpeakCall]:
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        runtime, app = _async_runtime(FakeSpeaking())
        occupied = threading.Event()
        occupying = threading.Event()

        def occupy() -> None:
            occupying.set()
            occupied.wait()

        job = asyncio.create_task(anyio.to_thread.run_sync(occupy))
        try:
            assert await asyncio.to_thread(occupying.wait, ASGI_TIMEOUT_SECONDS)
            call = SpeakCall(app, speak_body(VoiceId.RYAN))
            await call.status()
        finally:
            occupied.set()
            await job
        await call.finish()
        return runtime, call

    runtime, call = asyncio.run(scenario())

    assert call.status_code == HTTP_200_OK
    assert call.started_after < well_before(ASGI_TIMEOUT_SECONDS)
    assert gate_is_free(runtime, VoiceId.RYAN)


def test_a_failed_voice_whose_close_blocks_is_still_answered_within_the_wait() -> None:
    """WIRE-103: a failed voice whose close blocks is still answered within the wait."""
    release_close = threading.Event()
    closing = threading.Event()

    class BlockingClose(FakeSpeaking):
        def close(self) -> None:
            closing.set()
            release_close.wait(ASGI_TIMEOUT_SECONDS)

    speaking = BlockingClose()
    app = app_over(speaking_runtime(speaking), busy_wait_seconds=SHORT_WAIT_SECONDS)
    speaking.ready = False

    async def scenario() -> tuple[SpeakCall, SpeakCall, bool]:
        first = SpeakCall(app)
        await first.status()
        await asyncio.to_thread(closing.wait, ASGI_TIMEOUT_SECONDS)
        second = SpeakCall(app)
        await second.status()
        sent_last = _last_message_is_final(first)
        release_close.set()
        await asyncio.gather(first.finish(), second.finish())
        return first, second, sent_last

    first, second, sent_last = asyncio.run(scenario())

    assert sent_last
    for call in (first, second):
        assert_call_refusal(
            call, HTTP_503_SERVICE_UNAVAILABLE, RefusalCode.UNAVAILABLE, "voice"
        )
    assert first.started_after < well_before(ASGI_TIMEOUT_SECONDS)
    assert second.started_after < well_before(ASGI_TIMEOUT_SECONDS)


def _last_message_is_final(call: SpeakCall) -> bool:
    last = call.messages[-1]
    return last["type"] == "http.response.body" and not last.get("more_body")
