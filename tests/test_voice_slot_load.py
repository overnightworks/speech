"""A GPU voice loads once on its first request; its failure leaves Piper and hearing."""

from __future__ import annotations

import asyncio
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from speech_provider_contract import (
    QWEN_ARTIFACTS,
    QWEN_SAMPLE_RATE,
)

from speech_client.realtime_wire import (
    SessionCreated,
    SessionUpdated,
    TranscriptCompleted,
)
from speech_client.wire import REALTIME_PATH, Health, RefusalCode, VoiceId
from tests.support.gpu_voice_support import (
    PIPER_SAMPLE_RATE,
    LoadWaits,
    StageSetup,
    gpu_voice_stage,
    health_of,
)
from tests.support.hear_support import HEARD_TEXT, FakeHearing
from tests.support.identity_support import valid_headers
from tests.support.launcher_support import (
    SERVER_WAIT_SECONDS,
    LoadOutcome,
    assert_reaped,
    hold_exits,
    is_running,
    release_exit,
    release_load,
    wait_for_held_exit,
    wait_for_starts,
)
from tests.support.live_support import append, audio, commit, read_event, update
from tests.support.log_support import log_field
from tests.support.poll_support import wait_until
from tests.support.speak_support import (
    SpeakCall,
    assert_call_refusal,
    assert_refusal,
    assert_unavailable,
    gate_acquisition_began,
    gate_is_free,
    post_speech,
    speak_body,
)
from tests.support.tone_support import recording
from tests.support.transcription_support import multipart_body, post_recording
from wav_audio import pcm_from_wav

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from httpx2 import Response as ClientResponse

    from tests.support.gpu_voice_support import GpuVoiceStage

_SERVING = StageSetup("normal")


def _health(client: TestClient) -> Health:
    return Health.model_validate(client.get("/health").json())


def _assert_spoken_at(response: ClientResponse, rate: int) -> None:
    assert response.status_code == HTTPStatus.OK
    assert pcm_from_wav(response.content)[0] == rate


def _assert_piper_and_hearing_serve(client: TestClient) -> None:
    _assert_spoken_at(
        post_speech(client, speak_body(VoiceId.THORSTEN)), PIPER_SAMPLE_RATE
    )
    heard = post_recording(client, multipart_body(file=recording()))
    assert heard.status_code == HTTPStatus.OK


def _assert_a_live_turn_is_heard(client: TestClient) -> None:
    with client.websocket_connect(
        f"{REALTIME_PATH}?intent=transcription", headers=valid_headers()
    ) as socket:
        assert isinstance(read_event(socket.receive_text()), SessionCreated)
        socket.send_text(update())
        assert isinstance(read_event(socket.receive_text()), SessionUpdated)
        socket.send_text(append(audio(0.5)))
        socket.send_text(commit())
        final = [read_event(socket.receive_text()) for _ in range(4)][-1]

    assert isinstance(final, TranscriptCompleted)
    assert final.transcript == HEARD_TEXT


def _speak_in_background(
    pool: ThreadPoolExecutor, stage: GpuVoiceStage, voice: VoiceId = VoiceId.RYAN
) -> Callable[[], ClientResponse]:
    pending = pool.submit(post_speech, TestClient(stage.app()), speak_body(voice))
    return lambda: pending.result(timeout=SERVER_WAIT_SECONDS)


def test_an_offered_voice_loads_on_its_first_request_and_then_reports_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-09, WIRE-125, WIRE-126: a voice loads on first request, then is ready."""
    with (
        gpu_voice_stage(tmp_path, monkeypatch) as stage,
        ThreadPoolExecutor() as pool,
    ):
        client = TestClient(stage.app())
        spoken = _speak_in_background(pool, stage)
        (pid,) = wait_for_starts(stage.cache, 1)
        release_load(stage.cache, pid, LoadOutcome.READY)

        _assert_spoken_at(spoken(), QWEN_SAMPLE_RATE)
        health = _health(client)

    assert stage.starts() == [pid]
    assert health.speaking.voices[VoiceId.RYAN].ready is True


def test_the_start_setting_loads_a_gpu_voice_without_a_request_and_ready_waits_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-124, WIRE-143: the service built from its settings loads Qwen at start."""
    with gpu_voice_stage(
        tmp_path,
        monkeypatch,
        StageSetup(started=False),
        load_gpu_voices_at_start=True,
    ) as stage:
        client = TestClient(stage.app())
        stage.runtime.begin_loading()
        starting = threading.Thread(target=stage.runtime.load)
        starting.start()
        (pid,) = wait_for_starts(stage.cache, 1)
        while_loading = _health(client).speaking.ready
        release_load(stage.cache, pid, LoadOutcome.READY)
        starting.join(timeout=SERVER_WAIT_SECONDS)
        loaded = _health(client).speaking.ready

    assert (while_loading, loaded) == (False, True)


def test_requests_during_one_load_share_it_and_are_served_one_after_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-09, WIRE-25: requests during one load share it and are served in turn."""
    with (
        gpu_voice_stage(tmp_path, monkeypatch) as stage,
        ThreadPoolExecutor() as pool,
    ):
        waits = LoadWaits(stage.runtime)
        spoken = [_speak_in_background(pool, stage) for _ in range(3)]
        waits.wait_for(3)
        (pid,) = wait_for_starts(stage.cache, 1)
        release_load(stage.cache, pid, LoadOutcome.READY)

        for response in spoken:
            _assert_spoken_at(response(), QWEN_SAMPLE_RATE)

    assert stage.starts() == [pid]


def test_a_cancelled_waiter_leaves_the_shared_load_running_for_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(stage: GpuVoiceStage) -> tuple[list[int], Health]:
        app = stage.app()
        waits = LoadWaits(stage.runtime)
        calls = [SpeakCall(app, speak_body(VoiceId.RYAN)) for _ in range(3)]
        await asyncio.to_thread(waits.wait_for, 3)
        (pid,) = await asyncio.to_thread(wait_for_starts, stage.cache, 1)
        calls[0].task.cancel()
        await asyncio.gather(calls[0].task, return_exceptions=True)
        release_load(stage.cache, pid, LoadOutcome.READY)
        for call in calls[1:]:
            await call.finish()
        return [call.status_code for call in calls[1:]], await health_of(app)

    with gpu_voice_stage(tmp_path, monkeypatch) as stage:
        statuses, health = asyncio.run(scenario(stage))

    assert statuses == [HTTPStatus.OK, HTTPStatus.OK]
    assert len(stage.starts()) == 1
    assert health.speaking.voices[VoiceId.RYAN].ready is True


def test_the_busy_wait_of_a_request_that_waited_for_the_load_starts_at_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-17, WIRE-25: the busy wait of a loading request starts at its end."""
    busy_wait_seconds = 0.2

    async def scenario(stage: GpuVoiceStage) -> list[int]:
        app = stage.app()
        waits = LoadWaits(stage.runtime)
        calls = [SpeakCall(app, speak_body(VoiceId.RYAN)) for _ in range(2)]
        await asyncio.to_thread(waits.wait_for, 2)
        # Both requests had their tokens accepted before they took hold of the load.
        passed = time.monotonic() + busy_wait_seconds
        (pid,) = await asyncio.to_thread(wait_for_starts, stage.cache, 1)
        await asyncio.sleep(max(0.0, passed - time.monotonic()) + 0.01)
        release_load(stage.cache, pid, LoadOutcome.READY)
        for call in calls:
            await call.finish()
        return [call.status_code for call in calls]

    with gpu_voice_stage(
        tmp_path, monkeypatch, busy_wait_seconds=busy_wait_seconds
    ) as stage:
        statuses = asyncio.run(scenario(stage))

    assert statuses == [HTTPStatus.OK, HTTPStatus.OK]


def test_piper_hearing_and_health_answer_while_a_gpu_voice_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-122, WIRE-126: piper hearing and health answer while a gpu voice loads."""
    with (
        gpu_voice_stage(tmp_path, monkeypatch) as stage,
        ThreadPoolExecutor() as pool,
    ):
        client = TestClient(stage.app())
        spoken = _speak_in_background(pool, stage)
        (pid,) = wait_for_starts(stage.cache, 1)

        _assert_piper_and_hearing_serve(client)
        _assert_a_live_turn_is_heard(client)
        health = _health(client)
        release_load(stage.cache, pid, LoadOutcome.READY)
        _assert_spoken_at(spoken(), QWEN_SAMPLE_RATE)

    assert health.speaking.ready is True
    assert health.speaking.voices[VoiceId.THORSTEN].ready is True
    assert health.speaking.voices[VoiceId.RYAN].ready is False
    assert health.hearing.ready is True


@pytest.mark.parametrize(
    ("behavior", "outcome", "waiters"),
    [
        ("held-ready", LoadOutcome.EXIT, 2),
        ("startup-exit", None, 1),
    ],
)
def test_a_failed_load_refuses_every_waiter_and_leaves_piper_and_hearing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    behavior: str,
    outcome: LoadOutcome | None,
    waiters: int,
) -> None:
    """WIRE-103, WIRE-126: a failed load refuses every waiter."""
    fatal = threading.Event()
    with (
        gpu_voice_stage(
            tmp_path, monkeypatch, StageSetup(behavior, started=False)
        ) as stage,
        ThreadPoolExecutor() as pool,
    ):
        stage.runtime.set_fatal_callback(fatal.set)
        stage.runtime.load()
        client = TestClient(stage.app())
        waits = LoadWaits(stage.runtime)
        refused = [_speak_in_background(pool, stage) for _ in range(waiters)]
        waits.wait_for(waiters)
        (pid,) = wait_for_starts(stage.cache, 1)
        if outcome is not None:
            release_load(stage.cache, pid, outcome)

        for response in refused:
            assert_unavailable(response())
        health = _health(client)
        _assert_piper_and_hearing_serve(client)

    assert health.speaking.voices[VoiceId.RYAN].ready is False
    assert health.speaking.ready is True
    assert fatal.is_set() is False
    assert_reaped(pid)


def test_the_request_after_a_failed_load_starts_a_new_server_once_the_first_is_reaped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        gpu_voice_stage(tmp_path, monkeypatch) as stage,
        ThreadPoolExecutor() as pool,
    ):
        refused = _speak_in_background(pool, stage)
        (first,) = wait_for_starts(stage.cache, 1)
        release_load(stage.cache, first, LoadOutcome.EXIT)
        assert_unavailable(refused())
        spoken = _speak_in_background(pool, stage)
        _, second = wait_for_starts(stage.cache, 2)
        assert_reaped(first)
        release_load(stage.cache, second, LoadOutcome.READY)

        _assert_spoken_at(spoken(), QWEN_SAMPLE_RATE)


def test_a_waiter_of_a_failed_load_is_refused_though_a_retry_loaded_before_it_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-103: a waiter of a failed load is refused."""

    async def scenario(stage: GpuVoiceStage) -> SpeakCall:
        waits = LoadWaits(stage.runtime)
        call = SpeakCall(stage.app(), speak_body(VoiceId.RYAN))
        await asyncio.to_thread(waits.wait_for, 1)
        (first,) = await asyncio.to_thread(wait_for_starts, stage.cache, 1)
        # The loop stays blocked until the retry has loaded, so the waiter of the
        # failed load resumes only once a ready engine replaced it.
        failed_load = stage.runtime.load_on_demand(VoiceId.RYAN)
        release_load(stage.cache, first, LoadOutcome.EXIT)
        assert failed_load is not None
        failed_load.result(timeout=SERVER_WAIT_SECONDS)
        retry = stage.runtime.load_on_demand(VoiceId.RYAN)
        _, second = wait_for_starts(stage.cache, 2)
        release_load(stage.cache, second, LoadOutcome.READY)
        assert retry is not None
        retry.result(timeout=SERVER_WAIT_SECONDS)
        await call.finish()
        return call

    with gpu_voice_stage(tmp_path, monkeypatch) as stage:
        call = asyncio.run(scenario(stage))

    assert_call_refusal(
        call, HTTPStatus.SERVICE_UNAVAILABLE, RefusalCode.UNAVAILABLE, "voice"
    )


def test_a_request_during_a_failed_loads_cleanup_shares_its_refusal_and_starts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-103, WIRE-126: a request during a failed load's cleanup is refused."""
    with (
        gpu_voice_stage(
            tmp_path, monkeypatch, StageSetup(health_deadline_seconds=1.0)
        ) as stage,
        ThreadPoolExecutor() as pool,
    ):
        hold_exits(stage.cache)
        client = TestClient(stage.app())
        waits = LoadWaits(stage.runtime)
        first = _speak_in_background(pool, stage)
        (pid,) = wait_for_starts(stage.cache, 1)
        release_load(stage.cache, pid, LoadOutcome.FAILED)
        wait_for_held_exit(stage.cache, pid)
        second = _speak_in_background(pool, stage)
        waits.wait_for(2)

        health = _health(client)
        _assert_piper_and_hearing_serve(client)
        still_running = is_running(pid)
        release_exit(stage.cache, pid)
        assert_unavailable(first())
        assert_unavailable(second())

    assert still_running is True
    assert health.speaking.voices[VoiceId.RYAN].ready is False
    assert stage.starts() == [pid]
    assert_reaped(pid)


@pytest.mark.parametrize("loaded_at_start", [False, True])
@pytest.mark.parametrize("death", ["killed while idle", "failed synthesis"])
def test_a_server_that_dies_after_it_was_ready_turns_its_voice_unready_and_reloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    death: str,
    *,
    loaded_at_start: bool,
) -> None:
    """WIRE-103, WIRE-126, WIRE-143: a server that dies turns its voice unready."""
    fatal = threading.Event()
    with gpu_voice_stage(
        tmp_path,
        monkeypatch,
        StageSetup("normal", started=False),
        load_gpu_voices_at_start=loaded_at_start,
    ) as stage:
        stage.runtime.set_fatal_callback(fatal.set)
        stage.runtime.load()
        client = TestClient(stage.app(), raise_server_exceptions=False)
        _assert_spoken_at(
            post_speech(client, speak_body(VoiceId.RYAN)), QWEN_SAMPLE_RATE
        )
        (first,) = stage.starts()
        if death == "killed while idle":
            os.kill(first, signal.SIGKILL)
        else:
            post_speech(client, speak_body(VoiceId.RYAN, "refused"))
        wait_until(
            lambda: not _health(client).speaking.voices[VoiceId.RYAN].ready,
            within=SERVER_WAIT_SECONDS,
            waited_for="the voice still reports ready",
        )

        _assert_spoken_at(
            post_speech(client, speak_body(VoiceId.RYAN)), QWEN_SAMPLE_RATE
        )

    _, _reloaded = stage.starts()
    assert_reaped(first)
    assert fatal.is_set() is False


def test_a_crash_mid_synthesis_refuses_the_waiter_after_its_lease_and_the_next_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-103: a crash mid synthesis refuses the waiter."""

    async def scenario(
        stage: GpuVoiceStage,
    ) -> tuple[object, SpeakCall, list[int], bool]:
        app = stage.app()
        warm = SpeakCall(app, speak_body(VoiceId.RYAN))
        await warm.finish()
        (pid,) = stage.starts()
        streaming = SpeakCall(app, speak_body(VoiceId.RYAN, "wait-disconnect"))
        assert await streaming.status() == HTTPStatus.OK
        queued = gate_acquisition_began(stage.runtime, VoiceId.RYAN)
        waiting = SpeakCall(app, speak_body(VoiceId.RYAN))
        await queued.wait()
        os.kill(pid, signal.SIGKILL)
        (streamed,) = await asyncio.gather(streaming.task, return_exceptions=True)
        await waiting.finish()
        free = gate_is_free(stage.runtime, VoiceId.RYAN)
        later = [
            SpeakCall(app, speak_body(voice))
            for voice in (VoiceId.THORSTEN, VoiceId.RYAN)
        ]
        for call in later:
            await call.finish()
        return streamed, waiting, [call.status_code for call in later], free

    with gpu_voice_stage(tmp_path, monkeypatch, _SERVING) as stage:
        streamed, waiting, statuses, free = asyncio.run(scenario(stage))

    assert isinstance(streamed, Exception)
    assert_call_refusal(
        waiting, HTTPStatus.SERVICE_UNAVAILABLE, RefusalCode.UNAVAILABLE, "voice"
    )
    assert free is True
    assert statuses == [HTTPStatus.OK, HTTPStatus.OK]
    _crashed, _reloaded = stage.starts()


@pytest.mark.parametrize("missing", ["weights", "entrypoint"])
def test_an_offered_voice_whose_files_are_missing_is_refused_and_named_in_the_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    missing: str,
) -> None:
    """WIRE-103, WIRE-126: an offered voice whose files are missing is refused."""
    with gpu_voice_stage(
        tmp_path, monkeypatch, StageSetup("normal", qwen_installed=missing != "weights")
    ) as stage:
        assert stage.settings.provider_root is not None
        entrypoint = stage.settings.provider_root / "qwen/.venv/bin"
        (launcher,) = entrypoint.iterdir()
        if missing == "entrypoint":
            launcher.unlink()
        client = TestClient(stage.app())
        refused = [post_speech(client, speak_body(VoiceId.RYAN)) for _ in range(2)]
        _assert_piper_and_hearing_serve(client)
        health = _health(client)

    for response in refused:
        assert_unavailable(response)
    assert stage.starts() == []
    assert health.speaking.voices[VoiceId.RYAN].ready is False
    named: tuple[str, ...] = (
        QWEN_ARTIFACTS if missing == "weights" else (launcher.name,)
    )
    logged = [
        record
        for record in caplog.records
        if record.getMessage() == "voice_files.missing"
        and log_field(record, "voice", str) == VoiceId.RYAN.value
    ]
    assert logged
    assert all(log_field(record, "reason", str) == "not_installed" for record in logged)
    assert all(
        log_field(record, "missing_file_count", int) == len(named) for record in logged
    )
    assert not any(hasattr(record, "missing_files") for record in logged)


def test_while_the_start_load_runs_no_voice_is_ready_and_every_voice_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-103, WIRE-123, WIRE-126: during the start load every voice is refused."""
    ear = _HeldEar()
    with gpu_voice_stage(
        tmp_path, monkeypatch, StageSetup("normal", hearing=ear, started=False)
    ) as stage:
        loader = threading.Thread(target=stage.runtime.load)
        loader.start()
        try:
            assert ear.loading.wait(SERVER_WAIT_SECONDS)
            client = TestClient(stage.app())
            health = _health(client)
            refused = [
                post_speech(client, speak_body(voice))
                for voice in (VoiceId.THORSTEN, VoiceId.RYAN)
            ]
        finally:
            ear.release_load.set()
            loader.join(SERVER_WAIT_SECONDS)

    assert health.speaking.ready is False
    assert not any(voice.ready for voice in health.speaking.voices.values())
    for response in refused:
        assert_unavailable(response)
    assert stage.starts() == []


class _HeldEar(FakeHearing):
    """An ear whose load waits for the test, so the start load stays running."""

    def __init__(self) -> None:
        super().__init__()
        self.loading = threading.Event()
        self.release_load = threading.Event()

    def load(self) -> None:
        self.loading.set()
        assert self.release_load.wait(SERVER_WAIT_SECONDS)


def test_once_shutdown_begins_health_and_the_refusal_agree_that_no_voice_is_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-103, WIRE-126: after shutdown began no voice is ready or served."""
    with gpu_voice_stage(tmp_path, monkeypatch, _SERVING) as stage:
        client = TestClient(stage.app())
        _assert_spoken_at(
            post_speech(client, speak_body(VoiceId.RYAN)), QWEN_SAMPLE_RATE
        )
        stage.runtime.begin_shutdown()
        health = _health(client)
        refused = [
            post_speech(client, speak_body(voice))
            for voice in (VoiceId.THORSTEN, VoiceId.RYAN)
        ]

    assert health.speaking.ready is False
    assert not any(voice.ready for voice in health.speaking.voices.values())
    for response in refused:
        assert_unavailable(response)


def test_a_loaded_gpu_voice_stays_loaded_and_no_route_lists_voices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WIRE-126, WIRE-130: a loaded GPU voice stays loaded and no route lists voices."""
    with gpu_voice_stage(tmp_path, monkeypatch, _SERVING) as stage:
        client = TestClient(stage.app())
        _assert_spoken_at(
            post_speech(client, speak_body(VoiceId.RYAN)), QWEN_SAMPLE_RATE
        )
        listed = client.get("/v1/voices", headers=valid_headers())
        health = _health(client)
        _assert_spoken_at(
            post_speech(client, speak_body(VoiceId.RYAN)), QWEN_SAMPLE_RATE
        )
        (pid,) = stage.starts()
        running = is_running(pid)

    assert_refusal(listed, HTTPStatus.NOT_FOUND, RefusalCode.NOT_FOUND, None)
    assert health.speaking.voices[VoiceId.RYAN].ready is True
    assert running is True
