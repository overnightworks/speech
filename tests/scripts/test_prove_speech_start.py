"""The proof's service starts from the checkout on its own identity and ends with it."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import proof_runtime
import prove_hearing
import prove_speech
from shipped_catalogue import ON_DEMAND_VOICES, PIPER_VOICES
from speech_service.hearing_models import HearingModel, fetch_model
from speech_service.voices import piper_voice_paths
from tests.support.gpu_voice_support import RECORDING_PIPER
from tests.support.hearing_service_support import service_at
from tests.support.transcription_support import write_snapshot

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from speech_client.wire import VoiceId

SCRIPTS = Path(prove_speech.__file__).parent


@pytest.fixture
def piper_beside_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The service finds fake Piper voice files, and a fake `piper_tts` module."""
    modules = tmp_path / "modules"
    modules.mkdir()
    (modules / "piper_tts.py").write_text(RECORDING_PIPER, encoding="utf-8")
    voice_cache = tmp_path / "voices"
    voice_cache.mkdir()
    for voice in PIPER_VOICES:
        for path in piper_voice_paths(voice_cache, voice.value):
            path.touch()
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(modules), str(SCRIPTS)]))
    monkeypatch.setenv("SPEECH_VOICE_CACHE", str(voice_cache))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))


@pytest.mark.usefixtures("piper_beside_the_checkout")
def test_the_proofs_service_starts_on_its_own_identity_and_leaves_no_process() -> None:
    start = proof_runtime.Start(set(PIPER_VOICES), print, device="cpu")

    with proof_runtime.started_speech(start) as started:
        service = started.service
        pid = service.running.pid
        directory = started.work_directory
        offered = set(service.running.health.speaking.voices)
        # The fake voice cannot synthesise, so a request its caller identity passes
        # ends in the aborted body; a refused identity ends in its status.
        with pytest.raises(SystemExit, match="speak body ended before it was complete"):
            proof_runtime.speak_measured(
                service.base_url, "Hallo", PIPER_VOICES[0], service.minting
            )

        assert offered == set(PIPER_VOICES)
        assert Path(f"/proc/{pid}").is_dir()

    assert not directory.exists()
    assert not Path(f"/proc/{pid}").exists()


SPEAKING_PIPER = """
from types import SimpleNamespace


CHUNK = SimpleNamespace(audio_int16_bytes=bytes(4410))


class PiperVoice:
    @staticmethod
    def load(_path, **_options):
        return SimpleNamespace(
            config=SimpleNamespace(sample_rate=22050),
            synthesize=lambda *_a, **_k: [CHUNK],
        )
"""


@pytest.mark.usefixtures("piper_beside_the_checkout")
def test_a_hearing_model_missing_from_the_cache_ends_the_start_when_the_service_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPEECH_HUGGINGFACE_CACHE", str(tmp_path / "empty-cache"))

    with (
        pytest.raises(SystemExit, match="service exited with status"),
        prove_hearing.hearing_service(
            "cpu", HearingModel.SMALL.value, proof_runtime.PIPER_PROOF_VOICE
        ),
    ):
        pass


@pytest.mark.usefixtures("piper_beside_the_checkout")
def test_a_hearing_service_without_a_card_is_started_once_its_voice_speaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "hearing-cache"
    fetch_model(HearingModel.SMALL, cache, write_snapshot)
    monkeypatch.setenv("SPEECH_HUGGINGFACE_CACHE", str(cache))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    (tmp_path / "modules" / "piper_tts.py").write_text(SPEAKING_PIPER, encoding="utf-8")

    with prove_hearing.hearing_service(
        "cuda", HearingModel.SMALL.value, proof_runtime.PIPER_PROOF_VOICE
    ) as service:
        health = service.running.health

    assert (health.speaking.ready, health.hearing.ready) == (True, False)


@pytest.mark.parametrize(
    "voice",
    [proof_runtime.PIPER_PROOF_VOICE, ON_DEMAND_VOICES[0]],
    ids=["piper", "on-demand"],
)
def test_the_hearing_service_offers_the_voice_it_speaks_beside_the_piper_proof_voice(
    voice: VoiceId,
) -> None:
    starts: list[proof_runtime.Start] = []

    def serve(
        start: proof_runtime.Start,
    ) -> contextlib.AbstractContextManager[proof_runtime.Started]:
        starts.append(start)
        return contextlib.nullcontext(
            proof_runtime.Started(service_at(), {}, SCRIPTS, SCRIPTS)
        )

    with prove_hearing.hearing_service("cpu", HearingModel.SMALL.value, voice, serve):
        pass

    (start,) = starts
    assert set(start.offered) == {proof_runtime.PIPER_PROOF_VOICE, voice}
