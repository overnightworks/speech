"""The hearing proofs' German clip is made through the speak route of a served voice."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

import hearing_figures as figures
import prove_hearing
import voice_lines
from speech_service.voices import piper_voice_paths
from tests.support.fakes_support import FakeSpeaking
from tests.support.hearing_service_support import service_of
from tests.support.piper_support import install_fake_piper
from tests.support.speak_support import speaking_runtime
from tests.support.transcription_support import NEIN_DANKE, VoiceWithDurationNoise
from wav_audio import pcm_from_wav

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    import hearing_client
    from proof_identity import ProofIdentity
    from proof_minting import Minting

SPEECH_RATE, SPEECH_PCM = pcm_from_wav(NEIN_DANKE.read_bytes())


class SpeakingARecording(FakeSpeaking):
    """A voice that says the recorded German speech for any text."""

    sample_rate = SPEECH_RATE

    def pcm_chunks(
        self, text: str, language: str, instructions: str | None = None
    ) -> Generator[bytes]:
        """The recording in one chunk, whatever the request."""
        del text, language, instructions
        yield SPEECH_PCM


async def clip_made[T](
    minting: Minting,
    identity: ProofIdentity,
    make: Callable[[hearing_client.Service], T],
) -> T:
    """The clip `make` returns for a service serving the recorded voice."""
    runtime = speaking_runtime(SpeakingARecording(), prove_hearing.PIPER_PROOF_VOICE)
    async with service_of(runtime, minting, identity) as service:
        return await asyncio.to_thread(make, service)


def german_clip(minting: Minting, identity: ProofIdentity) -> bytes:
    return asyncio.run(
        clip_made(
            minting,
            identity,
            lambda service: prove_hearing.german_clip(
                service, prove_hearing.GERMAN_LONG_TURN
            ),
        )
    )


def test_the_german_clip_joins_the_speech_of_each_sentence(
    minting: Minting, identity: ProofIdentity
) -> None:
    sentences = len(
        prove_hearing.SENTENCE_BOUNDARY.split(prove_hearing.GERMAN_LONG_TURN)
    )
    one_sentence = asyncio.run(
        clip_made(
            minting,
            identity,
            lambda service: prove_hearing.german_clip(service, "Nein, danke."),
        )
    )

    clip = german_clip(minting, identity)

    assert len(clip) == sentences * len(one_sentence)


@pytest.mark.parametrize("longer_by", [1.0, 0.0], ids=["past one clip", "one clip"])
def test_a_clip_of_a_given_length_is_exactly_that_many_seconds(
    minting: Minting, identity: ProofIdentity, longer_by: float
) -> None:
    one_clip = figures.seconds_of(german_clip(minting, identity))
    seconds = one_clip + longer_by

    clip = asyncio.run(
        clip_made(
            minting, identity, lambda service: voice_lines.clip_of(service, seconds)
        )
    )

    assert figures.seconds_of(clip) == pytest.approx(seconds, abs=1e-4)


@pytest.fixture
def english_voice_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache = tmp_path / "voices"
    cache.mkdir()
    monkeypatch.setenv("SPEECH_VOICE_CACHE", str(cache))
    return cache


@pytest.fixture
def loaded_english_voices(
    english_voice_cache: Path, monkeypatch: pytest.MonkeyPatch
) -> list[Path]:
    """The paths the fake piper loaded, with the English voice in the cache."""
    onnx, _metadata = piper_voice_paths(
        english_voice_cache, prove_hearing.ENGLISH_VOICE
    )
    onnx.touch()
    loaded: list[Path] = []

    def load(path: Path) -> VoiceWithDurationNoise:
        loaded.append(path)
        return VoiceWithDurationNoise()

    install_fake_piper(monkeypatch, load)
    return loaded


@pytest.mark.usefixtures("loaded_english_voices")
def test_both_languages_get_a_clip_that_is_one_turn(
    minting: Minting,
    identity: ProofIdentity,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clips = asyncio.run(clip_made(minting, identity, prove_hearing.make_clips))

    assert set(clips) == {language.code for language in prove_hearing.LANGUAGES}
    printed = capsys.readouterr().out.splitlines()
    measured = [line.split()[:2] for line in printed if "long_turn_clip" in line]
    assert measured == [["long_turn_clip", language.value] for language in clips]


def test_the_english_voice_is_loaded_from_the_voice_in_the_cache(
    english_voice_cache: Path, loaded_english_voices: list[Path]
) -> None:
    prove_hearing.load_english_voice()

    assert loaded_english_voices == [prove_hearing.english_voice_path()]
    assert loaded_english_voices[0].parent == english_voice_cache


def test_an_english_voice_in_the_cache_is_the_path_the_clip_loads(
    english_voice_cache: Path,
) -> None:
    onnx, _metadata = piper_voice_paths(
        english_voice_cache, prove_hearing.ENGLISH_VOICE
    )
    onnx.touch()

    assert prove_hearing.english_voice_path() == onnx


@pytest.mark.usefixtures("english_voice_cache")
def test_an_english_voice_absent_from_the_cache_names_the_fetch_command() -> None:
    with pytest.raises(SystemExit, match="fetch it with: speech-fetch-voice"):
        prove_hearing.english_voice_path()
