"""The speaking engines the runtime builds: the local Piper voice and the providers."""

from pathlib import Path
from typing import TYPE_CHECKING, override

import numpy as np
import pytest
from speech_provider_contract import QWEN_MODEL_ID, QWEN_SAMPLE_RATE

from shipped_catalogue import CATALOGUE, PIPER_VOICES
from speech_client.wire import (
    SentenceMarks,
    Sound,
    VoiceId,
    Word,
)
from speech_service.catalogue import Engine
from speech_service.config import Settings
from speech_service.espeak_marks import (
    EspeakEvent,
    EspeakEvents,
    EventKind,
    SentencePass,
)
from speech_service.speaking import (
    PiperSpeaking,
    gives_marks,
    load_piper_voice,
    speaking_for_voice,
)
from tests.support.piper_support import install_fake_piper

if TYPE_CHECKING:
    from piper_tts import PiperVoice
    from piper_tts.config import SynthesisConfig
    from piper_tts.voice import AudioChunk

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("voice", PIPER_VOICES)
def test_every_piper_voice_constructs_its_own_local_engine(voice: VoiceId) -> None:
    engine = speaking_for_voice(Settings(), CATALOGUE[voice])

    assert isinstance(engine, PiperSpeaking)
    assert engine.model_name == voice.value


@pytest.mark.parametrize(
    "voice",
    [
        v
        for v, entry in CATALOGUE.items()
        if entry.engine is Engine.QWEN3_TTS_CUSTOMVOICE
    ],
)
def test_every_qwen_voice_constructs_the_complete_waveform_voice(
    voice: VoiceId,
) -> None:
    engine = speaking_for_voice(Settings(device="cuda"), CATALOGUE[voice])

    assert engine.model_name == QWEN_MODEL_ID
    assert engine.sample_rate == QWEN_SAMPLE_RATE


def test_piper_load_requires_local_onnx_and_metadata(tmp_path: Path) -> None:
    loaded: list[Path] = []

    def load_voice(onnx: Path) -> PiperVoice:
        loaded.append(onnx)
        voice, _asked = a_stub_voice()
        return voice

    engine = PiperSpeaking(
        "local-voice",
        tmp_path,
        load_voice=load_voice,
        load_events=lambda _voice: None,
    )

    with pytest.raises(FileNotFoundError):
        engine.load()
    (tmp_path / "local-voice.onnx").touch()
    (tmp_path / "local-voice.onnx.json").touch()

    engine.load()

    assert loaded == [tmp_path / "local-voice.onnx"]
    assert engine.ready is True
    assert engine.sample_rate == SAMPLE_RATE


def test_the_piper_voice_is_loaded_with_the_alignment_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[tuple[Path, bool]] = []

    def load(path: Path, *, include_alignments: bool = False) -> object:
        loaded.append((path, include_alignments))
        return object()

    install_fake_piper(monkeypatch, load)

    load_piper_voice(tmp_path / "local-voice.onnx")

    assert loaded == [(tmp_path / "local-voice.onnx", True)]


SENTENCE_SAMPLES = 400
SAMPLE_RATE = 1_000


def a_chunk(phonemes: list[str]) -> AudioChunk:
    """What Piper yields for one sentence of `phonemes`: 100 samples per token."""
    from piper_tts.voice import AudioChunk, PhonemeAlignment

    alignments = [
        PhonemeAlignment(phoneme="", phoneme_ids=[], num_samples=100)
        for _ in range(len(phonemes) + 2)
    ]
    return AudioChunk(
        sample_rate=SAMPLE_RATE,
        sample_width=2,
        sample_channels=1,
        audio_float_array=np.zeros(SENTENCE_SAMPLES, dtype=np.float32),
        phonemes=phonemes,
        phoneme_ids=[],
        phoneme_alignments=alignments,
    )


def a_stub_voice() -> tuple[PiperVoice, list[bool]]:
    """A voice that speaks two sentences, and whether each ask wanted alignments."""
    from onnxruntime import InferenceSession
    from piper_tts import PiperVoice
    from piper_tts.config import PhonemeType, PiperConfig

    asked_for_alignments: list[bool] = []

    class NoSession(InferenceSession):
        def __init__(self) -> None:
            """Load nothing."""

    class StubVoice(PiperVoice):
        @override
        def synthesize(
            self,
            text: str,
            syn_config: SynthesisConfig | None = None,
            include_alignments: bool = False,
        ) -> list[AudioChunk]:
            """Two sentences, `Ja` each."""
            del text
            assert syn_config is None
            asked_for_alignments.append(include_alignments)
            return [a_chunk(["j", "a", "."]), a_chunk(["j", "a", "."])]

    config = PiperConfig(
        num_symbols=0,
        num_speakers=1,
        sample_rate=SAMPLE_RATE,
        espeak_voice="de",
        phoneme_id_map={},
        phoneme_type=PhonemeType.ESPEAK,
    )
    return StubVoice(session=NoSession(), config=config), asked_for_alignments


class StubEvents(EspeakEvents):
    """The passes espeak would give for `Ja. Ja.`."""

    def __init__(self) -> None:
        """Need no bridge: the passes are written here."""

    def read(self, text: str, espeak_voice: str, start: int) -> SentencePass:
        """The pass of the sentence at `start`."""
        assert (text, espeak_voice) == ("Ja. Ja.", "de")
        events = (
            EspeakEvent(EventKind.WORD, start),
            EspeakEvent(EventKind.PHONEME, start, "ja"),
        )
        return SentencePass(events, 5 if start == 1 else None)


def a_loaded_engine(
    tmp_path: Path, events: StubEvents | None
) -> tuple[PiperSpeaking, list[bool]]:
    voice, asked_for_alignments = a_stub_voice()
    (tmp_path / "local-voice.onnx").touch()
    (tmp_path / "local-voice.onnx.json").touch()
    engine = PiperSpeaking(
        "local-voice",
        tmp_path,
        load_voice=lambda _onnx: voice,
        load_events=lambda _voice: events,
    )
    engine.load()
    return engine, asked_for_alignments


@pytest.mark.parametrize("passes", [True, False])
def test_a_piper_voice_gives_marks_exactly_when_its_load_check_passed(
    tmp_path: Path, *, passes: bool
) -> None:
    """WIRE-122, WIRE-156: `gives_marks` is true only after the load check."""
    engine, _voice = a_loaded_engine(tmp_path, StubEvents() if passes else None)

    assert gives_marks(engine).words is passes
    assert gives_marks(engine).sounds is passes


def test_a_voice_that_is_not_loaded_gives_no_marks() -> None:
    engine = PiperSpeaking("local-voice", Path())

    assert gives_marks(engine).words is False


def test_a_piper_sentence_is_its_audio_then_its_marks_on_one_clock(
    tmp_path: Path,
) -> None:
    """WIRE-153: each sentence's marks follow its audio; times continue."""
    engine, _voice = a_loaded_engine(tmp_path, StubEvents())

    items = list(engine.marked_chunks("Ja. Ja.", "de"))

    audio_first, marks_first, audio_second, marks_second = items
    assert isinstance(audio_first, bytes)
    assert isinstance(audio_second, bytes)
    assert isinstance(marks_first, SentenceMarks)
    assert isinstance(marks_second, SentenceMarks)
    assert [mark.words for mark in (marks_first, marks_second)] == [
        (Word(text="Ja", start_char=0, end_char=2, start=0.1, end=0.3),),
        (Word(text="Ja", start_char=4, end_char=6, start=0.5, end=0.7),),
    ]
    assert [mark.sounds for mark in (marks_first, marks_second)] == [
        (Sound(ipa="j", start=0.1, end=0.2), Sound(ipa="a", start=0.2, end=0.3)),
        (Sound(ipa="j", start=0.5, end=0.6), Sound(ipa="a", start=0.6, end=0.7)),
    ]


def test_a_piper_voice_whose_words_are_off_still_marks_each_sentence_as_null(
    tmp_path: Path,
) -> None:
    """WIRE-152: one marks event per sentence; a kind not given is `null`."""
    engine, _voice = a_loaded_engine(tmp_path, None)

    items = list(engine.marked_chunks("Ja. Ja.", "de"))

    assert [type(item) for item in items] == [bytes, SentenceMarks] * 2
    assert items[1] == items[3] == SentenceMarks()


def test_the_plain_audio_asks_piper_for_no_alignment(tmp_path: Path) -> None:
    """The audio path pays nothing for marks: no alignment, no espeak pass."""
    engine, asked_for_alignments = a_loaded_engine(tmp_path, StubEvents())

    list(engine.pcm_chunks("Ja. Ja.", "de"))
    list(engine.marked_chunks("Ja. Ja.", "de"))

    assert asked_for_alignments == [False, True]


def test_a_voice_that_is_not_loaded_cannot_speak_with_marks() -> None:
    chunks = PiperSpeaking("local-voice", Path()).marked_chunks("Ja.", "de")

    with pytest.raises(RuntimeError):
        next(chunks)
