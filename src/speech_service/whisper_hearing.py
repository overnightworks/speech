"""WhisperHearing: the resident faster-whisper engine and its hearing from settings."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

import numpy as np

from speech_service.cuda_libs import cuda_library_dirs, prepare_cuda_libraries
from speech_service.hearing import (
    LOG_PROB_THRESHOLD,
    NO_SPEECH_THRESHOLD,
    Heard,
    Hearing,
    ResourceUnavailableError,
)
from speech_service.hearing_models import model_directory, voiced_floor
from speech_service.pcm import INT16_SCALE
from speech_service.sound_events import SoundTaggers, check_model_directory
from speech_service.voice_activity import (
    SileroDetectors,
    one_thread_session,
    open_shipped_model,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    import numpy.typing as npt
    import tokenizers
    from ctranslate2 import StorageView
    from faster_whisper.feature_extractor import FeatureExtractor
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.transcribe import TranscriptionOptions

    from speech_client.wire import Language
    from speech_service.clock import Clock
    from speech_service.config import Settings
    from speech_service.hearing_models import HearingModel
    from speech_service.voice_windows import DetectorSource, SpeechDetector

CPU_THREADS: Final = 4
_DEVICES: Final = frozenset({"cpu", "cuda"})


@dataclass(frozen=True, slots=True)
class LanguageScores:
    """The probability of each language of the allowed set, from one encoder pass."""

    allowed: Mapping[Language, float]


@dataclass(frozen=True, slots=True)
class Utterance:
    """What an identifier may read: the turn's PCM, its voiced seconds and the scores.

    The PCM is 16 kHz mono 16-bit; the voiced seconds are those of its speech windows.
    """

    pcm: bytes
    voiced_seconds: float
    scores: LanguageScores


class LanguageIdentifier(Protocol):
    """The step that names the language of a turn, before the recogniser decodes it."""

    def identify(
        self, utterance: Utterance, allowed: tuple[Language, ...]
    ) -> Language | None:
        """A language of `allowed`, or `None` when the identifier does not know.

        Called for a set of two or more.
        """


@dataclass(frozen=True, slots=True)
class ScoreIdentifier:
    """Names the set's best-scored language once the turn holds enough speech."""

    min_voiced_seconds: float

    def identify(
        self, utterance: Utterance, allowed: tuple[Language, ...]
    ) -> Language | None:
        """The language of `allowed` with the highest score, else `None`.

        `None` below `min_voiced_seconds` of voiced speech, and on a tie.
        """
        if utterance.voiced_seconds < self.min_voiced_seconds:
            return None
        scores = utterance.scores.allowed
        best = max(scores[language] for language in allowed)
        leaders = [language for language in allowed if scores[language] == best]
        return leaders[0] if len(leaders) == 1 else None


def _is_resource_failure(error: RuntimeError) -> bool:
    # CTranslate2 reports a full card only as RuntimeError text, with no error type.
    return "out of memory" in str(error).lower()


class DecodedSegment(Protocol):
    """What hearing reads of one decoded segment."""

    @property
    def text(self) -> str:
        """The words of the segment."""
        ...

    @property
    def no_speech_prob(self) -> float:
        """The probability that the segment holds no speech."""
        ...

    @property
    def avg_logprob(self) -> float:
        """The mean log probability of the segment's tokens."""
        ...


class DetectingModel[EncodedT](Protocol):
    """The CTranslate2 model beneath a loaded model."""

    @property
    def is_multilingual(self) -> bool:
        """Whether the model knows more than English."""
        ...

    def detect_language(
        self, encoder_output: EncodedT, /
    ) -> list[list[tuple[str, float]]]:
        """Each window's `("<|xx|>", p)` ranking of the languages."""
        ...


class LoadedModel[EncodedT](Protocol):
    """What hearing uses of a loaded model; `EncodedT` is one encoder pass."""

    @property
    def feature_extractor(self) -> FeatureExtractor:
        """Turns audio into the model's features."""
        ...

    @property
    def hf_tokenizer(self) -> tokenizers.Tokenizer:
        """The model's vocabulary."""
        ...

    @property
    def model(self) -> DetectingModel[EncodedT]:
        """The model that names the language."""
        ...

    def encode(self, features: npt.NDArray[np.float32], /) -> EncodedT:
        """Run the encoder over one window of features."""
        ...

    def generate_segments(
        self,
        features: npt.NDArray[np.float32],
        tokenizer: Tokenizer,
        options: TranscriptionOptions,
        /,
        *,
        log_progress: bool,
        encoder_output: EncodedT | None,
    ) -> Iterable[DecodedSegment]:
        """Decode the features, reusing the first window's pass if it is given."""
        ...


class ModelFactory[EncodedT](Protocol):
    """Loads a model from a local directory."""

    def __call__(
        self,
        path: str,
        /,
        *,
        device: str,
        compute_type: str,
        cpu_threads: int,
        local_files_only: bool,
    ) -> LoadedModel[EncodedT]:
        """The model of the files in `path`, on `device`."""
        ...


@dataclass(frozen=True, slots=True)
class HearingLibraries[EncodedT]:
    """The inference libraries' entry points that hearing needs."""

    model_factory: ModelFactory[EncodedT]
    cuda_device_count: Callable[[], int]
    cuda_library_dirs: Callable[[], list[Path]]
    detectors: DetectorSource


def installed_libraries() -> HearingLibraries[StorageView]:
    """The installed faster-whisper and CTranslate2, imported only now."""
    prepare_cuda_libraries()
    import ctranslate2
    from faster_whisper import WhisperModel

    return HearingLibraries(
        WhisperModel,
        ctranslate2.get_cuda_device_count,
        cuda_library_dirs,
        SileroDetectors(open_shipped_model),
    )


def _scores(
    ranked: list[tuple[str, float]], languages: tuple[Language, ...]
) -> LanguageScores:
    """The probabilities of `languages` out of CTranslate2's `("<|xx|>", p)` ranking."""
    probabilities = dict(ranked)
    return LanguageScores(
        {language: probabilities[f"<|{language.value}|>"] for language in languages}
    )


def _decode_options(suppress_tokens: list[int] | None) -> TranscriptionOptions:
    """The options of today's decode: greedy, one temperature, no timestamps.

    Every other field is the default of faster-whisper's own `transcribe`, except
    its skip of a window as no speech, which `_heard` applies. A fresh
    object for every decode, because `generate_segments` rewrites its clip timestamps.
    """
    from faster_whisper.transcribe import TranscriptionOptions

    return TranscriptionOptions(
        beam_size=1,
        best_of=5,
        patience=1,
        length_penalty=1,
        repetition_penalty=1,
        no_repeat_ngram_size=0,
        log_prob_threshold=LOG_PROB_THRESHOLD,
        no_speech_threshold=None,
        compression_ratio_threshold=2.4,
        condition_on_previous_text=False,
        prompt_reset_on_temperature=0.5,
        temperatures=[0.0],
        initial_prompt=None,
        prefix=None,
        suppress_blank=True,
        suppress_tokens=suppress_tokens,
        without_timestamps=True,
        max_initial_timestamp=1.0,
        word_timestamps=False,
        prepend_punctuations="\"'\u201c\u00bf([{-",
        append_punctuations="\"'.\u3002,\uff0c!\uff01?\uff1f:\uff1a\u201d)]}\u3001",
        multilingual=False,
        max_new_tokens=None,
        clip_timestamps="0",
        hallucination_silence_threshold=None,
        hotwords=None,
    )


def _is_no_speech(segment: DecodedSegment) -> bool:
    return (
        segment.no_speech_prob > NO_SPEECH_THRESHOLD
        and segment.avg_logprob <= LOG_PROB_THRESHOLD
    )


def _heard(segments: Iterable[DecodedSegment], language: Language) -> Heard:
    """The words of the segments that are speech, with the first segment's measures."""
    measured = list(segments)
    if not measured:
        return Heard("", language)
    words = "".join(segment.text for segment in measured if not _is_no_speech(segment))
    first = measured[0]
    return Heard(words.strip(), language, first.no_speech_prob, first.avg_logprob)


class WhisperHearing[EncodedT]:
    """One faster-whisper model, loaded once from local files and held."""

    def __init__(
        self,
        model: HearingModel,
        directory: Path,
        device: str,
        identifier: LanguageIdentifier,
        libraries: Callable[[], HearingLibraries[EncodedT]] = installed_libraries,
    ) -> None:
        """Remember the model, where its files are and the device it will occupy.

        `identifier` names the language of a turn when the set holds two or more.

        Raises `ValueError` for a device other than `cpu` or `cuda`.
        """
        if device not in _DEVICES:
            message = (
                f"SPEECH_DEVICE={device} is not a device hearing runs on: cpu or cuda"
            )
            raise ValueError(message)
        self.model_name = model.value
        self._directory = directory
        self._cuda = device == "cuda"
        self._identifier = identifier
        self._libraries = libraries
        self._model: LoadedModel[EncodedT] | None = None
        self._detectors: DetectorSource | None = None

    def load(self) -> None:
        """Load the CTranslate2 weights from the local directory, never the network."""
        libraries = self._libraries()
        if self._cuda:
            if libraries.cuda_device_count() == 0:
                message = "no CUDA device"
                raise ResourceUnavailableError(message)
            if not libraries.cuda_library_dirs():
                message = "the gpu extra is not installed: CUDA libraries are missing"
                raise ResourceUnavailableError(message)
        try:
            self._model = libraries.model_factory(
                str(self._directory),
                device="cuda" if self._cuda else "cpu",
                compute_type="float16" if self._cuda else "int8",
                cpu_threads=CPU_THREADS,
                local_files_only=True,
            )
        except RuntimeError as error:
            if _is_resource_failure(error):
                message = "the card is full"
                raise ResourceUnavailableError(message) from None
            raise
        libraries.detectors.load()
        self._detectors = libraries.detectors

    def open_detector(self) -> SpeechDetector:
        """A detector at the start of one live session's audio."""
        if self._detectors is None:
            message = "hearing model is not loaded"
            raise RuntimeError(message)
        return self._detectors.open()

    def transcribe(
        self,
        pcm: bytes,
        languages: tuple[Language, ...],
        voiced_seconds: float = 0.0,
    ) -> Heard:
        """The recognised words and their language; the same audio gives the same text.

        A set of two or more encodes the first window once; the identifier chooses
        from that pass and the decode reuses its output. A window that is no speech
        by its measures adds no words.
        """
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import (
            get_suppressed_tokens,
        )

        model = self._model
        if model is None:
            message = "hearing model is not loaded"
            raise RuntimeError(message)
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / INT16_SCALE
        features = model.feature_extractor(audio)
        encoder_output = None
        language = languages[0]
        if len(languages) > 1:
            # The first window `generate_segments` would encode shares this pass.
            window = min(model.feature_extractor.nb_max_frames, features.shape[-1] - 1)
            encoder_output = model.encode(pad_or_trim(features[:, :window]))
            ranked = model.model.detect_language(encoder_output)[0]
            scores = _scores(ranked, languages)
            known = self._identifier.identify(
                Utterance(pcm, voiced_seconds, scores), languages
            )
            language = known or language
        tokenizer = Tokenizer(
            model.hf_tokenizer,
            model.model.is_multilingual,
            task="transcribe",
            language=language.value,
        )
        options = _decode_options(get_suppressed_tokens(tokenizer, (-1,)))
        segments = model.generate_segments(
            features,
            tokenizer,
            options,
            log_progress=False,
            encoder_output=encoder_output,
        )
        return _heard(segments, language)

    def close(self) -> None:
        """Drop the model so its memory is freed."""
        self._model = None
        if self._detectors is not None:
            self._detectors.close()
            self._detectors = None
        gc.collect()


def hearing_from_settings(settings: Settings, clock: Clock) -> Hearing:
    """Hearing for the configured model, or none; a missing model raises at once.

    The sound model is checked after the hearing model, and only with sound events on.
    """
    if settings.hearing_model is None:
        return Hearing(None, clock)
    directory = model_directory(settings.hearing_model, settings.huggingface_cache)
    sounds = None
    if settings.sound_events:
        check_model_directory(settings.sound_model_directory)
        sounds = SoundTaggers(settings.sound_model_directory, one_thread_session)
    identifier = ScoreIdentifier(voiced_floor(settings.hearing_model))
    whisper = WhisperHearing(
        settings.hearing_model, directory, settings.device, identifier
    )
    return Hearing(whisper, clock, sounds=sounds)
