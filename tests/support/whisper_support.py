"""A stand-in for faster-whisper's model at the surface the hearing adapter touches."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from faster_whisper.feature_extractor import FeatureExtractor
from tokenizers import Tokenizer as Vocabulary
from tokenizers.models import WordLevel

from speech_service.voice_activity import SileroDetectors, open_shipped_model
from speech_service.whisper_hearing import HearingLibraries

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt
    from faster_whisper.tokenizer import Tokenizer
    from faster_whisper.transcribe import TranscriptionOptions

    from speech_service.voice_windows import DetectorSource

DEFAULT_PROBABILITIES = {"de": 0.7, "en": 0.2, "fr": 0.1}


@dataclass(frozen=True, slots=True)
class Segment:
    """One decoded segment, by default a confident one."""

    text: str
    no_speech_prob: float = 0.01
    avg_logprob: float = -0.2


@dataclass(frozen=True, slots=True)
class EncoderOutput:
    """What `encode` returned for its `number`-th call."""

    number: int


@dataclass(frozen=True, slots=True)
class Decode:
    """The arguments of one `generate_segments` call."""

    features: npt.NDArray[np.float32]
    tokenizer: Tokenizer
    options: TranscriptionOptions
    log_progress: object
    encoder_output: EncoderOutput | None

    @property
    def language_code(self) -> str:
        """The language the decode's prompt names."""
        return self.tokenizer.language_code


def _vocabulary() -> Vocabulary:
    """The tokens a decode's prompt names; every other text is the unknown token."""
    tokens = [
        "<unk>",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|transcribe|>",
        "<|translate|>",
        "<|startoflm|>",
        "<|startofprev|>",
        "<|nospeech|>",
        "<|notimestamps|>",
        "<|de|>",
        "<|en|>",
    ]
    ids = {token: number for number, token in enumerate(tokens)}
    return Vocabulary(WordLevel(ids, unk_token=tokens[0]))


class StandInWhisper:
    """The factory and the model in one: it records how it was built and used.

    The model's attributes are the ones `WhisperModel.transcribe` and the adapter
    read; the feature extractor is the library's own.
    """

    is_multilingual = True

    def __init__(self) -> None:
        """Start unbuilt, with the default language probabilities."""
        self.built: list[dict[str, object]] = []
        self.failure: RuntimeError | None = None
        self.detectors: DetectorSource = SileroDetectors(open_shipped_model)
        self.probabilities = dict(DEFAULT_PROBABILITIES)
        self.segments = [Segment(" Guten"), Segment(" Tag ")]
        self.encodes: list[npt.NDArray[np.float32]] = []
        self.detections: list[EncoderOutput] = []
        self.decodes: list[Decode] = []
        self.logger = logging.getLogger("faster_whisper")
        self.feature_extractor = FeatureExtractor()
        self.hf_tokenizer = _vocabulary()
        self.model = self

    def libraries(
        self, cuda_devices: int = 0, cuda_library_dirs: list[Path] | None = None
    ) -> HearingLibraries[EncoderOutput]:
        """The library entry points, with this stand-in as the model factory."""
        return HearingLibraries(
            self, lambda: cuda_devices, lambda: cuda_library_dirs or [], self.detectors
        )

    def __call__(self, path: str, **options: object) -> Self:
        """Build the model, or raise the failure the test set."""
        if self.failure is not None:
            raise self.failure
        self.built.append({"path": path, **options})
        return self

    def encode(self, features: npt.NDArray[np.float32]) -> EncoderOutput:
        """Count the encoder pass and hand back its numbered output."""
        self.encodes.append(features)
        return EncoderOutput(len(self.encodes))

    def detect_language(
        self, encoder_output: EncoderOutput
    ) -> list[list[tuple[str, float]]]:
        """The scripted probabilities, highest first, as CTranslate2 ranks them."""
        self.detections.append(encoder_output)
        ranked = sorted(self.probabilities.items(), key=lambda item: -item[1])
        return [[(f"<|{code}|>", probability) for code, probability in ranked]]

    def generate_segments(
        self,
        features: npt.NDArray[np.float32],
        tokenizer: Tokenizer,
        options: TranscriptionOptions,
        log_progress: object,
        encoder_output: EncoderOutput | None = None,
    ) -> list[Segment]:
        """Record the decode and answer the fixed text."""
        self.decodes.append(
            Decode(features, tokenizer, options, log_progress, encoder_output)
        )
        return self.segments
