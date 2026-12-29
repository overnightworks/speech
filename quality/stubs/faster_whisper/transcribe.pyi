from collections.abc import Iterable
from dataclasses import dataclass

from faster_whisper.tokenizer import Tokenizer

class Segment:
    text: str
    avg_logprob: float
    no_speech_prob: float

@dataclass
class TranscriptionOptions:
    beam_size: int
    best_of: int
    patience: float
    length_penalty: float
    repetition_penalty: float
    no_repeat_ngram_size: int
    log_prob_threshold: float | None
    no_speech_threshold: float | None
    compression_ratio_threshold: float | None
    condition_on_previous_text: bool
    prompt_reset_on_temperature: float
    temperatures: list[float]
    initial_prompt: str | Iterable[int] | None
    prefix: str | None
    suppress_blank: bool
    suppress_tokens: list[int] | None
    without_timestamps: bool
    max_initial_timestamp: float
    word_timestamps: bool
    prepend_punctuations: str
    append_punctuations: str
    multilingual: bool
    max_new_tokens: int | None
    clip_timestamps: str | list[float]
    hallucination_silence_threshold: float | None
    hotwords: str | None

def get_suppressed_tokens(
    tokenizer: Tokenizer, suppress_tokens: tuple[int]
) -> list[int] | None: ...

class WhisperModel:
    def __init__(
        self,
        model_size_or_path: str,
        device: str = "auto",
        *,
        compute_type: str = "default",
        cpu_threads: int = 0,
        local_files_only: bool = False,
    ) -> None: ...
