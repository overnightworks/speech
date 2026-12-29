"""The marked speaking stream, against the fake and against a raw listener.

The audio, its marks and its cut are the fake's cases: answers the wire allows.
Every other case is a raw listener's: an answer the real service never sends.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import pytest

from packages.client.tests.support.http_support import chunk, head
from speech_client import speak as speak_module
from speech_client.speak import (
    CallerTokens,
    Cut,
    Finished,
    Malformed,
    OverCap,
    PastDeadline,
    SentenceMarks,
    Sound,
    SpeakingBounds,
    Speech,
    SpokenChunk,
    Word,
    speak_stream,
)
from speech_client.testing import (
    SAMPLE_RATE,
    AudioAnswer,
    FakeSpeechService,
    Sentence,
    health_offering,
)
from speech_client.voice_preference import (
    SpeechWithPreference,
    VoiceChosen,
    speak_stream_with_preference,
)
from speech_client.wav_head import wav_header
from speech_client.wire import (
    AudioEventType,
    StreamFormat,
    VoiceId,
    audio_delta_event,
    audio_event,
    marks_event,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from speech_client.speak import MarkedStreamItem
    from speech_client.voice_preference import MarkedPreferenceStreamItem
    from support.listener_support import RawListener

SPEECH = Speech("Hallo", VoiceId.THORSTEN)
TOKENS = CallerTokens("workload-token", "person-token")


@dataclass(frozen=True)
class Scenario:
    """One marked answer's text, audio and word, with their events and streams."""

    deadline_seconds: float = 30.0
    cap_bytes: int = 1024 * 1024
    text: str = SPEECH.text
    pcm: bytes = b"\x01\x00" * 64
    word: Word = field(
        default_factory=lambda: Word(
            text="Hallo", start_char=0, end_char=5, start=0.0, end=0.002
        )
    )

    @property
    def wav(self) -> bytes:
        """The WAV the answer carries."""
        return wav_header(SAMPLE_RATE) + self.pcm

    @property
    def wav_chunk(self) -> SpokenChunk:
        """The item of the whole `wav`."""
        return SpokenChunk(self.wav, self.pcm, SAMPLE_RATE)

    @property
    def pcm_chunk(self) -> SpokenChunk:
        """The item of a further `pcm`."""
        return SpokenChunk(self.pcm, self.pcm, SAMPLE_RATE)

    @property
    def first_marks(self) -> SentenceMarks:
        """The marks of the first of two sentences."""
        return SentenceMarks(words=(self.word,))

    @property
    def second_marks(self) -> SentenceMarks:
        """The marks of the second of two sentences."""
        return SentenceMarks(words=())

    def two_sentences(
        self, *, cut: bool = False, held_before: int | None = None
    ) -> AudioAnswer:
        """A fake answer of the WAV's sentence and one more of bare audio."""
        return AudioAnswer(
            Sentence((self.wav,), self.first_marks),
            Sentence((self.pcm,), self.second_marks),
            cut=cut,
            held_before=held_before,
        )

    @property
    def done(self) -> bytes:
        """The last event."""
        return audio_event(AudioEventType.DONE)

    def answer(
        self,
        *events: bytes,
        media_type: str = "text/event-stream",
    ) -> bytes:
        """A chunked 200 whose chunks are `events`."""
        opening = head(
            "200 OK", f"Content-Type: {media_type}", "Transfer-Encoding: chunked"
        )
        return opening + b"".join(map(chunk, events)) + chunk(b"")

    def delta(self, audio: bytes) -> bytes:
        """An audio event of `audio`."""
        return audio_delta_event(audio)

    def marks(self, *words: Word) -> bytes:
        """A marks event of `words` and no sounds."""
        return marks_event(SentenceMarks(words=words))

    def stream(
        self, base_url: str, *, cap_bytes: int | None = None
    ) -> list[MarkedStreamItem]:
        """Every item of the sse stream read from `base_url`."""
        return list(
            speak_stream(
                SpeakingBounds(
                    base_url,
                    self.deadline_seconds,
                    self.cap_bytes if cap_bytes is None else cap_bytes,
                ),
                replace(SPEECH, text=self.text),
                TOKENS,
                stream_format=StreamFormat.SSE,
            )
        )

    def stream_with_preference(self, base_url: str) -> list[MarkedPreferenceStreamItem]:
        """Every item of the sse stream of a preference for `SPEECH`'s voice."""
        return list(
            speak_stream_with_preference(
                SpeakingBounds(base_url, self.deadline_seconds, self.cap_bytes),
                SpeechWithPreference(self.text, (SPEECH.voice,)),
                TOKENS,
                stream_format=StreamFormat.SSE,
            )
        )


def _health_answer(voice: VoiceId) -> bytes:
    """A health that offers `voice` ready."""
    body = health_offering((voice,)).model_dump_json().encode()
    return (
        head(
            "200 OK",
            "Content-Type: application/json",
            f"Content-Length: {len(body)}",
        )
        + body
    )


# A stream, the answers it takes before the speak and its items before the audio.
_BOTH_STREAMS = [
    pytest.param(Scenario.stream, (), (), id="speak_stream"),
    pytest.param(
        Scenario.stream_with_preference,
        (_health_answer(SPEECH.voice),),
        (VoiceChosen(SPEECH.voice),),
        id="speak_stream_with_preference",
    ),
]


@pytest.fixture
def scenario() -> Scenario:
    return Scenario()


def test_the_items_are_the_audio_and_the_marks_in_arrival_order_then_finished(
    scenario: Scenario,
) -> None:
    wav = scenario.wav
    first = SentenceMarks(words=(scenario.word,))
    second = SentenceMarks(words=())

    with FakeSpeechService() as fake:
        fake.answer_speech(
            AudioAnswer(
                Sentence((wav[:20], wav[20:]), first),
                Sentence((scenario.pcm,), second),
            )
        )
        items = scenario.stream(fake.origin)

    assert items == [
        scenario.wav_chunk,
        first,
        scenario.pcm_chunk,
        second,
        Finished(len(scenario.pcm) / SAMPLE_RATE),
    ]


def test_an_sse_stream_cut_after_its_second_sentence_ends_cut(
    scenario: Scenario,
) -> None:
    with FakeSpeechService() as fake:
        fake.answer_speech(scenario.two_sentences(cut=True))
        items = scenario.stream(fake.origin)

    assert items == [
        scenario.wav_chunk,
        scenario.first_marks,
        scenario.pcm_chunk,
        scenario.second_marks,
        Cut(),
    ]


def test_an_sse_stream_held_in_its_second_sentence_sends_nothing_past_the_hold(
    scenario: Scenario,
) -> None:
    """The hold counts over the events of all sentences."""
    hurried = replace(scenario, deadline_seconds=0.5)

    with FakeSpeechService() as fake:
        fake.answer_speech(scenario.two_sentences(held_before=3))
        items = hurried.stream(fake.origin)

    assert items == [
        scenario.wav_chunk,
        scenario.first_marks,
        scenario.pcm_chunk,
        PastDeadline(),
    ]


def test_an_sse_stream_held_in_its_second_sentence_goes_on_once_released(
    scenario: Scenario,
) -> None:
    with FakeSpeechService() as fake:
        fake.answer_speech(scenario.two_sentences(held_before=3))
        stream = speak_stream(
            SpeakingBounds(fake.origin, scenario.deadline_seconds, scenario.cap_bytes),
            SPEECH,
            TOKENS,
            stream_format=StreamFormat.SSE,
        )
        arrived = [next(stream), next(stream), next(stream)]
        fake.release()
        remaining = list(stream)

    assert arrived == [scenario.wav_chunk, scenario.first_marks, scenario.pcm_chunk]
    assert remaining == [
        scenario.second_marks,
        Finished(len(scenario.pcm) / SAMPLE_RATE),
    ]


def test_a_marks_item_without_words_or_sounds_holds_none(
    scenario: Scenario, raw_listener: RawListener
) -> None:
    unproven = audio_event(AudioEventType.MARKS, words=None, sounds=None)
    answer = scenario.answer(scenario.delta(scenario.wav), unproven, scenario.done)

    with raw_listener(answer) as (base_url, _):
        items = scenario.stream(base_url)

    assert SentenceMarks(words=None, sounds=None) in items


@pytest.mark.parametrize("estimated", [True, False])
def test_a_marks_item_carries_the_sounds_with_their_times(
    scenario: Scenario, raw_listener: RawListener, *, estimated: bool
) -> None:
    sound = Sound(ipa="a", start=0.0, end=0.05, estimated=estimated)
    with_sounds = audio_event(
        AudioEventType.MARKS, words=None, sounds=[sound.model_dump(mode="json")]
    )
    answer = scenario.answer(scenario.delta(scenario.wav), with_sounds, scenario.done)

    with raw_listener(answer) as (base_url, _):
        items = scenario.stream(base_url)

    assert SentenceMarks(sounds=(sound,)) in items


def test_a_sound_without_the_flag_is_not_estimated_and_is_written_without_it(
    scenario: Scenario, raw_listener: RawListener
) -> None:
    """WIRE-159: a voice's own times carry no `estimated`; the reader defaults it."""
    own_times = {"ipa": "a", "start": 0.0, "end": 0.05}
    with_sounds = audio_event(AudioEventType.MARKS, words=None, sounds=[own_times])
    answer = scenario.answer(scenario.delta(scenario.wav), with_sounds, scenario.done)

    with raw_listener(answer) as (base_url, _):
        items = scenario.stream(base_url)

    sound = Sound(ipa="a", start=0.0, end=0.05)
    assert SentenceMarks(sounds=(sound,)) in items
    assert sound.estimated is False
    assert sound.model_dump(mode="json") == own_times


def test_a_field_the_reader_does_not_know_is_ignored(
    scenario: Scenario, raw_listener: RawListener
) -> None:
    """WIRE-158: a reader ignores a field it does not know."""
    extended = audio_event(AudioEventType.DONE, usage={"tokens": 3})

    with raw_listener(scenario.answer(scenario.delta(scenario.wav), extended)) as (
        base_url,
        _,
    ):
        items = scenario.stream(base_url)

    assert isinstance(items[-1], Finished)


def test_the_request_asks_for_sse_and_the_default_request_does_not_name_it(
    scenario: Scenario, raw_listener: RawListener
) -> None:
    answer = scenario.answer(scenario.delta(scenario.wav), scenario.done)
    with raw_listener(answer) as (base_url, requests):
        scenario.stream(base_url)
    with raw_listener(answer) as (base_url, default_requests):
        list(
            speak_stream(
                SpeakingBounds(base_url, scenario.deadline_seconds, scenario.cap_bytes),
                SPEECH,
                TOKENS,
            )
        )

    asked = json.loads(requests[0].partition(b"\r\n\r\n")[2])
    default_asked = json.loads(default_requests[0].partition(b"\r\n\r\n")[2])
    assert asked["stream_format"] == StreamFormat.SSE.value
    assert "stream_format" not in default_asked


def _answering(
    build: Callable[[Scenario], bytes],
) -> Callable[[Scenario], bytes]:
    return build


@pytest.mark.parametrize(
    ("answer", "failure"),
    [
        pytest.param(
            _answering(lambda s: s.answer(s.delta(s.wav), s.marks(s.word))),
            Cut(),
            id="no-done",
        ),
        pytest.param(
            _answering(lambda s: s.answer(s.done)),
            Malformed(),
            id="done-before-any-audio",
        ),
        pytest.param(
            _answering(lambda s: s.answer(s.delta(s.wav), s.done, s.delta(s.wav))),
            Malformed(),
            id="audio-after-done",
        ),
        pytest.param(
            _answering(lambda s: s.answer(s.delta(s.wav), s.done, s.done)),
            Malformed(),
            id="a-second-done",
        ),
        pytest.param(
            _answering(lambda s: s.answer(s.marks(s.word), s.delta(s.wav), s.done)),
            Malformed(),
            id="marks-before-audio",
        ),
        pytest.param(
            _answering(lambda s: s.answer(s.delta(b"not a wav at all"), s.done)),
            Malformed(),
            id="audio-that-is-no-wav",
        ),
        pytest.param(
            _answering(
                lambda s: s.answer(s.delta(s.wav), s.done, media_type="audio/wav")
            ),
            Malformed(),
            id="not-an-event-stream",
        ),
        pytest.param(
            _answering(
                lambda s: s.answer(
                    s.delta(s.wav), b'data: {"type": "speech.audio.other"}\n\n', s.done
                )
            ),
            Malformed(),
            id="unknown-type",
        ),
        pytest.param(
            _answering(
                lambda s: s.answer(s.delta(s.wav), b"data: not json\n\n", s.done)
            ),
            Malformed(),
            id="not-json",
        ),
        pytest.param(
            _answering(
                lambda s: s.answer(s.delta(s.wav), b'{"type": "speech.audio.done"}\n\n')
            ),
            Malformed(),
            id="no-data-prefix",
        ),
        pytest.param(
            _answering(
                lambda s: s.answer(
                    s.delta(s.wav),
                    audio_event(AudioEventType.DELTA, audio="not base64!"),
                    s.done,
                )
            ),
            Malformed(),
            id="audio-that-is-not-base64",
        ),
        pytest.param(
            _answering(
                lambda s: s.answer(
                    s.delta(s.wav),
                    audio_event(
                        AudioEventType.MARKS, words=[{"text": "x"}], sounds=None
                    ),
                    s.done,
                )
            ),
            Malformed(),
            id="a-word-without-its-times",
        ),
        pytest.param(
            _answering(
                lambda s: s.answer(
                    s.delta(s.wav),
                    audio_event(
                        AudioEventType.MARKS,
                        words=None,
                        sounds=[{"ipa": "a", "start": 0, "end": 1, "estimated": "yes"}],
                    ),
                    s.done,
                )
            ),
            Malformed(),
            id="a-sound-with-a-flag-that-is-no-boolean",
        ),
        pytest.param(
            _answering(
                lambda s: s.answer(
                    s.delta(s.wav), b'data: {"type": "speech.audio.done"}\n'
                )
            ),
            Malformed(),
            id="ends-inside-an-event",
        ),
    ],
)
def test_a_stream_that_breaks_the_wire_ends_as_that_failure_and_never_finished(
    answer: Callable[[Scenario], bytes],
    failure: object,
    scenario: Scenario,
    raw_listener: RawListener,
) -> None:
    """WIRE-158: no `done` is a failure; what is no event breaks the wire."""
    with raw_listener(answer(scenario)) as (base_url, _):
        items = scenario.stream(base_url)

    assert items[-1] == failure
    assert not any(isinstance(item, Finished) for item in items)


@pytest.mark.parametrize(("stream", "earlier_answers", "opening"), _BOTH_STREAMS)
def test_a_time_that_is_no_time_ends_malformed_after_what_was_yielded(
    stream: Callable[[Scenario, str], Sequence[MarkedPreferenceStreamItem]],
    earlier_answers: tuple[bytes, ...],
    opening: tuple[VoiceChosen, ...],
    scenario: Scenario,
    raw_listener: RawListener,
) -> None:
    """WIRE-183: the audio and marks before the bad marks event are kept."""
    no_time = audio_event(
        AudioEventType.MARKS,
        words=[scenario.word.model_dump(mode="json") | {"end": -0.1}],
        sounds=None,
    )
    answer = scenario.answer(
        scenario.delta(scenario.wav),
        scenario.marks(scenario.word),
        no_time,
        scenario.done,
    )

    with raw_listener(*earlier_answers, answer) as (base_url, _):
        items = stream(scenario, base_url)

    assert items == [*opening, scenario.wav_chunk, scenario.first_marks, Malformed()]


@pytest.mark.parametrize(("stream", "earlier_answers", "_opening"), _BOTH_STREAMS)
def test_marks_before_the_header_is_whole_end_the_stream_malformed_alone(
    stream: Callable[[Scenario, str], Sequence[MarkedPreferenceStreamItem]],
    earlier_answers: tuple[bytes, ...],
    _opening: tuple[VoiceChosen, ...],
    scenario: Scenario,
    raw_listener: RawListener,
) -> None:
    """A failure before the first chunk is the only item: no voice is named."""
    answer = scenario.answer(
        scenario.delta(scenario.wav[:20]),
        scenario.marks(scenario.word),
        scenario.delta(scenario.wav[20:]),
        scenario.done,
    )

    with raw_listener(*earlier_answers, answer) as (base_url, _):
        items = stream(scenario, base_url)

    assert items == [Malformed()]


def test_an_event_that_never_ends_stops_over_the_cap(
    scenario: Scenario, raw_listener: RawListener
) -> None:
    """The reader holds no more than an event of the cap's audio can fill."""
    endless = b"data: " + b"A" * (scenario.cap_bytes // 2)

    with raw_listener(scenario.answer(endless, endless, endless, endless)) as (
        base_url,
        _,
    ):
        items = scenario.stream(base_url, cap_bytes=1024)

    assert items == [OverCap()]


def test_a_whole_event_over_the_size_of_the_cap_stops_over_the_cap(
    scenario: Scenario, raw_listener: RawListener
) -> None:
    """A whole event over the limit is refused as a partial one is."""
    padded = audio_event(AudioEventType.DONE, padding="A" * 70_000)
    answer = scenario.answer(scenario.delta(scenario.wav), padded)

    with raw_listener(answer) as (base_url, _):
        items = scenario.stream(base_url, cap_bytes=1024)

    assert items[-1] == OverCap()


def test_audio_past_the_cap_ends_over_the_cap(
    scenario: Scenario, raw_listener: RawListener
) -> None:
    wav = scenario.wav
    answer = scenario.answer(scenario.delta(wav), scenario.delta(wav), scenario.done)

    with raw_listener(answer) as (base_url, _):
        items = scenario.stream(base_url, cap_bytes=len(wav) + 1)

    assert items[-1] == OverCap()


def _word(text: str, start_char: int, end_char: int, start: float, end: float) -> Word:
    return Word(
        text=text, start_char=start_char, end_char=end_char, start=start, end=end
    )


_SOUNDS = (Sound(ipa="a", start=0.0, end=0.001),)


def _worded(*words: Word) -> SentenceMarks:
    return SentenceMarks(words=words, sounds=_SOUNDS)


_UNWORDED = SentenceMarks(words=None, sounds=_SOUNDS)

# Each sentence of an answer brings 64 samples, 2.9 ms of audio.
_TEXT = "Ja gern, nein."
_JA = _word("Ja", 0, 2, 0.0, 0.002)
_GERN = _word("gern", 3, 7, 0.003, 0.004)
_NEIN = _word("nein", 9, 13, 0.006, 0.008)


@dataclass(frozen=True)
class _Answered:
    """The sentences of an answer to `text` and how many of them keep their marks."""

    sentences: tuple[SentenceMarks, ...]
    kept: int
    text: str


def _judged(
    case: str, *sentences: SentenceMarks, kept: int, text: str = _TEXT
) -> object:
    return pytest.param(_Answered(sentences, kept, text), id=case)


@pytest.mark.parametrize(("stream", "earlier_answers", "opening"), _BOTH_STREAMS)
@pytest.mark.parametrize(
    "answered",
    [
        _judged(
            "words-that-fit",
            _worded(_JA),
            _worded(_GERN),
            _worded(_NEIN),
            kept=3,
        ),
        _judged(
            "positions-count-code-points-beyond-the-bmp",
            _worded(
                _word("\U0001f600", 0, 1, 0.0, 0.001),
                _word("Hallo", 2, 7, 0.001, 0.002),
            ),
            kept=1,
            text="\U0001f600 Hallo",
        ),
        _judged(
            "one-word-covers-several-spoken-words",
            _worded(
                _word("in the", 0, 6, 0.0, 0.001), _word("house", 7, 12, 0.001, 0.002)
            ),
            kept=1,
            text="in the house",
        ),
        _judged(
            "a-word-that-starts-where-the-word-before-ends",
            _worded(_word("5", 0, 1, 0.0, 0.001), _word("km", 1, 3, 0.001, 0.002)),
            kept=1,
            text="5km",
        ),
        _judged(
            "an-end-with-the-last-sample-received",
            _worded(_word("Ja", 0, 2, 0.0, 64 / SAMPLE_RATE)),
            kept=1,
        ),
        _judged(
            "a-span-that-starts-before-the-text",
            _worded(_word("Ja", -len(_TEXT), 2, 0.0, 0.002)),
            kept=0,
        ),
        _judged("an-empty-span", _worded(_word("", 2, 2, 0.0, 0.002)), kept=0),
        _judged(
            "a-span-that-ends-past-the-text",
            _worded(_word("nein.", 9, len(_TEXT) + 1, 0.0, 0.002)),
            kept=0,
        ),
        _judged(
            "a-text-that-is-not-its-span",
            _worded(_word("Nein", 0, 2, 0.0, 0.002)),
            kept=0,
        ),
        _judged(
            "a-span-that-starts-inside-the-word-before",
            _worded(_JA, _word("a gern", 1, 7, 0.002, 0.0025)),
            kept=0,
        ),
        _judged(
            "a-word-that-ends-as-it-starts",
            _worded(_word("Ja", 0, 2, 0.001, 0.001)),
            kept=0,
        ),
        _judged(
            "a-start-that-does-not-rise",
            _worded(
                _word("Ja", 0, 2, 0.001, 0.0015), _word("gern", 3, 7, 0.001, 0.002)
            ),
            kept=0,
        ),
        _judged(
            "an-end-that-does-not-rise",
            _worded(_JA, _word("gern", 3, 7, 0.001, 0.002)),
            kept=0,
        ),
        _judged(
            "a-start-that-does-not-rise-across-sentences",
            _worded(_JA),
            _worded(_word("gern", 3, 7, 0.0, 0.004)),
            kept=1,
        ),
        _judged(
            "an-end-that-does-not-rise-across-sentences",
            _worded(_JA),
            _worded(_word("gern", 3, 7, 0.001, 0.002)),
            kept=1,
        ),
        _judged(
            "an-end-after-the-audio-received",
            _worded(_word("Ja", 0, 2, 0.0, 0.004)),
            _worded(),
            kept=0,
        ),
        _judged(
            "a-span-named-again-by-a-later-sentence",
            _worded(_JA),
            _worded(_word("Ja", 0, 2, 0.003, 0.004)),
            kept=1,
        ),
        _judged(
            "a-break-keeps-the-sentences-before-and-none-after",
            _worded(_JA),
            _worded(_word("Nein", 3, 7, 0.003, 0.004)),
            _worded(_NEIN),
            _UNWORDED,
            kept=1,
        ),
        _judged(
            "sounds-without-words-are-kept",
            _worded(_JA),
            _UNWORDED,
            _UNWORDED,
            kept=3,
        ),
        _judged("an-empty-list-is-words", _worded(), _worded(_GERN), kept=2),
        _judged(
            "words-after-a-sentence-without-them",
            _worded(_JA),
            _UNWORDED,
            _worded(_NEIN),
            _UNWORDED,
            kept=2,
        ),
        _judged(
            "an-empty-list-after-a-sentence-without-words",
            _UNWORDED,
            _worded(),
            _UNWORDED,
            kept=1,
        ),
    ],
)
def test_marks_are_handed_out_until_the_first_sentence_whose_words_do_not_fit(
    stream: Callable[[Scenario, str], Sequence[MarkedPreferenceStreamItem]],
    earlier_answers: tuple[bytes, ...],
    opening: tuple[VoiceChosen, ...],
    answered: _Answered,
    raw_listener: RawListener,
) -> None:
    """WIRE-184, WIRE-186, WIRE-187, WIRE-188, WIRE-189, WIRE-190: the marks end."""
    scenario = Scenario(text=answered.text)
    sentences, kept = answered.sentences, answered.kept
    audio = [scenario.wav] + [scenario.pcm] * (len(sentences) - 1)
    chunks = [scenario.wav_chunk] + [scenario.pcm_chunk] * (len(sentences) - 1)
    answer = scenario.answer(
        *(
            event
            for piece, sentence in zip(audio, sentences, strict=True)
            for event in (scenario.delta(piece), marks_event(sentence))
        ),
        scenario.done,
    )

    with raw_listener(*earlier_answers, answer) as (base_url, _):
        items = stream(scenario, base_url)

    handed_out = sentences[:kept] + (SentenceMarks(),) * (len(sentences) - kept)
    assert items == [
        *opening,
        *(item for pair in zip(chunks, handed_out, strict=True) for item in pair),
        Finished(len(sentences) * len(scenario.pcm) / 2 / SAMPLE_RATE),
    ]


def test_every_marks_record_is_exported_from_the_speak_module() -> None:
    assert {"SentenceMarks", "Word", "Sound", "MarkedStreamItem"} <= set(
        speak_module.__all__
    )
