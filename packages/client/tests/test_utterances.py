"""The finished-utterance helper against a scripted browser and a scripted service."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
from typing import TYPE_CHECKING

import pytest

import speech_client.hearing
from packages.client.tests.support.hearing_support import (
    DRAINS,
    HEARD_TEXT,
    PERSON_TOKEN,
    SAYS_NONSENSE,
    WORKLOAD_TOKEN,
    serving,
)
from packages.client.tests.support.server_events_support import each_server_event
from packages.client.tests.support.utterances_support import (
    UNASKED_SESSION_UPDATE_DE,
    Bounds,
    Browser,
    Recorder,
    UtteranceDetails,
    UtteranceScenario,
    binary_message,
    delta,
    ended_already,
    hear,
    hearing,
    on_fake,
    service_answering,
    service_not_answering,
    sound_detected,
    started,
    stopped,
    sustained,
    text_message,
    utterance_of,
)
from speech_client.hearing import (
    CallerTokens,
    Closed,
    NoToken,
    ReconnectBound,
    ReconnectCause,
    Reconnected,
    ReconnectFailed,
)
from speech_client.outcomes import (
    Busy,
    BusyWait,
    Cut,
    Malformed,
    OverCap,
    PastDeadline,
    Refused,
    Unreachable,
)
from speech_client.realtime_wire import (
    FailedEvent,
    ServerEventError,
    SoundName,
    TranscriptFailed,
    error_event,
    item_failure,
    parse_client_event,
)
from speech_client.relay import (
    HOP_FRAME_BYTES,
    AppEnded,
    BrowserLeft,
    HopClose,
    RuleBroken,
)
from speech_client.testing import (
    Close,
    Drop,
    RefusalAnswer,
    Say,
    SessionAnswer,
    transcript_completed,
)
from speech_client.utterances import (
    HeardSound,
    Partial,
    ServiceFailed,
    SpeechStart,
    SpeechStop,
    SustainedVoice,
    TurnEnd,
    Utterance,
)
from speech_client.wire import (
    DRAIN_CLOSE_CODE,
    Language,
    RefusalCode,
    refusal,
    token_headers,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from speech_client.realtime_wire import ServerEvent
    from speech_client.utterances import UtteranceOutcome

type Peer = Callable[[], contextlib.AbstractAsyncContextManager[str]]

DISCONNECT = {"type": "websocket.disconnect", "code": 1001}
# Far below the session deadline, so a stalled opening is told from a late one.
STALLED_OPENING_SECONDS = 0.3


def test_one_session_goes_to_the_origin_with_both_tokens_and_the_languages() -> None:
    languages = (Language.EN, Language.DE)

    with serving(SessionAnswer(Close())) as fake:
        outcome = asyncio.run(
            hear(on_fake(fake), scenario=UtteranceScenario(languages=languages))
        )

    (asked,) = fake.upgrades
    (session,) = fake.sessions
    assert outcome == Closed()
    assert (
        token_headers(CallerTokens(WORKLOAD_TOKEN, PERSON_TOKEN)).items()
        <= {name.title(): value for name, value in asked.headers.items()}.items()
    )
    assert session.frames[0] == (
        '{"type":"session.update","session":{"type":"transcription","audio":{"input":'
        '{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"speech",'
        '"languages":["en","de"]},"turn_detection":{"type":"server_vad"}}}}}'
    )


@pytest.mark.parametrize("asked", [True, False], ids=["with-on-sound", "without"])
def test_the_session_asks_for_sounds_only_when_the_app_passes_on_sound(
    *, asked: bool
) -> None:
    with serving(SessionAnswer(Close())) as fake:
        asyncio.run(hear(on_fake(fake), scenario=UtteranceScenario(sounds=asked)))

    (session,) = fake.sessions
    first = session.frames[0]
    asked_for = parse_client_event(first).session.audio.input.sound_detection
    assert (asked_for is not None) is asked
    if not asked:
        assert first == UNASKED_SESSION_UPDATE_DE


def test_the_texts_of_the_browser_reach_on_text_in_order() -> None:
    texts: list[str] = []
    second = {"type": "websocket.receive", "bytes": None, "text": "second"}

    outcome = asyncio.run(
        hear(
            hearing(stays_open=True),
            Browser((text_message(), second, DISCONNECT)),
            scenario=UtteranceScenario(on_text=texts.append),
        )
    )

    assert outcome == BrowserLeft()
    assert texts == ["hello", "second"]


def test_a_sound_reaches_on_sound_in_event_order_with_its_positions() -> None:
    recorder = Recorder()

    asyncio.run(
        hear(
            hearing(
                sound_detected(SoundName.LAUGHTER, 500, 2500),
                transcript_completed("ha", item_id="a"),
                sound_detected(SoundName.COUGH, 3000, 5000),
            ),
            None,
            recorder,
            scenario=UtteranceScenario(sounds=True),
        )
    )

    assert recorder.got == [
        HeardSound(SoundName.LAUGHTER, 500, 2500),
        utterance_of("ha"),
        HeardSound(SoundName.COUGH, 3000, 5000),
    ]


def test_a_sound_the_app_did_not_ask_for_raises_a_server_event_error() -> None:
    recorder = Recorder()

    with pytest.raises(ServerEventError):
        asyncio.run(
            hear(
                hearing(sound_detected(SoundName.LAUGHTER, 0, 2000), stays_open=True),
                None,
                recorder,
            )
        )

    assert recorder.got == []


@pytest.mark.parametrize(
    "transcript", ["   ", " Ok.", "Ok. "], ids=["blank", "leading", "trailing"]
)
def test_a_completed_transcript_with_surrounding_whitespace_ends_the_hearing(
    transcript: str,
) -> None:
    recorder = Recorder()
    browser = Browser()
    padded = transcript_completed("Ok.", item_id="a").model_copy(
        update={"transcript": transcript}
    )

    outcome = asyncio.run(hear(hearing(padded, stays_open=True), browser, recorder))

    assert outcome == Malformed()
    assert browser.closed_with == [HopClose.SERVICE_FAILED]
    assert (recorder.got, recorder.turn_ends) == ([], [])


@pytest.mark.parametrize("language", list(Language))
def test_a_completed_transcript_reaches_the_app_once_with_its_text_and_language(
    language: Language,
) -> None:
    recorder = Recorder()

    asyncio.run(
        hear(
            hearing(transcript_completed("guten Tag", item_id="a", language=language)),
            None,
            recorder,
        )
    )

    assert recorder.got == [utterance_of("guten Tag", language)]


def test_an_empty_transcript_reaches_nobody_and_the_next_one_still_does() -> None:
    recorder = Recorder()

    asyncio.run(
        hear(
            hearing(
                transcript_completed("", item_id="a"),
                transcript_completed("weiter", item_id="b"),
            ),
            None,
            recorder,
        )
    )

    assert recorder.got == [
        utterance_of("weiter", details=UtteranceDetails(item_id="b"))
    ]


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param(
            [
                started("a", 100),
                stopped("a", 900),
                transcript_completed("x", item_id="a"),
            ],
            [utterance_of("x", details=UtteranceDetails(start=100, end=900))],
            id="both-positions",
        ),
        pytest.param(
            [stopped("a", 900), transcript_completed("x", item_id="a")],
            [utterance_of("x", details=UtteranceDetails(end=900))],
            id="no-speech-started",
        ),
        pytest.param(
            [started("a", 100), transcript_completed("x", item_id="a")],
            [utterance_of("x", details=UtteranceDetails(start=100))],
            id="no-speech-stopped",
        ),
        pytest.param(
            [transcript_completed("x", item_id="a")],
            [utterance_of("x")],
            id="no-position",
        ),
        pytest.param(
            [
                started("a", 100),
                started("b", 500),
                stopped("a", 400),
                stopped("b", 900),
                transcript_completed("second", item_id="b"),
                transcript_completed("first", item_id="a"),
            ],
            [
                utterance_of(
                    "second", details=UtteranceDetails(start=500, end=900, item_id="b")
                ),
                utterance_of("first", details=UtteranceDetails(start=100, end=400)),
            ],
            id="two-items-interleaved",
        ),
        pytest.param(
            [
                started("a", 100),
                stopped("a", 400),
                transcript_completed("first", item_id="a"),
                transcript_completed("again", item_id="a"),
            ],
            [
                utterance_of("first", details=UtteranceDetails(start=100, end=400)),
                utterance_of("again"),
            ],
            id="nothing-kept-once-an-item-completed",
        ),
        pytest.param(
            [
                started("a", 100),
                stopped("a", 400),
                transcript_completed("", item_id="a"),
                transcript_completed("again", item_id="a"),
            ],
            [utterance_of("again")],
            id="nothing-kept-of-an-item-that-completed-empty",
        ),
    ],
)
def test_an_utterance_carries_the_positions_of_its_own_item(
    events: list[ServerEvent], expected: list[Utterance]
) -> None:
    recorder = Recorder()

    asyncio.run(hear(hearing(*events), None, recorder))

    assert recorder.got == expected


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        pytest.param(
            [
                delta("a", "gu"),
                delta("a", "ten"),
                transcript_completed("guten", item_id="a"),
            ],
            [Partial("a", "gu"), Partial("a", "guten"), utterance_of("guten")],
            id="the-text-so-far",
        ),
        pytest.param(
            [delta("a", "gu"), delta("b", "he"), delta("a", "t"), delta("b", "y")],
            [
                Partial("a", "gu"),
                Partial("b", "he"),
                Partial("a", "gut"),
                Partial("b", "hey"),
            ],
            id="two-items-interleaved",
        ),
        pytest.param(
            [
                delta("a", "one"),
                transcript_completed("one", item_id="a"),
                delta("b", "two"),
            ],
            [Partial("a", "one"), utterance_of("one"), Partial("b", "two")],
            id="the-next-item-starts-anew",
        ),
        pytest.param(
            [
                delta("a", "one"),
                transcript_completed("", item_id="a"),
                delta("a", "two"),
            ],
            [Partial("a", "one"), Partial("a", "two")],
            id="the-same-id-starts-anew-after-an-empty-one",
        ),
    ],
)
def test_with_on_partial_each_delta_arrives_as_its_items_text_so_far(
    events: list[ServerEvent], expected: list[Utterance | Partial]
) -> None:
    recorder = Recorder()

    asyncio.run(hear(hearing(*events), None, recorder))

    assert recorder.got == expected


def test_every_event_of_two_overlapping_items_carries_its_own_items_id() -> None:
    recorder = Recorder()

    asyncio.run(
        hear(
            hearing(
                started("a", 100),
                sustained("a", 600),
                delta("a", "one"),
                stopped("a", 900),
                started("b", 1000),
                sustained("b", 1500),
                delta("b", "two"),
                transcript_completed("one", item_id="a"),
                stopped("b", 1800),
                transcript_completed("", item_id="b"),
            ),
            None,
            recorder,
            scenario=UtteranceScenario(speech_marks=True, sustained=True),
        )
    )

    assert recorder.got == [
        SpeechStart("a", 100),
        SustainedVoice("a", 600),
        Partial("a", "one"),
        SpeechStop("a", 900),
        SpeechStart("b", 1000),
        SustainedVoice("b", 1500),
        Partial("b", "two"),
        utterance_of("one", details=UtteranceDetails(start=100, end=900)),
        SpeechStop("b", 1800),
    ]
    assert recorder.turn_ends == [
        TurnEnd("a", heard_words=True),
        TurnEnd("b", heard_words=False),
    ]


def test_without_on_partial_nothing_of_a_delta_reaches_the_app() -> None:
    recorder = Recorder()

    asyncio.run(
        hear(
            hearing(
                delta("a", "gu"),
                delta("a", "ten"),
                transcript_completed("guten", item_id="a"),
            ),
            None,
            recorder,
            scenario=UtteranceScenario(partials=False),
        )
    )

    assert recorder.got == [utterance_of("guten")]


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(
            TranscriptFailed(
                item_id="a", error=item_failure(RefusalCode.UNAVAILABLE, "model")
            ),
            id="a-failed-item",
        ),
        pytest.param(
            error_event(RefusalCode.UNAVAILABLE, "model"), id="an-error-event"
        ),
    ],
)
def test_a_failure_event_ends_the_hearing_as_a_service_failure_naming_only_its_code(
    failure: ServerEvent,
) -> None:
    recorder = Recorder()
    browser = Browser()
    after = transcript_completed("never", item_id="b")

    outcome = asyncio.run(
        hear(
            hearing(
                transcript_completed("before", item_id="a"),
                failure,
                after,
                stays_open=True,
            ),
            browser,
            recorder,
        )
    )

    assert outcome == ServiceFailed(RefusalCode.UNAVAILABLE)
    assert recorder.got == [utterance_of("before")]
    assert browser.closed_with == [HopClose.SERVICE_FAILED]
    assert "model" not in repr(outcome)
    assert failure.error.message not in repr(outcome)


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(
            transcript_completed("x", item_id="a"), id="the-utterance-callback"
        ),
        pytest.param(delta("a", "x"), id="the-partial-callback"),
    ],
)
def test_a_failure_of_the_apps_callback_is_raised_unchanged(
    event: ServerEvent,
) -> None:
    failure = RuntimeError("the app failed")
    browser = Browser()

    with pytest.raises(RuntimeError) as raised:
        asyncio.run(
            hear(hearing(event, stays_open=True), browser, Recorder(raises=failure))
        )

    assert raised.value is failure
    assert browser.closed_with == []


@pytest.mark.parametrize(
    ("peer", "messages", "bounds", "outcome", "close"),
    [
        pytest.param(hearing(), (), Bounds(), Closed(), HopClose.NORMAL, id="closed"),
        pytest.param(
            functools.partial(
                service_answering, RefusalAnswer(refusal(RefusalCode.FORBIDDEN))
            ),
            (),
            Bounds(),
            Refused(refusal(RefusalCode.FORBIDDEN)),
            HopClose.SERVICE_FAILED,
            id="refused",
        ),
        pytest.param(
            functools.partial(
                service_answering,
                RefusalAnswer(refusal(RefusalCode.BUSY), retry_after_seconds=7),
            ),
            (),
            Bounds(),
            Busy(BusyWait(retry_after_seconds=7)),
            HopClose.BUSY,
            id="busy",
        ),
        pytest.param(
            functools.partial(service_answering, SAYS_NONSENSE),
            (),
            Bounds(),
            Malformed(),
            HopClose.SERVICE_FAILED,
            id="malformed",
        ),
        pytest.param(
            functools.partial(service_answering, SessionAnswer(Drop(), opens=False)),
            (),
            Bounds(),
            Cut(),
            HopClose.SERVICE_FAILED,
            id="cut",
        ),
        pytest.param(
            service_not_answering,
            (),
            Bounds(opening_seconds=STALLED_OPENING_SECONDS),
            Unreachable(),
            HopClose.SERVICE_FAILED,
            id="the-opening-bound-passes",
        ),
        pytest.param(
            service_not_answering,
            (),
            Bounds(deadline_seconds=STALLED_OPENING_SECONDS),
            PastDeadline(),
            HopClose.PAST_DEADLINE,
            id="the-deadline-passes",
        ),
        pytest.param(
            hearing(stays_open=True),
            (binary_message(2),),
            Bounds(held_limit_bytes=1),
            OverCap(),
            HopClose.OVER_CAP,
            id="the-held-limit-is-passed",
        ),
        pytest.param(
            hearing(stays_open=True),
            (binary_message(HOP_FRAME_BYTES + 1),),
            Bounds(),
            RuleBroken(HopClose.FRAME_TOO_LARGE),
            HopClose.FRAME_TOO_LARGE,
            id="a-frame-over-the-hop-frame-limit",
        ),
        pytest.param(
            hearing(stays_open=True),
            (text_message(),),
            Bounds(),
            RuleBroken(HopClose.TEXT_FRAME),
            HopClose.TEXT_FRAME,
            id="a-text-frame",
        ),
        pytest.param(
            hearing(stays_open=True),
            (DISCONNECT,),
            Bounds(),
            BrowserLeft(),
            None,
            id="the-browser-leaves",
        ),
        pytest.param(
            hearing(stays_open=True),
            (binary_message(HOP_FRAME_BYTES), DISCONNECT),
            Bounds(),
            BrowserLeft(),
            None,
            id="a-frame-exactly-the-hop-frame-limit-does-not-end-the-hop",
        ),
    ],
)
def test_every_other_end_is_the_relays_outcome_and_closes_the_browser_with_its_code(
    peer: Peer,
    messages: tuple[Mapping[str, object], ...],
    bounds: Bounds,
    outcome: UtteranceOutcome,
    close: HopClose | None,
) -> None:
    browser = Browser(messages)

    heard = asyncio.run(hear(peer, browser, scenario=UtteranceScenario(bounds=bounds)))

    assert heard == outcome
    assert browser.closed_with == ([] if close is None else [close])


@pytest.mark.parametrize(
    ("events", "recorder", "expected"),
    [
        pytest.param(
            [transcript_completed("late", item_id="a")],
            Recorder(ended=ended_already()),
            [],
            id="an-utterance-after-the-end-set-before-the-call",
        ),
        pytest.param(
            [delta("a", "late")],
            Recorder(ended=ended_already()),
            [],
            id="a-partial-after-the-end-set-before-the-call",
        ),
        pytest.param(
            [
                transcript_completed("first", item_id="a"),
                transcript_completed("late", item_id="b"),
            ],
            Recorder(ends_after_first=True),
            [utterance_of("first")],
            id="an-utterance-after-the-end-set-by-the-first",
        ),
        pytest.param(
            [delta("a", "first"), delta("b", "late")],
            Recorder(ends_after_first=True),
            [Partial("a", "first")],
            id="a-partial-after-the-end-set-by-the-first",
        ),
    ],
)
def test_once_ended_is_set_no_utterance_and_no_partial_reaches_the_app(
    events: list[ServerEvent],
    recorder: Recorder,
    expected: list[Utterance | Partial],
) -> None:
    browser = Browser()

    outcome = asyncio.run(hear(hearing(*events, stays_open=True), browser, recorder))

    assert outcome == AppEnded()
    assert recorder.got == expected
    assert browser.closed_with == [HopClose.NORMAL]


def test_no_turn_end_reaches_the_app_after_its_utterance_set_ended() -> None:
    recorder = Recorder(ends_after_first=True)

    outcome = asyncio.run(
        hear(
            hearing(transcript_completed("first", item_id="a"), stays_open=True),
            recorder=recorder,
        )
    )

    assert outcome == AppEnded()
    assert recorder.got == [utterance_of("first")]
    assert recorder.turn_ends == []


def test_no_log_and_no_outcome_carries_a_token_or_heard_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    browser = Browser()

    outcome = asyncio.run(
        hear(
            hearing(
                delta("a", HEARD_TEXT),
                transcript_completed(HEARD_TEXT, item_id="a"),
                error_event(RefusalCode.UNAVAILABLE),
                stays_open=True,
            ),
            browser,
        )
    )

    # The scripted service logs its own side of the socket.
    client_log = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name != "websockets.server"
    )
    for secret in (WORKLOAD_TOKEN, PERSON_TOKEN, HEARD_TEXT):
        assert secret not in client_log
        assert secret not in repr(outcome)
        assert secret not in repr(browser.closed_with)


@pytest.fixture
def quick_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        speech_client.hearing,
        "RECONNECT_BOUND",
        ReconnectBound(attempts=2, pause_seconds=0.01, within_seconds=3),
    )


def _drain_then_finish() -> tuple[SessionAnswer, SessionAnswer]:
    drained = SessionAnswer(
        Say(started("a", 100), delta("a", "hel")), Close(DRAIN_CLOSE_CODE)
    )
    finished = SessionAnswer(
        Say(delta("a", "lo"), transcript_completed("lo", item_id="a")), Close()
    )
    return drained, finished


@pytest.mark.usefixtures("quick_reconnect")
def test_a_reconnect_reaches_on_reconnected_and_forgets_the_old_items() -> None:
    recorder = Recorder()
    first, second = _drain_then_finish()

    outcome = asyncio.run(
        hear(functools.partial(service_answering, first, second), None, recorder)
    )

    assert outcome == Closed()
    assert recorder.reconnected == [Reconnected(ReconnectCause.DRAIN, 0, 0)]
    assert recorder.got == [
        Partial("a", "hel"),
        Partial("a", "lo"),
        utterance_of("lo"),
    ]


@pytest.mark.usefixtures("quick_reconnect")
def test_a_reconnect_without_on_reconnected_forgets_the_old_items() -> None:
    recorder = Recorder()
    first, second = _drain_then_finish()

    outcome = asyncio.run(
        hear(
            functools.partial(service_answering, first, second),
            None,
            recorder,
            scenario=UtteranceScenario(reconnects=False),
        )
    )

    assert outcome == Closed()
    assert recorder.got == [
        Partial("a", "hel"),
        Partial("a", "lo"),
        utterance_of("lo"),
    ]


@pytest.mark.usefixtures("quick_reconnect")
def test_a_hearing_that_cannot_reopen_closes_the_browser_as_a_service_failure() -> None:
    browser = Browser()
    refusing = functools.partial(
        service_answering, DRAINS, RefusalAnswer(refusal(RefusalCode.UNAVAILABLE))
    )

    outcome = asyncio.run(hear(refusing, browser))

    assert outcome == ReconnectFailed()
    assert browser.closed_with == [HopClose.SERVICE_FAILED]


def test_a_source_without_tokens_closes_the_browser_in_order() -> None:
    browser = Browser()

    async def lapsed() -> None:
        return None

    outcome = asyncio.run(
        hear(hearing(), browser, scenario=UtteranceScenario(token_source=lapsed))
    )

    assert outcome == NoToken()
    assert browser.closed_with == [HopClose.NORMAL]


def test_a_token_source_failure_is_raised_and_the_browser_is_left_to_the_app() -> None:
    browser = Browser()
    failure = OSError("the token exchange is down")

    async def raises() -> CallerTokens:
        raise failure

    with pytest.raises(OSError, match="token exchange") as raised:
        asyncio.run(
            hear(hearing(), browser, scenario=UtteranceScenario(token_source=raises))
        )

    assert raised.value is failure
    assert browser.closed_with == []


@pytest.mark.parametrize(
    "event",
    [
        event
        for event in each_server_event()
        if not isinstance(event, FailedEvent.__value__)
    ],
    ids=lambda event: event.type,
)
def test_a_server_event_the_hearing_does_not_fail_on_is_handled_or_ignored(
    event: ServerEvent,
) -> None:
    outcome = asyncio.run(
        hear(
            hearing(event),
            scenario=UtteranceScenario(sounds=True, sustained=True),
        )
    )

    assert not isinstance(outcome, ServiceFailed)
