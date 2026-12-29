"""The speak wire admits only a person call; every other call is refused."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from starlette.status import (
    HTTP_200_OK,
    HTTP_401_UNAUTHORIZED,
    HTTP_403_FORBIDDEN,
    HTTP_422_UNPROCESSABLE_CONTENT,
    HTTP_429_TOO_MANY_REQUESTS,
    HTTP_503_SERVICE_UNAVAILABLE,
)
from webauth.jwt_verification import KEY_SET_REFRESH_COOLDOWN_SECONDS

from speech_client.wire import (
    AUTHENTICATE_HEADER,
    AUTHORIZATION_HEADER,
    WORKLOAD_TOKEN_HEADER,
    CallerTokens,
    RefusalCode,
    speech_request_headers,
)
from speech_service.config import Settings
from speech_service.control import create_control_app
from tests.support.fakes_support import GatedSpeaking
from tests.support.identity_support import (
    ABSENT,
    DEFAULT_KEY,
    MINTING,
    OTHER_MINTING,
    Clocks,
    FakeKeySet,
    altered,
    callers_over,
    signing_key,
    valid_tokens,
)
from tests.support.speak_support import (
    SpeakCall,
    app_over,
    assert_call_refusal,
    assert_refusal,
    info_comment_before_data,
    post_speech,
    speak_app,
    speak_body,
    speak_scope,
    speaking_runtime,
    synthesis_gate,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Callable

    from httpx2 import Response
    from starlette.types import Message

    from speech_service.admission_gate import Lease
    from tests.support.identity_support import SigningKey

UNAUTHORIZED = (HTTP_401_UNAUTHORIZED, RefusalCode.UNAUTHORIZED)
FORBIDDEN = (HTTP_403_FORBIDDEN, RefusalCode.FORBIDDEN)
UNAVAILABLE = (HTTP_503_SERVICE_UNAVAILABLE, RefusalCode.UNAVAILABLE)
OTHER_KEY = signing_key("key-two")
PAST_SECONDS = 600


@dataclass
class Issuer:
    """One scenario: an issuer's key set and clocks, and the wire that trusts them."""

    key_set: FakeKeySet = field(default_factory=lambda: FakeKeySet(DEFAULT_KEY))
    clocks: Clocks = field(default_factory=Clocks)
    settings: Settings = field(default_factory=Settings)

    def __post_init__(self) -> None:
        """Build the wire over the scenario's key set, clocks and settings."""
        self.client = TestClient(
            speak_app(
                settings=self.settings,
                callers=callers_over(self.key_set, self.clocks),
            )
        )

    def tokens(self) -> tuple[str, str]:
        """A valid workload and person token at the scenario's now."""
        tokens = valid_tokens(self.clocks.wall)
        return tokens.workload_token, tokens.person_token

    def speak(
        self, workload: str | None, person: str | None, body: bytes | None = None
    ) -> Response:
        """POST `body` (default: a valid one) with tokens; `None` sends no header."""
        headers: dict[str, str] = {}
        if workload is not None:
            headers[WORKLOAD_TOKEN_HEADER] = workload
        if person is not None:
            headers[AUTHORIZATION_HEADER] = f"Bearer {person}"
        return post_speech(self.client, body or speak_body(), headers)

    def speak_valid(self) -> Response:
        """POST a valid body with a valid pair."""
        return self.speak(*self.tokens())


def _answers(response: Response, expected: tuple[int, RefusalCode]) -> None:
    status, code = expected
    assert_refusal(response, status, code, None)
    challenge = response.headers.get(AUTHENTICATE_HEADER)
    assert challenge == ("Bearer" if status == HTTP_401_UNAUTHORIZED else None)


def _no_tokens(_person: str) -> tuple[None, None]:
    return None, None


def _person_for_both(person: str) -> tuple[str, str]:
    return person, person


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        pytest.param(_no_tokens, UNAUTHORIZED, id="no-tokens"),
        pytest.param(_person_for_both, FORBIDDEN, id="wrong-kind"),
    ],
)
def test_a_caller_refused_by_identity_is_not_told_the_body_is_too_large(
    tokens: Callable[[str], tuple[str | None, str | None]],
    expected: tuple[int, RefusalCode],
) -> None:
    """WIRE-27, WIRE-97, WIRE-98: identity is judged before the body size."""
    issuer = Issuer(settings=Settings(max_body_bytes=1))
    _, person = issuer.tokens()

    response = issuer.speak(*tokens(person), body=speak_body())

    _answers(response, expected)


def test_a_valid_pair_is_served_a_wav_with_its_comment() -> None:
    """WIRE-12, WIRE-89: a valid pair is served a wav with its comment."""
    response = Issuer().speak_valid()

    assert response.status_code == HTTP_200_OK
    assert info_comment_before_data(response.content) is not None


def test_the_bearer_scheme_is_case_insensitive() -> None:
    """WIRE-12: the bearer scheme is case insensitive."""
    issuer = Issuer()
    workload, person = issuer.tokens()

    response = post_speech(
        issuer.client,
        speak_body(),
        {WORKLOAD_TOKEN_HEADER: workload, AUTHORIZATION_HEADER: f"bEaReR {person}"},
    )

    assert response.status_code == HTTP_200_OK


def test_basic_authorization_counts_as_no_person_token() -> None:
    """WIRE-12, WIRE-97: basic authorization counts as no person token."""
    issuer = Issuer()
    workload, person = issuer.tokens()

    response = post_speech(
        issuer.client,
        speak_body(),
        {WORKLOAD_TOKEN_HEADER: workload, AUTHORIZATION_HEADER: f"Basic {person}"},
    )

    _answers(response, UNAUTHORIZED)


@pytest.mark.parametrize("sent", ["workload only", "person only", "neither"])
def test_a_missing_token_is_unauthorized(sent: str) -> None:
    """WIRE-12, WIRE-20, WIRE-97: a missing token is unauthorized."""
    issuer = Issuer()
    workload, person = issuer.tokens()
    tokens = {
        "workload only": (workload, None),
        "person only": (None, person),
        "neither": (None, None),
    }[sent]

    _answers(issuer.speak(*tokens), UNAUTHORIZED)


def _expired(token: str, clocks: Clocks) -> str:
    now = int(clocks.wall())
    return altered(token, {"iat": now - 2 * PAST_SECONDS, "exp": now - PAST_SECONDS})


def _without_role(token: str, _clocks: Clocks) -> str:
    return altered(token, {"realm_access": {"roles": []}})


def _unregistered(token: str, _clocks: Clocks) -> str:
    return altered(token, {"azp": "stranger-client", "client_id": "stranger-client"})


def _remove(claim: str) -> Callable[[str, Clocks], str]:
    return lambda token, _clocks: altered(token, {claim: ABSENT})


def _set(**claims: object) -> Callable[[str, Clocks], str]:
    return lambda token, _clocks: altered(token, claims)


def _signed_by(key: SigningKey, key_identifier: str) -> Callable[[str, Clocks], str]:
    return lambda token, _clocks: altered(
        token, signed_by=key, key_identifier=key_identifier
    )


@pytest.mark.parametrize(
    "damage",
    [
        _expired,
        _set(aud="another-service"),
        _set(iss="https://elsewhere.test/realm"),
        _signed_by(OTHER_KEY, DEFAULT_KEY.key_identifier),
        _signed_by(DEFAULT_KEY, "unknown-key"),
        _remove("sub"),
        _set(sub=7),
    ],
    ids=[
        "expired",
        "audience",
        "issuer",
        "signature",
        "unknown key",
        "subject missing",
        "subject not a string",
    ],
)
@pytest.mark.parametrize("damaged", ["workload", "person"])
def test_a_token_that_cannot_be_verified_is_unauthorized(
    damaged: str, damage: Callable[[str, Clocks], str]
) -> None:
    """WIRE-13, WIRE-97: a token that cannot be verified is unauthorized."""
    issuer = Issuer()
    workload, person = issuer.tokens()
    if damaged == "workload":
        workload = damage(workload, issuer.clocks)
    else:
        person = damage(person, issuer.clocks)

    _answers(issuer.speak(workload, person), UNAUTHORIZED)


def test_a_person_group_claim_of_null_is_unauthorized() -> None:
    """WIRE-97: a person group claim of null is unauthorized."""
    issuer = Issuer()
    workload, person = issuer.tokens()

    response = issuer.speak(workload, altered(person, {"groups": None}))

    _answers(response, UNAUTHORIZED)


@pytest.mark.parametrize(
    ("damaged", "damage"),
    [
        ("person", _set(azp="elsewhere-client")),
        ("person", _remove("azp")),
        ("person", _set(groups=[OTHER_MINTING.app_group, "/services/speech-service"])),
        ("person", _set(groups=[MINTING.app_group])),
        ("person", _set(groups=[MINTING.app_group, "/services/speech-service/sub"])),
        ("person", _set(groups=[MINTING.app_group, "/services/speech-service2"])),
        ("person", _set(sub=MINTING.workload_subject)),
        ("workload", _without_role),
        ("workload", _set(azp="elsewhere-client")),
        ("workload", _unregistered),
    ],
    ids=[
        "person azp differs",
        "person azp missing",
        "person outside the app group",
        "person outside the service group",
        "person only in a subgroup of the service group",
        "person in a group the service group is a prefix of",
        "same subject",
        "workload without the role",
        "workload azp differs from client id",
        "app not registered",
    ],
)
def test_tokens_that_do_not_permit_the_request_are_forbidden(
    damaged: str, damage: Callable[[str, Clocks], str]
) -> None:
    """WIRE-14, WIRE-15, WIRE-98: tokens that do not permit the request: forbidden."""
    issuer = Issuer()
    workload, person = issuer.tokens()
    if damaged == "workload":
        workload = damage(workload, issuer.clocks)
    else:
        person = damage(person, issuer.clocks)

    _answers(issuer.speak(workload, person), FORBIDDEN)


def test_a_workload_token_that_lives_301_seconds_is_served() -> None:
    issuer = Issuer()
    workload, person = issuer.tokens()
    now = int(issuer.clocks.wall())

    response = issuer.speak(
        altered(workload, {"iat": now, "exp": now + 301}),
        person,
    )

    assert response.status_code == HTTP_200_OK


def test_a_person_token_sent_as_the_workload_token_is_forbidden() -> None:
    """WIRE-14, WIRE-98: a person token sent as the workload token is forbidden."""
    issuer = Issuer()
    _workload, person = issuer.tokens()

    _answers(issuer.speak(person, person), FORBIDDEN)


def test_a_person_in_a_subgroup_of_the_app_group_is_served() -> None:
    """WIRE-15: a person in a subgroup of the app group is served."""
    issuer = Issuer()
    workload, person = issuer.tokens()

    response = issuer.speak(
        workload,
        altered(
            person, {"groups": [f"{MINTING.app_group}/players", MINTING.service_group]}
        ),
    )

    assert response.status_code == HTTP_200_OK


def test_a_missing_person_token_is_unauthorized_though_the_app_is_unregistered() -> (
    None
):
    """WIRE-97: a missing person token is unauthorized, registered app or not."""
    issuer = Issuer()
    workload, _person = issuer.tokens()

    response = issuer.speak(_unregistered(workload, issuer.clocks), None)

    _answers(response, UNAUTHORIZED)


def test_the_key_set_being_down_is_unavailable_before_an_unregistered_app() -> None:
    """WIRE-103: the key set being down is unavailable before an unregistered app."""
    issuer = Issuer()
    issuer.key_set.down = True
    workload, person = issuer.tokens()

    response = issuer.speak(_unregistered(workload, issuer.clocks), person)

    _answers(response, UNAVAILABLE)


def test_a_cached_key_set_serves_while_the_issuer_is_down() -> None:
    """WIRE-103: a cached key set serves while the issuer is down."""
    issuer = Issuer()
    assert issuer.speak_valid().status_code == HTTP_200_OK
    issuer.key_set.down = True

    assert issuer.speak_valid().status_code == HTTP_200_OK


def test_an_expired_cached_key_set_is_unavailable_while_the_issuer_is_down() -> None:
    """WIRE-103: an expired cached key set is unavailable while the issuer is down."""
    issuer = Issuer()
    assert issuer.speak_valid().status_code == HTTP_200_OK
    issuer.key_set.down = True
    issuer.clocks.advance(2 * 60 * 60)

    _answers(issuer.speak_valid(), UNAVAILABLE)


def _rotated(*, cooldown_passed: bool) -> Response:
    issuer = Issuer()
    assert issuer.speak_valid().status_code == HTTP_200_OK
    issuer.key_set.published.append(OTHER_KEY)
    if cooldown_passed:
        issuer.clocks.advance(KEY_SET_REFRESH_COOLDOWN_SECONDS + 1)
    workload, person = issuer.tokens()
    return issuer.speak(
        altered(workload, signed_by=OTHER_KEY), altered(person, signed_by=OTHER_KEY)
    )


def test_a_rotated_key_is_accepted_once_the_refresh_cooldown_has_passed() -> None:
    assert _rotated(cooldown_passed=True).status_code == HTTP_200_OK


def test_a_rotated_key_is_refused_within_the_refresh_cooldown() -> None:
    _answers(_rotated(cooldown_passed=False), UNAUTHORIZED)


def test_identity_is_judged_before_the_body() -> None:
    """WIRE-16: identity is judged before the body."""
    issuer = Issuer()

    response = post_speech(issuer.client, b"{}", {})

    _answers(response, UNAUTHORIZED)


def test_a_refused_identity_never_reads_the_body() -> None:
    """WIRE-16: a refused identity never reads the body."""
    app = speak_app()
    received = False
    sent: list[Message] = []

    async def receive() -> Message:
        nonlocal received
        received = True
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message: Message) -> None:
        sent.append(message)

    asyncio.run(app(speak_scope({}), receive, send))

    assert sent[0]["status"] == HTTP_401_UNAUTHORIZED
    assert not received


def test_a_valid_pair_with_an_invalid_body_is_unprocessable() -> None:
    """WIRE-100: a valid pair with an invalid body is unprocessable."""
    issuer = Issuer()
    workload, person = issuer.tokens()
    response = post_speech(
        issuer.client,
        b"{}",
        speech_request_headers(CallerTokens(workload, person)),
    )

    assert response.status_code == HTTP_422_UNPROCESSABLE_CONTENT


def test_the_busy_wait_starts_after_a_slow_identity_check() -> None:
    """WIRE-17, WIRE-24: the busy wait starts after a slow identity check."""
    busy_wait_seconds = 0.2
    deadlines: list[float] = []
    check_released_at: list[float] = []

    async def scenario() -> SpeakCall:
        voice = GatedSpeaking()
        runtime = speaking_runtime(voice)
        acquire = synthesis_gate(runtime).acquire

        async def recording_acquire(deadline: float, max_waiters: int) -> Lease | None:
            deadlines.append(deadline)
            return await acquire(deadline, max_waiters)

        synthesis_gate(runtime).acquire = recording_acquire
        holder = SpeakCall(app_over(runtime, busy_wait_seconds=busy_wait_seconds))
        await holder.status()
        await asyncio.to_thread(voice.entered_first_step.wait, 5)
        key_set = FakeKeySet(DEFAULT_KEY)
        key_set.hold = threading.Event()
        slow = create_control_app(
            Settings(busy_wait_seconds=busy_wait_seconds),
            runtime,
            callers_over(key_set),
        )
        waiting = SpeakCall(slow)
        try:
            await asyncio.to_thread(key_set.held.wait, 5)
            check_released_at.append(time.monotonic())
            key_set.hold.set()
            await waiting.status()
        finally:
            key_set.hold.set()
            voice.release_all()
        await waiting.finish()
        await holder.finish()
        return waiting

    waiting = asyncio.run(scenario())

    assert_call_refusal(waiting, HTTP_429_TOO_MANY_REQUESTS, RefusalCode.BUSY, None)
    assert deadlines[-1] >= check_released_at[0] + busy_wait_seconds


def test_no_log_record_holds_a_token_a_subject_or_the_input(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    issuer = Issuer()
    workload, person = issuer.tokens()
    secrets = [
        workload,
        person,
        MINTING.person_subject,
        MINTING.workload_subject,
        "SENTINEL-KEY-SET-CREDENTIAL",
    ]
    body = speak_body(text="Zebrakuchen")
    headers = speech_request_headers(CallerTokens(workload, person))
    post_speech(issuer.client, body, headers)
    post_speech(issuer.client, body, {})
    post_speech(issuer.client, body, headers | {WORKLOAD_TOKEN_HEADER: person})
    issuer.key_set.down = True
    issuer.clocks.advance(2 * 60 * 60)
    issuer.speak_valid()

    text = "\n".join(
        f"{record.getMessage()} {record.exc_text or ''}" for record in caplog.records
    )

    for secret in [*secrets, "eyJ", "Bearer", "Zebrakuchen"]:
        assert secret not in text


def _unauthorized_causes() -> list[Response]:
    issuer = Issuer()
    workload, person = issuer.tokens()
    return [
        issuer.speak(None, None),
        issuer.speak(workload, _expired(person, issuer.clocks)),
    ]


def _forbidden_causes() -> list[Response]:
    issuer = Issuer()
    workload, person = issuer.tokens()
    return [
        issuer.speak(person, person),
        issuer.speak(workload, altered(person, {"groups": [MINTING.app_group]})),
    ]


def _unavailable_causes() -> list[Response]:
    cold = Issuer()
    cold.key_set.down = True
    cold_workload, cold_person = cold.tokens()
    warm = Issuer()
    warm.speak_valid()
    warm.key_set.down = True
    warm.clocks.advance(2 * 60 * 60)
    return [cold.speak(cold_workload, cold_person), warm.speak_valid()]


@pytest.mark.parametrize(
    ("expected", "causes"),
    [
        (UNAUTHORIZED, _unauthorized_causes),
        (FORBIDDEN, _forbidden_causes),
        (UNAVAILABLE, _unavailable_causes),
    ],
    ids=["unauthorized", "forbidden", "unavailable"],
)
def test_every_refusal_is_in_openai_form_and_says_the_same_whatever_its_cause(
    expected: tuple[int, RefusalCode], causes: Callable[[], list[Response]]
) -> None:
    """WIRE-91, WIRE-92, WIRE-93, WIRE-94: every refusal is in OpenAI form."""
    responses = causes()

    for response in responses:
        _answers(response, expected)
    messages = {response.json()["error"]["message"] for response in responses}
    assert len(messages) == 1
