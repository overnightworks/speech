"""What the image proof judges: pure checks on bytes, reports, logs and the lock."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from packaging.markers import Marker

from hearing_figures import voiced_seconds, words
from proof_minting import Minting
from proof_runtime import spoken_in_log
from shipped_catalogue import CATALOGUE, ON_DEMAND_VOICES, PIPER_VOICES
from speech_client.outcomes import (
    Busy,
    Malformed,
    RetryAfterError,
    busy_wait,
    refusal_outcome,
)
from speech_client.realtime_wire import SoundName
from speech_client.wav_framing import DATA_TAG, riff_chunks
from speech_client.wire import (
    AI_MARK,
    REFUSAL_STATUS,
    Health,
    Language,
    RefusalCode,
    RequestField,
    ResponseFormat,
    Transcription,
    VoiceId,
)
from speech_service.config import app_group
from speech_service.hearing_models import HearingModel, voiced_floor
from wav_audio import pcm_from_wav

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from image_records import LiveOutcome, Reply, SoundOutcome
    from speech_service.config import CallerConfig

FORBIDDEN_PATH_PARTS: Final = frozenset({".git", "tests", "providers"})
KEY_FILE_SUFFIXES: Final = (".pem", ".key")
KEY_FILE_PREFIXES: Final = (".env", "id_")
FORBIDDEN_DISTRIBUTION_PREFIX: Final = "nvidia-"
MARK_CHUNK: Final = b"LIST"
# Shorter words match by accident in any German or English text.
MIN_HEARD_WORD_LENGTH: Final = 5
DURATION_PART: Final = re.compile(r"(\d+)([hms])")
DURATION_SECONDS: Final = {"h": 3600, "m": 60, "s": 1}


class ProofFailureError(Exception):
    """A proof step that failed; a wait for the service to come up may retry it."""


@dataclass(frozen=True)
class ProofCaller:
    """What the proof's caller table says about one caller the proof speaks as."""

    app: str
    voice: VoiceId
    key_set_host: str
    key_set_port: int
    key_set_path: str


@dataclass(frozen=True)
class ImageReport:
    """What `inspect_image.py` found inside the image."""

    distributions: list[str]
    user: int
    application_files: list[str]
    application_files_with_private_keys: list[str]
    package_stray_files: list[str]
    package_files_with_private_keys: list[str]
    voice_hashes: dict[str, str]
    hearing_model_directory: str | None
    executables: dict[str, str | None]
    nvidia_directories: list[str]


@dataclass(frozen=True)
class TmpUsage:
    """The filesystem's own count of the service's /tmp: bytes in use, and its size."""

    used_bytes: int
    size_bytes: int


@dataclass(frozen=True)
class SealedState:
    """What the proof saw of the service container: its health, root and user."""

    health_status: str
    read_only_root: bool
    user: str
    speaking_ready: bool
    root_writable: bool


@dataclass(frozen=True)
class MemoryCounts:
    """How often the service container restarted, and its cgroup killed for memory."""

    restarts: int
    oom_kills: int


def proof_caller(config: CallerConfig, app: str) -> ProofCaller:
    """`app`, the voice the proof speaks and the key set's address.

    Only the key set's address comes from the table; the voice is the first Piper voice.
    """
    key_set = urlsplit(config.identity.jwks_url)
    if key_set.hostname is None:
        message = "identity.jwks_url names no host"
        raise SystemExit(message)
    return ProofCaller(
        app=app,
        voice=PIPER_VOICES[0],
        key_set_host=key_set.hostname,
        key_set_port=key_set.port or 443,
        key_set_path=key_set.path,
    )


def first_gpu_voice() -> VoiceId:
    """The first voice of the catalogue that does not load at start."""
    return ON_DEMAND_VOICES[0]


def first_english_voice() -> VoiceId:
    """The first Piper voice of the offer that speaks English."""
    return next(
        voice for voice in PIPER_VOICES if Language.EN in CATALOGUE[voice].languages
    )


def minting_for(
    config: CallerConfig, speaker: ProofCaller, signing: Minting
) -> Minting:
    """The proof's signing key, speaking as the table's caller and issuer."""
    identity = config.identity
    return Minting(
        private_key_pem=signing.private_key_pem,
        key_identifier=signing.key_identifier,
        issuer=identity.issuer,
        audience=identity.audience,
        client_id=config.apps[speaker.app].workload_client,
        workload_role=identity.workload_role,
        group_claim=identity.group_claim,
        app_group=str(app_group(speaker.app)),
        service_group=identity.service_group,
        workload_subject=signing.workload_subject,
        person_subject=signing.person_subject,
    )


def ai_mark_of(wav: bytes) -> str | None:
    """The RIFF INFO comment before the `data` chunk, or None."""
    for chunk in riff_chunks(wav):
        if chunk.tag == DATA_TAG:
            return None
        if (
            chunk.tag == MARK_CHUNK
            and wav[chunk.start + 8 : chunk.start + 12] == b"INFO"
        ):
            return (
                wav[chunk.start + 20 : chunk.end]
                .split(b"\0", 1)[0]
                .decode("ascii", "replace")
            )
    return None


def without_mark(wav: bytes) -> bytes:
    """The same WAV with its INFO chunk cut out; a WAV with none is no input."""
    for chunk in riff_chunks(wav):
        if chunk.tag == MARK_CHUNK:
            return wav[: chunk.start] + wav[chunk.end :]
    message = "the WAV has no INFO chunk to cut, so its negative check proves nothing"
    raise SystemExit(message)


def _audio_bytes(wav: bytes, data_start: int) -> int:
    """The bytes inside a `data` chunk's payload, by its declared length.

    The streaming length the service writes declares more than any answer
    holds, so the bytes present are all there are.
    """
    declared = int.from_bytes(wav[data_start + 4 : data_start + 8], "little")
    return min(declared, len(wav) - data_start - 8)


def require_marked_wav(wav: bytes) -> None:
    """Fail unless `wav` is a WAV that carries the AI mark and some audio."""
    if not ResponseFormat.WAV.begins_like_container(wav):
        message = "the answer is not a WAV"
        raise SystemExit(message)
    if ai_mark_of(wav) != AI_MARK:
        message = "the WAV does not carry the AI mark"
        raise SystemExit(message)
    if not any(
        chunk.tag == DATA_TAG and _audio_bytes(wav, chunk.start) > 0
        for chunk in riff_chunks(wav)
    ):
        message = "the WAV holds no audio"
        raise SystemExit(message)


def require_refusal(
    reply: Reply, expected: RefusalCode, param: RequestField | None = None
) -> RequestField | None:
    """The field the wire refusal `expected` names, or fail if `reply` is not it.

    The client's parse judges the reply, status and body alike. With `param`,
    the refusal must also name that field.
    """
    outcome = refusal_outcome(reply.status, reply.headers, reply.body)
    if isinstance(outcome, Malformed):
        message = f"status {reply.status} is no wire refusal"
        raise SystemExit(message)
    code, named = (
        (RefusalCode.BUSY, None)
        if isinstance(outcome, Busy)
        else (outcome.code, outcome.param)
    )
    if code is not expected:
        message = f"status {reply.status} refused as {code}, expected {expected}"
        raise SystemExit(message)
    if param is not None and named != param:
        message = f"{code} named {named}, expected {param}"
        raise SystemExit(message)
    return named


def require_fails(action: Callable[[], object], what: str, *, naming: str) -> None:
    """Fail unless `action` ends the proof's way, with a failure naming `naming`."""
    try:
        action()
    except (SystemExit, ProofFailureError) as stopped:
        reason = stopped.code if isinstance(stopped, SystemExit) else stopped
        if naming in str(reason):
            return
        message = f"the proof failed on {what}, but not as {naming}: {reason}"
        raise SystemExit(message) from None
    message = f"the proof did not fail on {what}"
    raise SystemExit(message)


def distribution_name(name: str) -> str:
    """The normalised form in which package names compare."""
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_distributions(export: str, project_name: Callable[[str], str]) -> set[str]:
    """The names `uv export` lists for this platform.

    `project_name` reads an editable entry's path.
    """
    names: set[str] = set()
    for line in export.splitlines():
        requirement, _, marker = line.partition(";")
        if marker.strip() and not Marker(marker.strip()).evaluate():
            continue
        if requirement.startswith("-e "):
            path = requirement.removeprefix("-e ").strip()
            names.add(distribution_name(project_name(path)))
        elif match := re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(==|@)", requirement):
            names.add(distribution_name(match.group(1)))
    return names


def _unwanted_files(application_files: Iterable[str]) -> list[str]:
    """What the application tree holds that is a repository, test or key file."""
    return [
        f"holds {path}"
        for path in map(Path, application_files)
        if FORBIDDEN_PATH_PARTS & set(path.parts)
        or path.name.startswith(KEY_FILE_PREFIXES)
        or path.suffix in KEY_FILE_SUFFIXES
    ]


def require_image_as_locked(
    report: ImageReport, locked: set[str], voice_hashes: dict[str, str]
) -> None:
    """Fail naming what the image holds that it must not, or lacks."""
    faults = _image_faults(report, locked, voice_hashes)
    if faults:
        message = "the image is not as locked: " + "; ".join(faults)
        raise SystemExit(message)


def _image_faults(
    report: ImageReport, locked: set[str], voice_hashes: dict[str, str]
) -> list[str]:
    installed = {distribution_name(name) for name in report.distributions}
    faults = [f"missing {name}" for name in sorted(locked - installed)]
    faults += [f"extra {name}" for name in sorted(installed - locked)]
    faults += [
        f"holds {name}"
        for name in sorted(installed)
        if name.startswith(FORBIDDEN_DISTRIBUTION_PREFIX)
    ]
    faults += [f"holds {name}" for name in report.nvidia_directories]
    if report.user == 0:
        faults.append("runs as root")
    faults += _unwanted_files(report.application_files)
    faults += [
        f"holds a private key in {name}"
        for name in report.application_files_with_private_keys
    ]
    faults += [
        f"holds {name} among the packages" for name in report.package_stray_files
    ]
    faults += [
        f"holds a private key in {name}"
        for name in report.package_files_with_private_keys
    ]
    faults += [f"carries {name}" for name, found in report.executables.items() if found]
    if report.voice_hashes != voice_hashes:
        faults.append("the voice files are not the owner's pinned bytes")
    if report.hearing_model_directory is None:
        faults.append("the hearing model of the pinned revision is not in the image")
    return faults


def log_faults(
    log: str, spoken: Iterable[str], heard: Iterable[str], tokens: Iterable[str]
) -> list[str]:
    """The spoken texts, heard texts and tokens a service log holds."""
    leaked = [f"spoken text {text[:12]!r}" for text in spoken_in_log(log, spoken)]
    heard_leaks = spoken_in_log(log, heard)
    if heard_leaks:
        leaked.append(f"{len(heard_leaks)} heard text(s)")
    return leaked + ["a token" for token in tokens if token in log]


def require_log_clean(
    log: str, spoken: Iterable[str], heard: Iterable[str], tokens: Iterable[str]
) -> None:
    """Fail unless the service log holds no spoken text, heard text or token."""
    faults = log_faults(log, spoken, heard, tokens)
    if faults:
        message = "the service log holds " + ", ".join(faults)
        raise SystemExit(message)


def heard_words(text: str, sentence: str) -> list[str]:
    """The words of `sentence` that `text` holds, leaving out the short ones."""
    heard = set(words(text))
    return [
        word
        for word in words(sentence)
        if len(word) >= MIN_HEARD_WORD_LENGTH and word in heard
    ]


def require_heard(text: str, sentence: str) -> None:
    """Fail unless `text` holds a word of `sentence`."""
    if not heard_words(text, sentence):
        message = "the text holds no word of the spoken sentence"
        raise SystemExit(message)


def _transcribed(reply: Reply) -> str:
    """The text of a 200 transcription."""
    if reply.status != HTTPStatus.OK:
        message = f"the recording answered {reply.status}, not a transcription"
        raise SystemExit(message)
    try:
        return Transcription.model_validate_json(reply.body).text
    except ValueError:
        message = "the 200 answer holds no transcription"
        raise SystemExit(message) from None


def require_transcript(reply: Reply, sentence: str) -> str:
    """The text of a 200 transcription that holds a word of `sentence`."""
    text = _transcribed(reply)
    require_heard(text, sentence)
    return text


def require_limit_answer(reply: Reply, *, busy_allowed: bool = False) -> None:
    """Fail unless a recording at the byte limit was read through and answered.

    A body of exactly the limit passes the byte check, so the answer is a
    transcription or `too_large` naming the `file` (its length); `too_large`
    without a field is the byte check refusing it. In a burst `busy` with
    `Retry-After` is also an answer.
    """
    if reply.status == HTTPStatus.OK:
        _transcribed(reply)
    elif busy_allowed and reply.status == REFUSAL_STATUS[RefusalCode.BUSY]:
        try:
            busy_wait(reply.status, reply.headers)
        except RetryAfterError as error:
            raise SystemExit(str(error)) from None
        require_refusal(reply, RefusalCode.BUSY)
    elif require_refusal(reply, RefusalCode.TOO_LARGE) != "file":
        message = "the byte limit refused a body of exactly the limit"
        raise SystemExit(message)


def require_tmp_clean(before: TmpUsage, after: TmpUsage, recording_bytes: int) -> None:
    """Fail unless /tmp could hold a recording at the limit and is back to `before`."""
    faults: list[str] = []
    if after.size_bytes < recording_bytes:
        faults.append("the tmpfs is smaller than one recording at the limit")
    if after.used_bytes > before.used_bytes:
        faults.append("a recording's spool is left in /tmp")
    if faults:
        raise SystemExit("; ".join(faults))


def require_no_oom(before: MemoryCounts, after: MemoryCounts) -> None:
    """Fail if the container restarted or its cgroup killed a process for memory."""
    if after != before:
        message = (
            "the memory cap killed the service: restarts"
            f" {before.restarts}->{after.restarts}, oom_kill"
            f" {before.oom_kills}->{after.oom_kills}"
        )
        raise SystemExit(message)


def live_texts(outcome: LiveOutcome) -> list[str]:
    """The texts a live turn showed that the log must lack: partials, then the final.

    A partial shorter than a word of the sentence matches any log by accident.
    """
    shown = [
        partial
        for partial in outcome.partials
        if len(partial.strip()) >= MIN_HEARD_WORD_LENGTH
    ]
    return [*shown, *([outcome.final] if outcome.final else [])]


def require_final(outcome: LiveOutcome, sentence: str) -> None:
    """Fail unless a live turn ended in a final that holds a word of `sentence`."""
    if outcome.final is None:
        message = f"the live turn ended without a final: {outcome.error}"
        raise SystemExit(message)
    require_heard(outcome.final, sentence)


def _require_no_error(outcome: SoundOutcome) -> None:
    if outcome.error is not None:
        message = f"the sound turn ended in {outcome.error}"
        raise SystemExit(message)


def require_one_laughter(outcome: SoundOutcome, clip_ms: int) -> None:
    """Fail unless the turn is one laughter that began inside a clip of `clip_ms`."""
    _require_no_error(outcome)
    heard = list(outcome.sounds)
    if [one.sound for one in heard] != [SoundName.LAUGHTER]:
        names = [one.sound.value for one in heard]
        message = f"expected exactly one Laughter, heard {names}"
        raise SystemExit(message)
    (laughter,) = heard
    if not 0 <= laughter.audio_start_ms < min(laughter.audio_end_ms, clip_ms):
        message = (
            f"the laughter spans {laughter.audio_start_ms} to {laughter.audio_end_ms}"
            f" ms, not from inside the {clip_ms} ms clip"
        )
        raise SystemExit(message)


def require_no_sounds(outcome: SoundOutcome) -> None:
    """Fail when a session that did not ask for sounds heard any."""
    _require_no_error(outcome)
    names = [one.sound.value for one in outcome.sounds]
    if names:
        message = f"a session that did not ask for sounds heard {names}"
        raise SystemExit(message)


def require_language(outcome: LiveOutcome, expected: Language) -> None:
    """Fail unless the live turn's final names `expected` as its language."""
    if outcome.language != expected.value:
        message = f"the final names {outcome.language}, expected {expected.value}"
        raise SystemExit(message)


def require_voiced_floor(wav: bytes, model: HearingModel) -> None:
    """Fail unless `wav` holds the voiced seconds `model` needs to name a language.

    A clip below the floor would be heard in the main language and prove nothing.
    """
    rate, pcm = pcm_from_wav(wav)
    voiced = voiced_seconds(pcm, rate)
    floor = voiced_floor(model)
    if voiced < floor:
        message = (
            f"the clip holds {voiced:.2f} voiced seconds, below the {floor} that"
            f" {model.value} needs to choose a language"
        )
        raise SystemExit(message)


def is_speaking_alone(health: Mapping[str, Mapping[str, object]]) -> bool:
    """Whether `/health` shows the voice ready and hearing not."""
    return (
        health["speaking"]["ready"] is True and health["hearing"]["ready"] is not True
    )


def require_hearing_ready(
    health: Mapping[str, Mapping[str, object]], model: str, *, healthcheck_passes: bool
) -> None:
    """Fail unless hearing runs the configured model and the healthcheck says so."""
    hearing = health["hearing"]
    if hearing["ready"] is not True or hearing["model"] != model:
        message = f"hearing is not ready with {model}: {dict(hearing)}"
        raise SystemExit(message)
    if not healthcheck_passes:
        message = "the healthcheck does not pass with hearing ready"
        raise SystemExit(message)


def duration_seconds(text: str) -> int:
    """The seconds of a rendered compose duration such as `30s` or `1m30s`."""
    return sum(
        int(count) * DURATION_SECONDS[unit]
        for count, unit in DURATION_PART.findall(text)
    )


def seconds_to_healthy(
    started_at: str, health_log: Iterable[Mapping[str, Any]]
) -> float:
    """From a start to the first passing check that ended after it.

    `started_at` and the log entries are as `docker inspect` prints them; the log
    also holds the checks of earlier starts.
    """
    started = datetime.fromisoformat(started_at)
    for entry in health_log:
        ended = datetime.fromisoformat(entry["End"])
        if entry["ExitCode"] == 0 and ended > started:
            return (ended - started).total_seconds()
    message = "no healthcheck passed after the start"
    raise SystemExit(message)


def require_ready_within(seconds: float, start_period: str) -> None:
    """Fail unless the container was healthy before its `start_period` ended."""
    if seconds > duration_seconds(start_period):
        message = f"the service took {seconds:.0f} s to be healthy, past {start_period}"
        raise SystemExit(message)


def require_offer(health: Health, voices: Iterable[VoiceId]) -> None:
    """Fail unless `/health` offers exactly `voices`."""
    offered = set(health.speaking.voices)
    if offered != set(voices):
        message = f"/health offers {sorted(offered)}"
        raise SystemExit(message)


def require_gpu_voice_down(health: Health, voice: VoiceId) -> None:
    """Fail unless `voice` is not ready while speaking and hearing are."""
    voice_ready = health.speaking.voices[voice].ready
    if not (health.speaking.ready and health.hearing.ready) or voice_ready:
        message = (
            f"/health is not {voice} down beside a ready service: "
            f"speaking.ready={health.speaking.ready} "
            f"hearing.ready={health.hearing.ready} {voice}.ready={voice_ready}"
        )
        raise SystemExit(message)


def require_built_within(seconds: float, limit: int) -> None:
    """Fail when the build took longer than `limit` seconds."""
    if seconds > limit:
        message = f"the build took {seconds:.0f} s, past {limit} s"
        raise SystemExit(message)


def require_sealed_container(state: SealedState) -> None:
    """Fail naming each way the container is not healthy, read-only and non-root."""
    faults = [
        fault
        for broken, fault in (
            (state.health_status != "healthy", f"it is {state.health_status}"),
            (not state.read_only_root, "its root is not read-only"),
            (state.user == "0", "it runs as root"),
            (not state.speaking_ready, "speaking is not ready"),
            (state.root_writable, "its root is writable"),
        )
        if broken
    ]
    if faults:
        message = "the container is not sealed: " + ", ".join(faults)
        raise SystemExit(message)


def require_reach_of_key_server_alone(
    reach: Mapping[str, bool], key_server: str
) -> None:
    """Fail unless the key server answers and no other address does."""
    outside = sorted(
        address
        for address, answered in reach.items()
        if answered and address != key_server
    )
    if outside:
        message = f"the service reaches beyond the key server: {outside}"
        raise SystemExit(message)
    if not reach[key_server]:
        message = f"the key server {key_server} does not answer: {dict(reach)}"
        raise SystemExit(message)


def require_health_ready_without_key_server(
    health: Mapping[str, Mapping[str, object]],
) -> None:
    """Fail unless `/health` still shows the voice ready with the key server away."""
    if health["speaking"]["ready"] is not True:
        message = "/health does not stay honest while the key server is away"
        raise SystemExit(message)


def require_healthcheck_fails_without_model(*, healthcheck_passes: bool) -> None:
    """Fail when the healthcheck passes in a service that has no hearing model."""
    if healthcheck_passes:
        message = "the healthcheck passes without a hearing model"
        raise SystemExit(message)


def require_log_names_setting(log: str, setting: str) -> None:
    """Fail unless the service log names the `setting` it stopped for."""
    if setting not in log:
        message = f"the service did not stop for want of {setting}"
        raise SystemExit(message)


def require_teardown_clean(left: Iterable[str]) -> None:
    """Fail naming each removal that teardown could not make."""
    left = list(left)
    if left:
        message = "teardown left something: " + "; ".join(left)
        raise SystemExit(message)


def require_container_unrestarted(
    before: tuple[str, str, int], after: tuple[str, str, int]
) -> None:
    """Fail unless the container's id, start time and restart count are unchanged."""
    if after != before:
        message = f"the service container restarted: {before} became {after}"
        raise SystemExit(message)


def require_admitted_speak(reply: Reply) -> None:
    """Fail unless the speak of an admitted caller was answered with its audio."""
    if reply.status != HTTPStatus.OK:
        message = f"the admitted speak answered {reply.status}"
        raise SystemExit(message)
