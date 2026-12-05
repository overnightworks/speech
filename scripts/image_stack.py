"""What the image proof drives: Docker, Compose and the caller container."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx2

import hearing_figures as figures
from image_judgement import (
    MemoryCounts,
    TmpUsage,
    minting_for,
    proof_caller,
    require_admitted_speak,
    require_marked_wav,
    seconds_to_healthy,
)
from proof_minting import TokenPair, mint_pair
from prove_speech import SENTENCES
from shipped_catalogue import first_language
from speech_client.realtime_wire import SoundName
from speech_client.utterances import HeardSound
from speech_client.wire import (
    CONTENT_TYPE_HEADER,
    HEALTH_PATH,
    MODEL,
    SPEECH_PATH,
    TRANSCRIPTIONS_PATH,
    Language,
    ResponseFormat,
    TranscriptionRequest,
    speech_request_body,
    speech_request_headers,
)
from speech_service.config import Settings
from speech_service.pcm import LIVE_INPUT_RATE, wav_header
from wav_audio import pcm_from_wav

if TYPE_CHECKING:
    from collections.abc import Mapping

    from image_judgement import ProofCaller
    from proof_minting import Minting
    from speech_client.wire import VoiceId
    from speech_service.config import CallerConfig

REPOSITORY: Final = Path(__file__).resolve().parents[1]
FIXTURES: Final = REPOSITORY / "tests" / "fixtures" / "image"
PROOF_COMPOSE: Final = FIXTURES / "compose.proof.yaml"
PROOF_TABLE: Final = FIXTURES / "speech.toml"
# The proof's compose files name the run's image through this variable.
IMAGE_ENV: Final = "PROOF_IMAGE"
PROJECT_PREFIX: Final = "speech-proof-"
SERVICE: Final = "speech"
KEY_SERVER: Final = "key-server"
LIVE_PACE_SECONDS: Final = 0.05
LIVE_WAIT_SECONDS: Final = 120
# The tagger's windows are scored after the audio reaches the service; a CPU image
# needs this long to have scored the last one.
SOUND_SETTLE_SECONDS: Final = 15
MEMORY_PEAK_FILE: Final = "/sys/fs/cgroup/memory.peak"
MEMORY_CURRENT_FILE: Final = "/sys/fs/cgroup/memory.current"
MEMORY_EVENTS_FILE: Final = "/sys/fs/cgroup/memory.events"
# `docker update` cannot lift a cap, only set a higher one.
UNCAPPED_MIB: Final = 2**20
HEALTHY_TIMEOUT_SECONDS: Final = 120
STOP_TIMEOUT_SECONDS: Final = 5
HEARING_LANGUAGE: Final = Language.DE.value


def new_project() -> str:
    """A compose project name no other run shares; the run's image carries it too."""
    return PROJECT_PREFIX + uuid.uuid4().hex[:12]


def caller_service(app: str) -> str:
    """The proof's caller container for `app`, on that app's network."""
    return f"caller-{app}"


@dataclass(frozen=True)
class Reply:
    """One answer, or the lack of it, as the caller container saw it."""

    status: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Compose:
    """`docker compose` for the proof's project over some files."""

    files: tuple[Path, ...]
    environment: Mapping[str, str]
    project: str

    def with_files(self, files: tuple[Path, ...]) -> Compose:
        """The same project over `files`."""
        return Compose(files, self.environment, self.project)

    def command(self, *arguments: str) -> list[str]:
        """The full argv of one compose subcommand."""
        files = [argument for file in self.files for argument in ("-f", str(file))]
        return [
            "docker",
            "compose",
            "--project-directory",
            str(REPOSITORY),
            "-p",
            self.project,
            *files,
            *arguments,
        ]

    def run(
        self, *arguments: str, stdin: str | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        """Run one compose subcommand; with `check`, a failure ends the proof."""
        completed = subprocess.run(  # noqa: S603 - docker with this repository's files and fixed arguments
            self.command(*arguments),
            input=stdin,
            env={**os.environ, **self.environment, IMAGE_ENV: self.project},
            capture_output=True,
            text=True,
            check=False,
        )
        if check and completed.returncode != 0:
            message = (
                f"compose {arguments[0]} failed: {completed.stderr.strip()[-600:]}"
            )
            raise SystemExit(message)
        return completed

    def up(self, *services: str, recreate: bool = False) -> None:
        """Start `services` (all, when none) and wait until they are healthy."""
        flags = ["--detach", "--no-build", "--wait"]
        flags += ["--wait-timeout", str(HEALTHY_TIMEOUT_SECONDS)]
        flags += ["--no-deps"] if services else []
        flags += ["--force-recreate"] if recreate else []
        self.run("up", *flags, *services)


def docker(*arguments: str, stdin: str | None = None) -> str:
    """Run one docker command; a failure ends the proof."""
    completed = subprocess.run(  # noqa: S603 - docker with fixed arguments
        ["docker", *arguments],  # noqa: S607 - docker is the host's own client
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        message = f"docker {arguments[0]} failed: {completed.stderr.strip()[-600:]}"
        raise SystemExit(message)
    return completed.stdout


def image_environment(image: str) -> dict[str, str]:
    """The environment `image` carries itself, as `docker image inspect` lists it."""
    entries = json.loads(
        docker("image", "inspect", "--format", "{{json .Config.Env}}", image)
    )
    return {
        name: value for name, _, value in (entry.partition("=") for entry in entries)
    }


def container_of(compose: Compose, service: str) -> str:
    """The id of the one container of `service`."""
    return compose.run("ps", "--quiet", service).stdout.strip()


def run_in(
    compose: Compose, container: str, fixture: str, specification: object
) -> str:
    """Run a fixture script in `container` with `specification` on its input."""
    script = (FIXTURES / fixture).read_text()
    return compose.run(
        "exec", "-T", container, "python", "-c", script,
        stdin=json.dumps(specification),
    ).stdout  # fmt: skip


def send(
    compose: Compose,
    caller: str,
    url: str,
    headers: Mapping[str, str],
    body: bytes | None,
) -> Reply:
    """Send one request from inside a caller container; no answer ends the proof."""
    specification = {
        "url": url,
        "method": "GET" if body is None else "POST",
        "headers": dict(headers),
        "body": base64.b64encode(body or b"").decode("ascii"),
    }
    answer = json.loads(run_in(compose, caller, "caller.py", specification))
    if "error" in answer:
        message = f"no answer from {url}: {answer['error']}"
        raise SystemExit(message)
    return Reply(answer["status"], base64.b64decode(answer["body"]), answer["headers"])


@dataclass(frozen=True)
class RecordingForm:
    """A transcription request's multipart body and the header that names it."""

    content_type: str
    body: bytes


def recording_form(wav: bytes, language: str) -> RecordingForm:
    """The multipart request of `wav` in `language`; the language is sent as given."""
    fields = TranscriptionRequest(model=MODEL).model_dump(mode="json")
    request = httpx2.Request(
        "POST",
        "http://form.invalid",  # NOSONAR(S5332) never sent
        data={**fields, "language": language},
        files={"file": ("recording.wav", wav, "audio/wav")},
    )
    return RecordingForm(request.headers["content-type"], request.read())


def form_of_size(body_bytes: int, language: str) -> RecordingForm:
    """A request whose body is `body_bytes` long, around a silent marked WAV."""
    empty = len(recording_form(b"", language).body)
    header = wav_header(LIVE_INPUT_RATE)
    audio_bytes = body_bytes - empty - len(header)
    wav = wav_header(LIVE_INPUT_RATE, audio_bytes) + bytes(audio_bytes)
    return recording_form(wav, language)


def live_frames(wav: bytes) -> list[str]:
    """A speak answer as the base64 frames a live client sends, with closing silence."""
    rate, pcm = pcm_from_wav(wav)
    frames = figures.frames_with_closing_silence(figures.to_wire_rate(pcm, rate))
    return [base64.b64encode(frame).decode("ascii") for frame in frames]


@dataclass(frozen=True)
class LiveOutcome:
    """How a live turn ended: its final and partials, or the error that stopped it."""

    final: str | None
    partials: tuple[str, ...]
    error: str | None
    language: str | None = None


@dataclass(frozen=True)
class SoundOutcome:
    """How a sound turn ended: the sounds it heard, or the error that stopped it."""

    sounds: tuple[HeardSound, ...]
    error: str | None


@dataclass
class Session:
    """What the cells share: the stack, the callers and what the log must lack.

    `speaker` is the caller the cells speak as; `tokens` and `heard` are what the log
    must not hold.
    """

    compose: Compose
    config: CallerConfig
    speaker: ProofCaller
    signing: Minting
    tokens: list[str]
    heard: list[str]
    logs: list[str]

    def as_app(self, app: str) -> Session:
        """The session speaking as another app of the table."""
        return Session(
            self.compose,
            self.config,
            proof_caller(self.config, app),
            self.signing,
            self.tokens,
            self.heard,
            self.logs,
        )

    def with_compose(self, compose: Compose) -> Session:
        """The session over another stack of the same project."""
        return Session(
            compose,
            self.config,
            self.speaker,
            self.signing,
            self.tokens,
            self.heard,
            self.logs,
        )

    @property
    def caller(self) -> str:
        """The caller container of the session's app."""
        return caller_service(self.speaker.app)

    @property
    def service_url(self) -> str:
        """The service as the caller container reaches it."""
        port = Settings.model_fields["port"].default
        return f"http://{SERVICE}:{port}"  # NOSONAR(S5332) internal compose network

    def pair(self, minting: Minting | None = None) -> TokenPair:
        """Fresh tokens, remembered for the log check."""
        pair = mint_pair(
            minting or minting_for(self.config, self.speaker, self.signing)
        )
        self.tokens += [pair.workload, pair.person]
        return pair

    def speak(self, headers: Mapping[str, str], voice: VoiceId) -> Reply:
        """Post the proof sentence of the voice's language from the caller container."""
        language = first_language(voice)
        return send(
            self.compose,
            self.caller,
            self.service_url + SPEECH_PATH,
            headers,
            speech_request_body(
                SENTENCES[language], voice, ResponseFormat.WAV, language
            ),
        )

    def admitted_headers(self) -> dict[str, str]:
        """The headers of a call the service admits."""
        pair = self.pair()
        return speech_request_headers(
            workload_token=pair.workload, person_token=pair.person
        )

    def health(self) -> dict[str, dict[str, object]]:
        """`/health` as the caller container reads it."""
        reply = send(
            self.compose, self.caller, self.service_url + HEALTH_PATH, {}, None
        )
        return json.loads(reply.body)

    def post_recording(self, headers: Mapping[str, str], form: RecordingForm) -> Reply:
        """Post one recording form to the file route from the caller container."""
        no_json = {k: v for k, v in headers.items() if k != CONTENT_TYPE_HEADER}
        return send(
            self.compose,
            self.caller,
            self.service_url + TRANSCRIPTIONS_PATH,
            {**no_json, CONTENT_TYPE_HEADER: form.content_type},
            form.body,
        )

    def hear(self, headers: Mapping[str, str], wav: bytes, language: str) -> Reply:
        """Post `wav` to the file route."""
        return self.post_recording(headers, recording_form(wav, language))

    def hear_live(
        self,
        tokens: TokenPair | None,
        wav: bytes,
        languages: tuple[Language, ...] = (Language.DE,),
    ) -> LiveOutcome:
        """One live turn in a session of `languages`, from the caller container.

        Without `tokens` the session offers empty ones, as a caller with none would.
        """
        answer = self._live(tokens, wav, languages)
        return LiveOutcome(
            answer.get("final"),
            tuple(answer.get("partials", ())),
            answer.get("error"),
            answer.get("language"),
        )

    def hear_sounds(
        self, tokens: TokenPair, wav: bytes, *, asking: bool
    ) -> SoundOutcome:
        """The sounds a session hears in `wav`, with or without asking for them."""
        answer = self._live(
            tokens,
            wav,
            (Language.DE,),
            sound_detection=asking,
            settle_seconds=SOUND_SETTLE_SECONDS,
        )
        return SoundOutcome(
            tuple(
                HeardSound(
                    SoundName(heard["sound"]),
                    heard["audio_start_ms"],
                    heard["audio_end_ms"],
                )
                for heard in answer.get("sounds", ())
            ),
            answer.get("error"),
        )

    def _live(
        self,
        tokens: TokenPair | None,
        wav: bytes,
        languages: tuple[Language, ...],
        *,
        sound_detection: bool = False,
        settle_seconds: float | None = None,
    ) -> dict[str, Any]:
        offered = tokens or TokenPair(workload="", person="")
        specification = {
            "base_url": self.service_url,
            "workload_token": offered.workload,
            "person_token": offered.person,
            "languages": [language.value for language in languages],
            "frames": live_frames(wav),
            "pace_seconds": LIVE_PACE_SECONDS,
            "wait_seconds": LIVE_WAIT_SECONDS,
            "sound_detection": sound_detection,
            "settle_seconds": settle_seconds,
        }
        return json.loads(run_in(self.compose, self.caller, "live.py", specification))

    def tmp_usage(self) -> TmpUsage:
        """The filesystem's own count of the service's /tmp now."""
        output = run_in(self.compose, SERVICE, "tmp_usage.py", None)
        return TmpUsage(**json.loads(output))

    def memory_peak_mib(self) -> int:
        """The service container's peak memory since it started, from its cgroup."""
        return self._cgroup_mib(MEMORY_PEAK_FILE)

    def memory_current_mib(self) -> int:
        """The service container's memory in use now, from its cgroup."""
        return self._cgroup_mib(MEMORY_CURRENT_FILE)

    def _cgroup_mib(self, path: str) -> int:
        figure = self.compose.run("exec", "-T", SERVICE, "cat", path)
        return int(figure.stdout) // 2**20

    def cap_memory(self, mebibytes: int) -> None:
        """Cap the service container's memory, and its swap with it, in place."""
        cap = f"{mebibytes}m"
        container = container_of(self.compose, SERVICE)
        docker("update", "--memory", cap, "--memory-swap", cap, container)

    def memory_counts(self) -> MemoryCounts:
        """The service container's restarts and its cgroup's kills for memory."""
        container = container_of(self.compose, SERVICE)
        restarts = docker("inspect", "--format", "{{.RestartCount}}", container)
        events = self.compose.run("exec", "-T", SERVICE, "cat", MEMORY_EVENTS_FILE)
        return MemoryCounts(int(restarts), oom_kills(events.stdout))

    def collect_log(self) -> None:
        """Keep the service's log so far; a recreated container loses its own."""
        self.logs.append(self.compose.run("logs", "--no-color", SERVICE).stdout)


def oom_kills(events: str) -> int:
    """The `oom_kill` count of a cgroup's `memory.events` file."""
    counts = dict(map(str.split, events.splitlines()))
    return int(counts["oom_kill"])


def service_config(compose: Compose) -> dict[str, Any]:
    """The service as it runs: compose's rendering over its image's environment."""
    rendered = json.loads(compose.run("config", "--format", "json").stdout)
    service = rendered["services"][SERVICE]
    environment = {**image_environment(compose.project), **service["environment"]}
    return {**service, "environment": environment}


def speak_marked(session: Session, voice: VoiceId | None = None) -> bytes:
    """One admitted speak of `voice` or the speaker's; the WAV carries the AI mark."""
    reply = session.speak(session.admitted_headers(), voice or session.speaker.voice)
    require_admitted_speak(reply)
    require_marked_wav(reply.body)
    return reply.body


def start_with(session: Session, override: Path) -> Compose:
    """Recreate the service with `override` over the proof's files, without waiting."""
    session.collect_log()
    stack = session.compose.with_files((*session.compose.files, override))
    stack.run("up", "--detach", "--no-build", "--no-deps", "--force-recreate", SERVICE)
    return stack


def healthcheck_passes(compose: Compose, healthcheck: Mapping[str, list[str]]) -> bool:
    """Whether the rendered healthcheck, run in the service container, passes."""
    command = healthcheck["test"][1:]  # after the CMD marker
    return compose.run("exec", "-T", SERVICE, *command, check=False).returncode == 0


def seconds_until_healthy(compose: Compose) -> float:
    """From the service container's start to its first passing healthcheck."""
    state = json.loads(docker("inspect", container_of(compose, SERVICE)))[0]["State"]
    return seconds_to_healthy(state["StartedAt"], state["Health"]["Log"])


def remove_image(project: str) -> subprocess.CompletedProcess[str]:
    """Remove the image a run built under `project`."""
    return subprocess.run(  # noqa: S603 - docker with fixed arguments
        ["docker", "image", "rm", "--force", project],  # noqa: S607 - docker is the host's own client
        capture_output=True,
        text=True,
        check=False,
    )


@dataclass(frozen=True)
class Teardown:
    """What teardown did: a failed proof's log tail and the removals that failed."""

    tail: str | None
    left: list[str]


def teardown(compose: Compose, *, failed: bool) -> Teardown:
    """Remove the proof's containers, networks, volumes and image.

    Every removal is tried; the ones that failed are named.
    """
    tail = None
    if failed:
        logs = compose.run("logs", "--no-color", "--tail", "30", check=False)
        tail = f"{logs.stdout}\n{logs.stderr}"
    attempts = {
        "compose down": compose.run(
            "down",
            "--volumes",
            "--remove-orphans",
            "--timeout",
            str(STOP_TIMEOUT_SECONDS),
            check=False,
        ),
        "docker image rm": remove_image(compose.project),
    }
    left = [
        f"{what} failed: {done.stderr.strip()[-300:]}"
        for what, done in attempts.items()
        if done.returncode != 0
    ]
    return Teardown(tail=tail, left=left)
