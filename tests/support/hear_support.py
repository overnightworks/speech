"""A fake hearing engine, recordings and multipart bodies for the transcription wire."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from hearing_figures import to_wire_rate
from shipped_catalogue import CATALOGUE
from speech_client.wav_head import wav_header
from speech_client.wire import (
    MODEL,
    TRANSCRIPTIONS_PATH,
    Language,
    VoiceId,
)
from speech_service.clock import LoopClock
from speech_service.config import Settings
from speech_service.control import create_control_app
from speech_service.hearing import DRAIN_TURN_SECONDS, Heard, Hearing
from speech_service.service import Runtime, RuntimeDependencies
from tests.support.detector_support import LevelDetector
from tests.support.fakes_support import FakeSpeaking, sine_pcm
from tests.support.identity_support import valid_callers, valid_headers
from tests.support.poll_support import wait_until_on_loop
from tests.support.speak_support import SpeakCall, speak_scope
from wav_audio import pcm_from_wav

if TYPE_CHECKING:
    import wave
    from collections.abc import Mapping

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from httpx2 import Response as ClientResponse
    from piper.config import SynthesisConfig

    from speech_service.clock import Clock
    from speech_service.sound_events import SoundTaggers

NEIN_DANKE = Path(__file__).parents[1] / "fixtures" / "speech" / "nein_danke.wav"
BOUNDARY = "recording-boundary"
MULTIPART = f"multipart/form-data; boundary={BOUNDARY}"
RECORDING_RATE = 22_050
HEARD_TEXT = "Guten Tag"
WAIT_SECONDS = 5.0
PIPER_WIRE_RATE = 24_000


class VoiceWithDurationNoise:
    """A Piper voice that pauses inside a sentence unless its durations are fixed."""

    def synthesize_wav(
        self,
        text: str,
        wav_file: wave.Wave_write,
        syn_config: SynthesisConfig | None = None,
    ) -> None:
        """Each sentence as two halves of speech with a pause between them."""
        pause = 0.1 if syn_config and syn_config.noise_w_scale == 0.0 else 0.6
        wav_file.setparams((1, 2, PIPER_WIRE_RATE, 0, "NONE", "not compressed"))
        rate, phrase = pcm_from_wav(NEIN_DANKE.read_bytes())
        half = to_wire_rate(phrase, rate)
        for _ in re.split(r"(?<=\.) ", text):
            wav_file.writeframes(half + bytes(int(2 * PIPER_WIRE_RATE * pause)) + half)


class FakeHearing:
    """A hearing engine at the port: it answers a fixed text, or holds its decode.

    It says it heard in `heard_in`, or in the main language of the set when unset.
    """

    model_name = "fake-ear"

    def __init__(
        self,
        text: str = HEARD_TEXT,
        *,
        load_error: Exception | None = None,
        hold: bool = False,
        hold_load: bool = False,
    ) -> None:
        """Answer `text`; fail the load with `load_error`; hold decodes if `hold`.

        With `hold_load` the load waits for `load_release`, announced by `load_entered`.
        """
        self.text = text
        self._load_error = load_error
        self.load_entered = threading.Event()
        self.load_release = threading.Event()
        if not hold_load:
            self.load_release.set()
        self.closed = 0
        self.heard: list[tuple[int, tuple[Language, ...]]] = []
        self.heard_voiced: list[float] = []
        self.heard_in: Language | None = None
        self.measures: tuple[float, float] | None = None
        self.entered = threading.Event()
        self.release = threading.Event()
        if not hold:
            self.release.set()
        self._guard = threading.Lock()
        self._active = 0
        self.most_concurrent = 0
        self.fail_transcription = False

    def load(self) -> None:
        """Wait for the test's release, then raise the load error, if one was set."""
        self.load_entered.set()
        self.load_release.wait(WAIT_SECONDS)
        if self._load_error is not None:
            raise self._load_error

    def open_detector(self) -> LevelDetector:
        """A detector that hears loud windows as speech."""
        return LevelDetector()

    def transcribe(
        self,
        pcm: bytes,
        languages: tuple[Language, ...],
        voiced_seconds: float = 0.0,
    ) -> Heard:
        """Record the audio and the set, wait for the test's release, answer."""
        with self._guard:
            self.heard.append((len(pcm), languages))
            self.heard_voiced.append(voiced_seconds)
            self._active += 1
            self.most_concurrent = max(self.most_concurrent, self._active)
        try:
            self.entered.set()
            if not self.release.wait(timeout=WAIT_SECONDS):
                message = "the decode was never released"
                raise TimeoutError(message)
            if self.fail_transcription:
                raise RuntimeError(self.text)
            language = self.heard_in or languages[0]
            if self.measures is None:
                return Heard(self.text, language)
            return Heard(self.text, language, *self.measures)
        finally:
            with self._guard:
                self._active -= 1

    def close(self) -> None:
        """Count a release of the engine's resources."""
        self.closed += 1


def loaded(
    engine: FakeHearing | None,
    clock: Clock | None = None,
    *,
    sounds: SoundTaggers | None = None,
    drain_turn_seconds: float = DRAIN_TURN_SECONDS,
) -> Hearing:
    """Hearing over `engine` and `sounds`, loaded; its deadlines are on `clock`."""
    hearing = Hearing(
        engine,
        clock or LoopClock(),
        sounds=sounds,
        drain_turn_seconds=drain_turn_seconds,
    )
    hearing.load()
    return hearing


def hear_runtime(engine: FakeHearing | None, clock: Clock | None = None) -> Runtime:
    """A runtime whose voice speaks and whose hearing is `engine`, loaded on `clock`."""
    return Runtime(
        {VoiceId.THORSTEN: FakeSpeaking()},
        memory_probe=lambda: 0,
        hearing=loaded(engine, clock),
        dependencies=RuntimeDependencies(catalogue=CATALOGUE),
    )


def hear_app(runtime: Runtime, **settings: float) -> FastAPI:
    """The private app over `runtime`."""
    return create_control_app(Settings(**settings), runtime, valid_callers())


def recording(seconds: float = 0.5) -> bytes:
    """A WAV file of a tone `seconds` long."""
    pcm = sine_pcm(seconds, RECORDING_RATE)
    return wav_header(RECORDING_RATE, len(pcm)) + pcm


def multipart_body(
    fields: Mapping[str, str] | None = None, file: bytes | None = None
) -> bytes:
    """A multipart form of `fields` and, unless `file` is None, the file `file`.

    `fields` default to the one model name.
    """
    sent = {"model": MODEL} if fields is None else fields
    parts = [
        (
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"'
            f"\r\n\r\n{value}\r\n"
        ).encode()
        for name, value in sent.items()
    ]
    if file is not None:
        parts.append(
            (
                f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; '
                'filename="recording.wav"\r\nContent-Type: audio/wav\r\n\r\n'
            ).encode()
            + file
            + b"\r\n"
        )
    return b"".join(parts) + f"--{BOUNDARY}--\r\n".encode()


def post_recording(
    client: TestClient,
    body: bytes,
    headers: Mapping[str, str] | None = None,
) -> ClientResponse:
    """POST `body` to the transcriptions path; `headers` default to a valid pair."""
    sent = valid_headers() if headers is None else headers
    return client.post(
        TRANSCRIPTIONS_PATH, content=body, headers={"content-type": MULTIPART, **sent}
    )


def hear_call(app: FastAPI, body: bytes | None = None) -> SpeakCall:
    """Start a transcription request now; `body` defaults to a valid recording."""
    scope = speak_scope(path=TRANSCRIPTIONS_PATH, content_type=MULTIPART)
    return SpeakCall(app, body or multipart_body(file=recording()), scope)


def hear_call_begun(app: FastAPI) -> SpeakCall:
    """Start a transcription request whose body is half sent, until `finish_upload`."""
    body = multipart_body(file=recording())
    half = len(body) // 2
    scope = speak_scope(path=TRANSCRIPTIONS_PATH, content_type=MULTIPART)
    return SpeakCall(app, body[:half], scope, held_back=body[half:])


def hearing_gate_is_free(runtime: Runtime) -> bool:
    """Whether the hearing gate is free: no request left its lease behind."""
    lease = runtime.hearing.gate.try_acquire()
    if lease is None:
        return False
    lease.close()
    return True


async def hearing_gate_is_taken(runtime: Runtime) -> None:
    """Return once a request holds the hearing gate; its decode is then submitted."""
    await wait_until_on_loop(
        lambda: not hearing_gate_is_free(runtime),
        within=WAIT_SECONDS,
        waited_for="a request to hold the hearing gate",
    )


def write_snapshot(
    repository: str, *, revision: str, cache_dir: Path, allow_patterns: list[str]
) -> str:
    """The Hugging Face downloader's work: the files of `revision` in the cache."""
    snapshot = (
        cache_dir / f"models--{repository.replace('/', '--')}" / "snapshots" / revision
    )
    snapshot.mkdir(parents=True)
    for filename in allow_patterns:
        artifact = snapshot / filename
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("weights")
    return str(snapshot)
