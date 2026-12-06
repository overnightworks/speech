"""Stage proof: start the service, drive health and speak, then the contract client.

Drives itself under `probe-run`, which waits for the load, runs one heavy step at a
time, and leaves no process behind. Model weights stay in the Hugging Face and
Piper caches.
"""

# ruff: noqa: T201 - the proof prints its stage lines as the command line output

from __future__ import annotations

import functools
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import speaking_figures as figures
import speaking_marks
from hearing_client import Service, hear_file
from hearing_figures import speech_only, to_wire_rate
from proof_runtime import (
    CONCURRENT_EXTRA_WAIT_SECONDS,
    MARKED_SENTENCES,
    MARKED_TEXTS,
    PIPER_FIRST_BYTE_LIMIT_S,
    PIPER_PROOF_VOICE,
    PROOF_TEXTS,
    SECOND,
    SENTENCE,
    SENTENCES,
    Start,
    Started,
    enter_proof,
    measured_on,
    nvidia_compute_pids,
    nvidia_memory,
    proof_voice,
    run_under_probe_run,
    started_speech,
)
from shipped_catalogue import (
    PIPER_VOICES,
)
from speech_client.wire import (
    Health,
    Language,
    VoiceId,
)
from speech_service.config import load_settings
from wav_audio import pcm_from_wav

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )
    from contextlib import AbstractContextManager

    from speech_service.hearing_models import HearingModel

THIS_SCRIPT = Path(__file__).resolve()


def require_speaking(health: Health, voice: VoiceId) -> None:
    """End the proof when health does not offer `voice`."""
    if voice not in health.speaking.voices:
        message = f"speaking.voices does not offer {voice!r}: {health.speaking!r}"
        raise SystemExit(message)


def _prove_beside(
    service: Service,
    speak: figures.Speak,
    singles: Mapping[VoiceId, figures.VoiceFigures],
    hearing_model: HearingModel | None,
) -> tuple[dict[str, object], dict[str, object] | None]:
    """Two voices at once, then the hearing of one recording while they speak."""
    pair = figures.voice_pair(PIPER_VOICES)
    together = figures.prove_two_voices(speak, pair, SENTENCES, singles)
    if hearing_model is None:
        print("hear_beside_speaking skipped: no hearing model named")
        return together, None
    figures.require_hearing_loaded(
        hearing_model.value, ready=service.running.health.hearing.ready
    )
    wav, _first, _total = speak(SENTENCE, PIPER_PROOF_VOICE)
    rate, pcm = pcm_from_wav(wav)
    recording = speech_only(to_wire_rate(pcm, rate))
    hearing = figures.prove_hearing_beside_speaking(
        functools.partial(hear_file, service, Language.DE, recording),
        figures.speaking_tasks(speak, pair, SENTENCES),
        SENTENCE,
    )
    return together, hearing


def _prove_speaking(
    service: Service,
    speak: figures.Speak,
    voice: VoiceId,
    hearing_model: HearingModel | None,
    device: str,
) -> None:
    """Speak every Piper voice and the named one, then the steps that overlap them."""
    singles = figures.prove_each_voice(
        speak,
        PIPER_VOICES,
        SENTENCES,
        limit=PIPER_FIRST_BYTE_LIMIT_S,
    )
    speaking_marks.require_gives_marks(service.running.health, PIPER_VOICES)
    marks = speaking_marks.prove_marks(
        functools.partial(
            speaking_marks.speak_sse, service.base_url, minting=service.minting
        ),
        PIPER_VOICES,
        MARKED_TEXTS,
        sentences=MARKED_SENTENCES,
    )
    print("speak_sse_record", json.dumps(marks, sort_keys=True))
    if voice not in singles:
        figures.prove_speak_medians(
            speak,
            SENTENCE,
            voice,
            limit=PIPER_FIRST_BYTE_LIMIT_S,
            label="speak_wire_de",
        )
    figures.prove_concurrent_speak(
        speak,
        voice,
        (SENTENCE, SECOND),
        limit=PIPER_FIRST_BYTE_LIMIT_S,
        extra_wait_seconds=CONCURRENT_EXTRA_WAIT_SECONDS,
    )
    together, hearing = _prove_beside(service, speak, singles, hearing_model)
    record = figures.speaking_record(device, singles, together, hearing)
    print("speaking_record", json.dumps(record, sort_keys=True))


def contract_client_command(
    base_url: str, voice: VoiceId, minting_path: Path
) -> list[str]:
    """The contract client's argv: the minting file's path, never a key or a token."""
    client = Path(__file__).with_name("contract_client.py")
    return [
        sys.executable,
        str(client),
        "--minting-file",
        str(minting_path),
        base_url,
        voice.value,
    ]


def prove_contract(
    base_url: str,
    env: dict[str, str],
    voice: VoiceId,
    minting_path: Path,
    work_directory: Path,
) -> None:
    """Run the contract client as its own process; its failure ends the proof."""
    print("contract_client_start")
    completed = subprocess.run(  # noqa: S603 - argv is this interpreter and this repository's client script with no shell
        contract_client_command(base_url, voice, minting_path),
        check=False,
        cwd=work_directory,
        env=env,
        capture_output=True,
        text=True,
    )
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    if completed.returncode != 0:
        message = f"contract client failed: {completed.returncode}"
        raise SystemExit(message)


def prove(
    serve: Callable[[Start], AbstractContextManager[Started]] = started_speech,
    clock: Callable[[], float] = time.perf_counter,
) -> None:
    """Prove speaking on the service `serve` starts, then the contract client.

    The speak calls are timed on `clock`.
    """
    print("gpu_before", nvidia_memory())
    settings = load_settings()
    voice = proof_voice(settings.voices or frozenset())
    try:
        with serve(
            Start({*PIPER_VOICES, voice}, print, spoken_texts=PROOF_TEXTS)
        ) as started:
            service = started.service
            running = service.running
            print(
                "health_ready", json.dumps(running.health.model_dump(), sort_keys=True)
            )
            print("load_to_ready_s", f"{running.ready_seconds:.1f}")
            print(
                "gpu_compute_pids", nvidia_compute_pids(), f"speech_pid={running.pid}"
            )
            require_speaking(running.health, voice)
            print("gpu_resident", nvidia_memory())
            print("piper_cache", settings.voice_cache)
            _prove_speaking(
                service,
                functools.partial(
                    measured_on(clock), service.base_url, minting=service.minting
                ),
                voice,
                settings.hearing_model,
                settings.device,
            )
            prove_contract(
                service.base_url,
                started.environment,
                voice,
                started.minting_path,
                started.work_directory,
            )
            print("peak_rss_mib", f"{running.peak_rss_mib():.0f}")
        print("gpu_after", nvidia_memory())
        print("caches_kept")
        print("  huggingface:", settings.huggingface_cache)
        print("  piper:", settings.voice_cache)
        print("PROOF_OK")
    finally:
        print("gpu_released", nvidia_memory())


def main() -> None:
    """Run the stage proof, driving it through the fleet's `probe-run` form."""
    enter_proof(
        functools.partial(run_under_probe_run, script=THIS_SCRIPT),
        lambda _arguments: prove(),
    )


if __name__ == "__main__":
    main()
