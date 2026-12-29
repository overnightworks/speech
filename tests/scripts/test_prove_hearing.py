"""The hearing proof: its command line, record, wait, memory peak and taken card."""

from __future__ import annotations

import contextlib
import json
import re
import tomllib
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx2
import pytest

import hearing_card
import prove_hearing
from speech_client.outcomes import Refused, Unreachable
from speech_client.wire import Health, RefusalCode, VoiceId, refusal
from speech_service.hearing_models import HearingModel, fetch_model
from tests.support.answer_support import returning
from tests.support.hearing_health_support import HEALTH_NO_HEARING, HEALTH_READY
from tests.support.hearing_service_support import service_at
from tests.support.nvidia_support import FakeNvidiaSmi
from tests.support.record_support import entry, mapping, sequence
from tests.support.transcription_support import VoiceWithDurationNoise, write_snapshot

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    import argparse
    from collections.abc import Generator

    import hearing_client
    from speech_client.hearing import HearingOutcome
    from tests.support.answer_support import Answer

RUNS = "7"
REFUSED_LIVE = Refused(refusal(RefusalCode.UNAVAILABLE))
HELD_MIB = 512


def command(*changes: str) -> list[str]:
    return [
        "--device",
        "cpu",
        "--hearing-model",
        "small",
        "--record",
        "record.json",
        *changes,
    ]


def test_the_device_the_models_and_the_paths_come_from_the_command_line() -> None:
    arguments = prove_hearing.parse_arguments(
        command("--hearing-model", "large-v3", "--runs", RUNS)
    )

    assert arguments.device == "cpu"
    assert arguments.hearing_models == [HearingModel.SMALL, HearingModel.LARGE_V3]
    assert arguments.record == Path("record.json")
    assert arguments.runs == int(RUNS)


def test_a_record_in_a_missing_directory_is_refused_before_anything_starts(
    tmp_path: Path,
) -> None:
    arguments = command("--record", str(tmp_path / "missing" / "record.json"))

    with pytest.raises(SystemExit):
        prove_hearing.parse_arguments(arguments)


def test_the_runs_default_to_the_fewest_a_median_needs() -> None:
    assert (
        prove_hearing.parse_arguments(command()).runs == prove_hearing.figures.MIN_RUNS
    )


def test_fewer_runs_than_a_median_needs_are_refused() -> None:
    arguments = command("--runs", "4")

    with pytest.raises(SystemExit):
        prove_hearing.parse_arguments(arguments)


@pytest.mark.parametrize("missing", ["--device", "--hearing-model", "--record"])
def test_a_command_without_a_required_option_is_refused(missing: str) -> None:
    arguments = command()
    position = arguments.index(missing)
    del arguments[position : position + 2]

    with pytest.raises(SystemExit):
        prove_hearing.parse_arguments(arguments)


def test_a_model_missing_from_the_cache_names_the_command_that_fetches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPEECH_HUGGINGFACE_CACHE", str(tmp_path))

    with pytest.raises(SystemExit, match=r"fetch it with: (\S+) small") as refused:
        prove_hearing.require_cached_models([HearingModel.SMALL])

    hinted = re.search(r"fetch it with: (\S+) small", str(refused.value))
    scripts = tomllib.loads(
        (Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["scripts"]
    assert hinted is not None
    assert scripts[hinted[1]] == "speech_service.fetch_hearing_model:main"


def test_cached_models_pass_the_check_before_anything_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPEECH_HUGGINGFACE_CACHE", str(tmp_path))
    fetch_model(HearingModel.SMALL, tmp_path, write_snapshot)

    prove_hearing.require_cached_models([HearingModel.SMALL])


def test_the_card_is_asked_for_its_memory_only_on_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeNvidiaSmi(tmp_path, monkeypatch).use(HELD_MIB)

    assert prove_hearing.card_line("cuda").startswith(str(HELD_MIB))
    assert prove_hearing.card_line("cpu") == "not applicable"


def test_the_resident_memory_with_a_voice_includes_what_its_synthesis_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    card = FakeNvidiaSmi(tmp_path, monkeypatch)
    card.use(1000)
    service = service_at()
    synthesis_mib = 700

    @contextlib.contextmanager
    def serve(*_: str) -> Generator[hearing_client.Service]:
        yield service

    def speak(*_: object) -> tuple[bytes, float, float]:
        card.use(1000 + synthesis_mib)
        return b"", 0.0, 0.0

    ports = prove_hearing.Ports(serve=serve, speak=speak, hear=returning((0.0, "")))

    peak = prove_hearing.measure_peak(
        "cuda", "small", prove_hearing.PIPER_PROOF_VOICE, b"", ports
    )

    assert peak["warmed_resident_over_baseline_mib"] == synthesis_mib


@contextlib.contextmanager
def sampled_before_and_after() -> Generator[hearing_card.MemorySampler]:
    """A sampler that saw the card only before the allocation and after teardown."""
    sampler = hearing_card.MemorySampler()
    sampler.samples = [1010, 1005]
    yield sampler


def test_the_peak_is_never_below_the_warmed_resident_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    card = FakeNvidiaSmi(tmp_path, monkeypatch)
    card.use(1000)
    synthesis_mib = 700

    @contextlib.contextmanager
    def serve(*_: str) -> Generator[hearing_client.Service]:
        yield service_at()

    def speak(*_: object) -> tuple[bytes, float, float]:
        card.use(1000 + synthesis_mib)
        return b"", 0.0, 0.0

    ports = prove_hearing.Ports(
        serve=serve,
        speak=speak,
        hear=returning((0.0, "")),
        sample=sampled_before_and_after,
    )

    peak = prove_hearing.measure_peak(
        "cuda", "small", prove_hearing.PIPER_PROOF_VOICE, b"", ports
    )

    assert peak["peak_over_baseline_mib"] == synthesis_mib
    assert peak["peak_sampled_every_seconds"] == prove_hearing.MEMORY_SAMPLE_SECONDS


def test_the_record_names_the_clips_a_language_was_measured_with() -> None:
    german = prove_hearing.LANGUAGES[0]

    def clips_recorded(question: bytes) -> object:
        record = prove_hearing.measure_language(
            service_at(),
            german,
            prove_hearing.Clip(question, b"long turn"),
            5,
            prove_hearing.Ports(live=_one_delta_turn, hear=returning((0.5, "Wie"))),
        )
        return record["clip_sha256"]

    first = clips_recorded(b"one")
    again = clips_recorded(b"one")
    other = clips_recorded(b"another")

    assert again == first
    assert other != first


def test_both_languages_run_in_one_fixed_order_for_every_clip() -> None:
    handed: list[tuple[object, ...]] = []

    async def live(
        _: object, allowed: tuple[object, ...], __: bytes
    ) -> prove_hearing.LiveTurn:
        handed.append(allowed)
        return await _one_delta_turn(_, allowed, b"")

    english = prove_hearing.LANGUAGES[1]

    prove_hearing.measure_language(
        service_at(),
        english,
        prove_hearing.Clip(b"question", b"long turn"),
        5,
        prove_hearing.Ports(live=live, hear=returning((0.5, "Wie"))),
    )

    two_languages = [allowed for allowed in handed if len(allowed) > 1]
    assert two_languages
    assert set(two_languages) == {
        (prove_hearing.Language.DE, prove_hearing.Language.EN)
    }


def test_an_english_long_turn_stays_one_turn_whatever_the_durations() -> None:
    clip = prove_hearing.english_clip(
        VoiceWithDurationNoise(), prove_hearing.ENGLISH_LONG_TURN
    )

    prove_hearing.figures.check_continuous_turn(clip)


async def _one_delta_turn(_: object, __: object, ___: bytes) -> prove_hearing.LiveTurn:
    return prove_hearing.LiveTurn(
        2.0, (2.5,), ("Wie",), 6.0, "Wie", prove_hearing.Language.DE, None
    )


def test_a_language_measured_with_one_delta_in_its_long_turn_is_not_measured() -> None:
    runs = 5
    question, long_turn = b"question", b"long turn"
    german = prove_hearing.LANGUAGES[0]

    async def hear_turn(_: object, __: object, pcm: bytes) -> prove_hearing.LiveTurn:
        deltas = ("Wie",) if pcm == long_turn else ("Wie", "spät")
        return prove_hearing.LiveTurn(
            2.0,
            tuple(2.5 + index for index in range(len(deltas))),
            deltas,
            6.0,
            "Wie spät",
            prove_hearing.Language.DE,
            None,
        )

    def hear_recording(_: object, __: object, ___: bytes) -> tuple[float, str]:
        return 0.5, "Wie spät"

    record = prove_hearing.measure_language(
        service_at(),
        german,
        prove_hearing.Clip(question, long_turn),
        runs,
        prove_hearing.Ports(live=hear_turn, hear=hear_recording),
    )
    models = {
        "small": {
            "status": prove_hearing.figures.StageStatus.MEASURED,
            "languages": {german.code.value: record},
        }
    }

    assert entry(record, "question", "live", "runs_with_partial") == runs
    assert prove_hearing.figures.not_measured(["small"], models, {}) == [
        f"small languages {german.code.value} long_turn live growing_deltas"
    ]


def test_the_long_turn_runs_one_and_two_languages_interleaved_once_per_run() -> None:
    german = prove_hearing.LANGUAGES[0]
    runs = 5
    long_turn = b"long turn"
    handed: list[tuple[object, ...]] = []

    async def live(
        _: object, allowed: tuple[object, ...], pcm: bytes
    ) -> prove_hearing.LiveTurn:
        if pcm == long_turn:
            handed.append(allowed)
        return await _one_delta_turn(_, allowed, pcm)

    record = prove_hearing.measure_language(
        service_at(),
        german,
        prove_hearing.Clip(b"question", long_turn),
        runs,
        prove_hearing.Ports(live=live, hear=returning((0.5, "Wie"))),
    )

    assert handed == [(german.code,), prove_hearing.BOTH_LANGUAGES] * runs
    assert entry(record, "long_turn", "two_languages", "runs") == runs


def test_the_question_reports_its_language_step_without_a_limit() -> None:
    german = prove_hearing.LANGUAGES[0]
    runs = 5

    record = prove_hearing.measure_language(
        service_at(),
        german,
        prove_hearing.Clip(b"question", b"long turn"),
        runs,
        prove_hearing.Ports(live=_one_delta_turn, hear=returning((0.5, "Wie"))),
    )

    step = mapping(record, "question", "two_languages")
    assert step["runs"] == runs
    assert "added_seconds" in step
    assert "above_limit" not in step


class FakeCard:
    """Replaces everything of `prove` that needs a service or a card."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, cache: Path, *, fails_in: str = ""
    ) -> None:
        """Patch the proof to start no service; `fails_in` names a failing model."""
        self.fails_in = fails_in
        clips = {
            language: prove_hearing.Clip(b"", b"")
            for language in prove_hearing.Language
        }
        monkeypatch.setenv("SPEECH_HUGGINGFACE_CACHE", str(cache))
        monkeypatch.setattr(prove_hearing, "require_cached_models", returning(None))
        monkeypatch.setattr(prove_hearing, "card_line", returning("card"))
        monkeypatch.setattr(prove_hearing, "hearing_service", self.service)
        monkeypatch.setattr(prove_hearing, "make_clips", returning(clips))
        monkeypatch.setattr(
            prove_hearing, "measure_language", returning({"figures": 1})
        )
        monkeypatch.setattr(prove_hearing, "measure_peak", returning({"peak_mib": 7}))
        monkeypatch.setattr(
            prove_hearing, "prove_taken_card", returning({"failures": list[str]()})
        )

    @contextlib.contextmanager
    def service(self, _device: str, model: str, _speaking: str) -> Generator[object]:
        """A service that starts, or fails for the model named in `fails_in`."""
        if self.fails_in == model:
            message = f"{model} failed"
            raise RuntimeError(message)
        running = SimpleNamespace(ready_seconds=1.5)
        yield SimpleNamespace(running=running)


def cuda_arguments(tmp_path: Path, *changes: str) -> argparse.Namespace:
    return prove_hearing.parse_arguments(
        command("--record", str(tmp_path / "record.json"), "--device", "cuda", *changes)
    )


def prove(tmp_path: Path, *changes: str) -> dict[str, object]:
    arguments = cuda_arguments(tmp_path, *changes)
    with contextlib.suppress(SystemExit, RuntimeError):
        prove_hearing.prove(arguments)
    return json.loads(arguments.record.read_text())


def test_a_run_of_one_model_on_cuda_names_the_other_as_not_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path)

    record = prove(tmp_path)

    assert record["not_measured"] == ["hearing model large-v3"]
    assert record["complete"] is False


def test_every_model_and_stage_measured_makes_the_record_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path)

    record = prove(tmp_path, "--hearing-model", "large-v3")

    assert record["not_measured"] == []
    assert record["complete"] is True


def test_a_taken_card_that_differs_is_never_written_as_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path)
    monkeypatch.setattr(
        prove_hearing, "prove_taken_card", returning({"failures": ["x"]})
    )
    written: list[object] = []
    write = prove_hearing.write_record

    def write_noting_completeness(path: Path, record: dict[str, object]) -> None:
        written.append(record["complete"])
        write(path, record)

    monkeypatch.setattr(prove_hearing, "write_record", write_noting_completeness)
    arguments = cuda_arguments(tmp_path, "--hearing-model", "large-v3")

    with pytest.raises(SystemExit, match="differs from cell 30: x"):
        prove_hearing.prove(arguments)

    assert True not in written


def test_a_failing_second_model_leaves_the_figures_of_the_first_and_names_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path, fails_in="large-v3")

    record = prove(tmp_path, "--hearing-model", "large-v3")

    assert set(mapping(record, "models")) == {"small"}
    assert record["not_measured"] == [
        "hearing model large-v3",
        "stage gpu_memory",
        "stage taken_card",
    ]
    assert record["complete"] is False


def test_a_stage_that_fails_keeps_what_it_measured_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path)
    calls: list[int] = []

    def peak(*_: object) -> dict[str, object]:
        calls.append(1)
        if len(calls) > 1:
            message = "second peak failed"
            raise RuntimeError(message)
        return {"peak_mib": 7}

    monkeypatch.setattr(prove_hearing, "measure_peak", peak)

    record = prove(tmp_path, "--hearing-model", "large-v3")

    assert entry(record, "gpu_memory", "models", "small", "hearing_alone") == {
        "peak_mib": 7
    }
    assert record["not_measured"] == ["stage gpu_memory", "stage taken_card"]


def test_a_stage_that_does_not_apply_on_cpu_is_not_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path)
    record_path = tmp_path / "record.json"
    arguments = prove_hearing.parse_arguments(command("--record", str(record_path)))

    prove_hearing.prove(arguments)

    assert json.loads(record_path.read_text())["not_measured"] == []


@pytest.fixture
def smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeNvidiaSmi:
    return FakeNvidiaSmi(tmp_path, monkeypatch)


def taken_card(
    smi: FakeNvidiaSmi,
    *,
    health: Health,
    file_response: httpx2.Response,
    freed: bool,
    live_outcome: HearingOutcome | None = REFUSED_LIVE,
) -> dict[str, object]:
    smi.use(100)

    @contextlib.contextmanager
    def hold() -> Generator[int]:
        yield HELD_MIB

    @contextlib.contextmanager
    def serve(*_: str) -> Generator[hearing_client.Service]:
        yield service_at(health=health)

    async def upgrade(_: object) -> HearingOutcome | None:
        return live_outcome

    ports = prove_hearing.Ports(
        hold=hold,
        serve=serve,
        post=returning(file_response),
        upgrade=upgrade,
        speak=returning((b"wav", 0.0, 0.0)),
        freed=lambda _: freed,
    )
    clips = {prove_hearing.Language.DE: prove_hearing.Clip(b"", b"")}
    return prove_hearing.prove_taken_card("cuda", "small", clips, ports)


def unavailable() -> httpx2.Response:
    return httpx2.Response(
        HTTPStatus.SERVICE_UNAVAILABLE,
        content=refusal(RefusalCode.UNAVAILABLE).model_dump_json().encode(),
    )


def test_a_taken_card_that_behaves_as_cell_30_says_gives_no_failure(
    smi: FakeNvidiaSmi,
) -> None:
    result = taken_card(
        smi,
        health=HEALTH_NO_HEARING,
        file_response=unavailable(),
        freed=True,
    )

    assert result["failures"] == []
    assert result["held_mib"] == HELD_MIB
    refused = {
        "status": HTTPStatus.SERVICE_UNAVAILABLE,
        "code": RefusalCode.UNAVAILABLE,
    }
    assert result["refusals"] == {"file": refused, "live": refused}


def test_a_taken_card_that_is_not_freed_afterwards_is_a_failure(
    smi: FakeNvidiaSmi,
) -> None:
    result = taken_card(
        smi,
        health=HEALTH_NO_HEARING,
        file_response=unavailable(),
        freed=False,
    )

    assert result["failures"] == ["the card was not freed"]


def test_a_taken_card_that_accepts_the_live_upgrade_is_a_failure(
    smi: FakeNvidiaSmi,
) -> None:
    result = taken_card(
        smi,
        health=HEALTH_NO_HEARING,
        file_response=unavailable(),
        freed=True,
        live_outcome=None,
    )

    assert result["failures"] == ["the live upgrade did not answer 503 unavailable"]


def test_hearing_ready_on_a_taken_card_is_a_failure(
    smi: FakeNvidiaSmi,
) -> None:
    result = taken_card(
        smi,
        health=HEALTH_READY,
        file_response=unavailable(),
        freed=True,
    )

    assert result["failures"] == ["hearing is ready on a taken card"]


def test_a_file_route_that_answers_ok_on_a_taken_card_is_a_failure(
    smi: FakeNvidiaSmi,
) -> None:
    result = taken_card(
        smi,
        health=HEALTH_NO_HEARING,
        file_response=httpx2.Response(HTTPStatus.OK),
        freed=True,
    )

    assert result["failures"] == ["the file route did not answer 503 unavailable"]


@pytest.mark.parametrize(
    "offered",
    [frozenset[VoiceId](), frozenset(prove_hearing.ON_DEMAND_VOICES)],
    ids=["piper", "all"],
)
def test_only_offered_on_demand_voices_are_measured_and_the_rest_are_named(
    monkeypatch: pytest.MonkeyPatch, offered: frozenset[VoiceId]
) -> None:
    monkeypatch.setattr(prove_hearing, "measure_peak", returning(dict[str, object]()))
    memory: dict[str, object] = {}
    clips = {prove_hearing.Language.DE: prove_hearing.Clip(b"", b"")}

    prove_hearing.measure_memory("cuda", ["small"], clips, memory, offered)

    measured = set(mapping(memory, "models", "small", "with_voice"))
    assert measured == {voice.value for voice in offered}
    assert (
        set(sequence(memory, "voices_not_offered"))
        == {voice.value for voice in prove_hearing.ON_DEMAND_VOICES} - measured
    )


def test_a_cpu_run_that_fails_names_no_stage_that_never_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path, fails_in="small")
    record_path = tmp_path / "record.json"
    arguments = prove_hearing.parse_arguments(command("--record", str(record_path)))

    with pytest.raises(RuntimeError, match="small failed"):
        prove_hearing.prove(arguments)

    assert json.loads(record_path.read_text())["not_measured"] == [
        "hearing model small"
    ]


def test_a_proof_killed_after_its_first_model_has_left_that_model_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeCard(monkeypatch, tmp_path)
    record_path = tmp_path / "record.json"
    on_disk: list[dict[str, object]] = []
    started = fake.service

    @contextlib.contextmanager
    def second_model_starts(
        device: str, model: str, speaking: str
    ) -> Generator[object]:
        if model == "large-v3":
            on_disk.append(json.loads(record_path.read_text()))
        with started(device, model, speaking) as service:
            yield service

    monkeypatch.setattr(prove_hearing, "hearing_service", second_model_starts)

    prove(tmp_path, "--hearing-model", "large-v3")

    assert entry(on_disk[0], "models", "small", "status") == "measured"
    assert on_disk[0]["not_measured"] == [
        "hearing model large-v3",
        "stage gpu_memory",
        "stage taken_card",
    ]


def test_a_language_that_fails_keeps_the_other_and_leaves_its_model_unfinished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path)

    def hear(
        _service: object, language: prove_hearing.LanguageScenario, *_: object
    ) -> dict[str, object]:
        if language.code == prove_hearing.Language.EN:
            message = "english failed"
            raise RuntimeError(message)
        return {"figures": 1}

    monkeypatch.setattr(prove_hearing, "measure_language", hear)

    record = prove(tmp_path)

    small = mapping(record, "models", "small")
    assert small["languages"] == {"de": {"figures": 1}}
    assert small["status"] == "unfinished"
    assert "hearing model small" in sequence(record, "not_measured")


def test_the_record_is_on_disk_after_each_language_and_each_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    FakeCard(monkeypatch, tmp_path)
    record_path = tmp_path / "record.json"
    seen: list[dict[str, object]] = []

    def read_then(value: dict[str, object]) -> Answer[dict[str, object]]:
        def measure(*_: object, **__: object) -> dict[str, object]:
            seen.append(json.loads(record_path.read_text()))
            return value

        return measure

    monkeypatch.setattr(prove_hearing, "measure_language", read_then({"figures": 1}))
    monkeypatch.setattr(prove_hearing, "measure_peak", read_then({"peak_mib": 7}))
    monkeypatch.setattr(prove_hearing, "prove_taken_card", read_then({"failures": []}))

    prove(tmp_path)

    first_language, second_language, first_peak = seen[:3]
    assert "stage gpu_memory" not in sequence(seen[-1], "not_measured")
    assert first_language["models"] == {}
    assert list(mapping(second_language, "models", "small", "languages")) == ["de"]
    assert entry(first_peak, "models", "small", "status") == "measured"


def test_a_taken_card_names_a_live_outcome_that_is_not_a_refusal(
    smi: FakeNvidiaSmi,
) -> None:
    result = taken_card(
        smi,
        health=HEALTH_NO_HEARING,
        file_response=unavailable(),
        freed=True,
        live_outcome=Unreachable(),
    )

    live_outcome = entry(result, "refusals", "live", "outcome")
    assert live_outcome == repr(Unreachable())
