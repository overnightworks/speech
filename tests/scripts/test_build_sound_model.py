"""The sound-model build switches telemetry off, refuses bad inputs and builds."""

from __future__ import annotations

import hashlib
import http.client
import importlib.abc
import importlib.machinery
import itertools
import json
import os
import socket
import sys
import types
import urllib.error
import wave
from http import HTTPStatus
from typing import TYPE_CHECKING, override

import numpy as np
import pytest

from speech_service import pcm, sound_events
from tests.support.answer_support import returning
from tests.support.http_tree_support import (
    Fault,
    answer,
    break_off,
    hang_up,
    reset,
    send_raw,
    served_over_http,
    stall,
)
from tests.support.script_support import script_module

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    import numpy.typing as npt


class _EnvironmentAtImport(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Stands in for onnxruntime and records the variable when it is imported."""

    def __init__(self) -> None:
        self.seen: str | None = None

    def find_spec(
        self, name: str, _path: object, _target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        if name != "onnxruntime":
            return None
        self.seen = os.environ.get("ORT_DISABLE_TELEMETRY")
        return importlib.machinery.ModuleSpec(name, self)

    @override
    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> types.ModuleType | None:
        return None

    @override
    def exec_module(self, module: types.ModuleType) -> None:
        return None


@pytest.mark.parametrize(
    ("before", "expected"),
    [(None, "1"), ("0", "0")],
    ids=["unset_is_switched_off", "operator_value_stays"],
)
def test_build_script_sets_telemetry_off_before_importing_onnxruntime(
    monkeypatch: pytest.MonkeyPatch, before: str | None, expected: str
) -> None:
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", before or "restored")
    if before is None:
        monkeypatch.delenv("ORT_DISABLE_TELEMETRY")
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    monkeypatch.delitem(sys.modules, "onnxruntime")
    finder = _EnvironmentAtImport()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    script_module("build_sound_model")
    assert finder.seen == expected


def test_build_script_windows_match_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "restored")
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY")
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    script = script_module("build_sound_model")
    assert script.SAMPLE_RATE == pcm.HEARING_SAMPLE_RATE
    assert script.WINDOW_SAMPLES == sound_events.WINDOW_SAMPLES
    assert script.HOP_SAMPLES == sound_events.HOP_SAMPLES


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    return script_module("build_sound_model")


_CLASSES = ["laughter", "cough"]


@pytest.fixture
def upstream(
    script: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Path]:
    """A small upstream tree served over http, its bytes pinned by their hashes."""
    root = tmp_path / "upstream"
    served = {path: path.encode() for path in script.SOURCE_SHA256}
    served["LICENSE"] = b"licence"
    served["data_util/audioset_classes.py"] = (
        f"as_strong_train_classes = {_CLASSES!r}\n".encode()
    )
    for path, content in served.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(content)
    checkpoint = root / "checkpoint.pt"
    checkpoint.write_bytes(b"weights")
    pins = {
        path: hashlib.sha256(content).hexdigest() for path, content in served.items()
    }
    with served_over_http(root) as (base, _):
        monkeypatch.setattr(script, "SOURCE_URL", f"{base}/{{path}}")
        monkeypatch.setattr(script, "SOURCE_SHA256", pins)
        monkeypatch.setattr(script, "CHECKPOINT_URL", f"{base}/checkpoint.pt")
        monkeypatch.setattr(
            script, "CHECKPOINT_SHA256", hashlib.sha256(b"weights").hexdigest()
        )
        yield root


def test_download_refuses_a_scheme_that_is_not_http_or_https(
    script: types.ModuleType, tmp_path: Path
) -> None:
    local = tmp_path / "local"
    local.write_bytes(b"bytes")
    url = local.as_uri()
    pin = hashlib.sha256(b"bytes").hexdigest()
    waits: list[float] = []
    with pytest.raises(urllib.error.URLError, match="unknown url type"):
        script.download_pinned(url, pin, sleep=waits.append)
    assert waits == []


def test_download_refuses_an_unreadable_port_without_asking_again(
    script: types.ModuleType,
) -> None:
    url = "http://127.0.0.1:port/file"
    waits: list[float] = []
    with pytest.raises(http.client.InvalidURL) as raised:
        script.download_pinned(url, "unused", sleep=waits.append)
    assert url in raised.value.__notes__
    assert waits == []


_PINNED = b"pinned bytes"


@pytest.fixture
def pinned_file(tmp_path: Path) -> Path:
    """A directory holding the one file `file`, whose bytes are `_PINNED`."""
    root = tmp_path / "files"
    root.mkdir()
    (root / "file").write_bytes(_PINNED)
    return root


def _download(script: types.ModuleType, url: str) -> bytes:
    """`download_pinned` of `url` with its shipped number of pauses, all zero."""
    pauses = (0,) * len(script.RETRY_PAUSE_SECONDS)
    return script.download_pinned(url, hashlib.sha256(_PINNED).hexdigest(), pauses)


@pytest.fixture
def stall_impatient_script(
    script: types.ModuleType, monkeypatch: pytest.MonkeyPatch, fault: Fault
) -> types.ModuleType:
    """The script waiting half a second for an answer where the fault is a stall.

    A short timeout for the other faults would fail a slow answer on a loaded
    machine.
    """
    if fault is stall:
        monkeypatch.setattr(script, "ANSWER_TIMEOUT_SECONDS", 0.5)
    return script


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        (answer(429), "HTTP Error 429"),
        (answer(500), "HTTP Error 500"),
        (answer(503), "HTTP Error 503"),
        (hang_up, "closed connection without response"),
        (reset, "reset by peer"),
        (send_raw(b"HTTP/1.1 2"), "HTTP/1.1 2"),
        (send_raw(b"HTTP/1.1 2\r"), "HTTP/1.1 2"),
        (break_off, "IncompleteRead"),
        (stall, "timed out"),
    ],
    ids=[
        "after_too_many_requests",
        "after_a_server_error",
        "after_an_overload",
        "after_a_connection_closed_unanswered",
        "after_a_reset",
        "after_a_status_line_that_breaks_off",
        "after_a_status_line_that_breaks_off_before_its_newline",
        "after_a_body_that_breaks_off",
        "after_a_timeout_while_reading",
    ],
)
def test_download_asks_again_after_a_passing_failure(
    stall_impatient_script: types.ModuleType,
    pinned_file: Path,
    capsys: pytest.CaptureFixture[str],
    fault: Fault,
    reason: str,
) -> None:
    with served_over_http(pinned_file, [fault]) as (base, requests):
        assert _download(stall_impatient_script, f"{base}/file") == _PINNED
    assert requests == ["/file", "/file"]
    (line,) = capsys.readouterr().err.splitlines()
    assert f"{base}/file" in line
    assert reason in line
    assert "in 0 s" in line


def test_download_gives_up_on_a_lasting_overload_and_names_the_address(
    script: types.ModuleType,
    pinned_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    attempts = len(script.RETRY_PAUSE_SECONDS) + 1
    with served_over_http(pinned_file, [answer(503)] * attempts) as (base, requests):
        with pytest.raises(urllib.error.HTTPError) as raised:
            _download(script, f"{base}/file")
        raised.value.close()
    assert raised.value.code == HTTPStatus.SERVICE_UNAVAILABLE
    assert f"{base}/file" in raised.value.__notes__
    assert requests == ["/file"] * attempts
    assert len(capsys.readouterr().err.splitlines()) == attempts - 1


def test_download_gives_up_on_a_refused_connection_and_names_the_address(
    script: types.ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    # A bound socket that never listens refuses every connection to its port.
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/file"
        with pytest.raises(urllib.error.URLError) as raised:
            _download(script, url)
    assert url in raised.value.__notes__
    assert len(capsys.readouterr().err.splitlines()) == len(script.RETRY_PAUSE_SECONDS)


def test_download_makes_at_most_five_attempts_with_growing_pauses_within_a_minute(
    script: types.ModuleType,
) -> None:
    most_attempts, longest_wait_seconds = 5, 60
    pauses = script.RETRY_PAUSE_SECONDS
    assert len(pauses) + 1 <= most_attempts
    assert all(earlier < later for earlier, later in itertools.pairwise(pauses))
    assert sum(pauses) <= longest_wait_seconds


def test_download_waits_the_shipped_pauses_in_turn(
    script: types.ModuleType, pinned_file: Path
) -> None:
    pin = hashlib.sha256(_PINNED).hexdigest()
    waits: list[float] = []
    with served_over_http(pinned_file, [answer(503)] * 2) as (base, _):
        content = script.download_pinned(f"{base}/file", pin, sleep=waits.append)
    assert content == _PINNED
    assert waits == list(script.RETRY_PAUSE_SECONDS[:2])


@pytest.mark.parametrize(
    ("path", "content", "error"),
    [
        ("absent", _PINNED, urllib.error.HTTPError),
        ("file", b"tampered", RuntimeError),
    ],
    ids=["a_missing_file", "bytes_that_miss_the_pin"],
)
def test_download_asks_once_when_asking_again_cannot_help(
    script: types.ModuleType,
    pinned_file: Path,
    path: str,
    content: bytes,
    error: type[Exception],
) -> None:
    (pinned_file / "file").write_bytes(content)
    with served_over_http(pinned_file) as (base, requests):
        with pytest.raises(error) as raised:
            _download(script, f"{base}/{path}")
        if isinstance(raised.value, urllib.error.HTTPError):
            raised.value.close()
    assert requests == [f"/{path}"]


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (b"HTTP/2.0 200 OK\r\n\r\n", http.client.UnknownProtocol),
        (b"HTTP/1.1 abc OK\r\n\r\n", http.client.BadStatusLine),
        (
            b"HTTP/1.1 200 OK\r\n" + b"X: y\r\n" * 101 + b"\r\n",
            http.client.HTTPException,
        ),
        (
            b"HTTP/1.1 200 OK\r\nX: " + b"y" * 65536 + b"\r\n\r\n",
            http.client.LineTooLong,
        ),
    ],
    ids=[
        "an_unknown_protocol",
        "a_garbled_status_line",
        "too_many_headers",
        "a_too_long_header_line",
    ],
)
def test_download_asks_once_after_a_whole_answer_it_cannot_read(
    script: types.ModuleType,
    pinned_file: Path,
    reply: bytes,
    error: type[Exception],
) -> None:
    with (
        served_over_http(pinned_file, [send_raw(reply)]) as (base, requests),
        pytest.raises(error) as raised,
    ):
        _download(script, f"{base}/file")
    assert f"{base}/file" in raised.value.__notes__
    assert requests == ["/file"]


@pytest.fixture
def faked_build(
    script: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> types.ModuleType:
    """The script with its torch half faked, parity left open."""

    def convert(_model: object, onnx: Path) -> None:
        onnx.write_bytes(b"onnx")
        onnx.with_name(f"{onnx.name}.data").write_bytes(b"weights")

    monkeypatch.setattr(script, "pytorch_model", returning(object()))
    monkeypatch.setattr(script, "convert", convert)
    monkeypatch.setattr(script, "worst_difference", returning(0.0))
    return script


@pytest.fixture
def destination(tmp_path: Path) -> Path:
    """The model directory to build, inside an empty `models` directory."""
    models = tmp_path / "models"
    models.mkdir()
    return models / "model"


def test_build_writes_the_model_directory_when_the_parity_holds(
    faked_build: types.ModuleType, upstream: Path, destination: Path
) -> None:
    faked_build.build(destination)
    sound_events.check_model_directory(destination)
    assert json.loads((destination / "labels.json").read_text()) == _CLASSES
    assert (destination / "LICENSE").read_bytes() == (upstream / "LICENSE").read_bytes()


@pytest.mark.usefixtures("upstream")
def test_build_refuses_an_onnx_that_differs_from_pytorch(
    faked_build: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    destination: Path,
) -> None:
    monkeypatch.setattr(
        faked_build, "worst_difference", returning(faked_build.TOLERANCE * 2)
    )
    with pytest.raises(RuntimeError, match="differs from PyTorch"):
        faked_build.build(destination)
    assert list(destination.parent.iterdir()) == []


def test_build_refuses_an_existing_destination(
    faked_build: types.ModuleType, destination: Path
) -> None:
    destination.mkdir()
    with pytest.raises(RuntimeError, match="exists"):
        faked_build.build(destination)
    assert list(destination.parent.iterdir()) == [destination]
    assert list(destination.iterdir()) == []


def test_build_refuses_a_checkpoint_that_differs_from_its_pin(
    faked_build: types.ModuleType, upstream: Path, destination: Path
) -> None:
    (upstream / "checkpoint.pt").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="is not the pinned"):
        faked_build.build(destination)
    assert list(destination.parent.iterdir()) == []


@pytest.mark.usefixtures("upstream")
def test_build_refuses_a_clip_that_is_not_16_khz_mono_pcm16(
    faked_build: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(faked_build.SAMPLE_RATE // 2)
        writer.writeframes(b"\0\0" * 8)
    monkeypatch.setattr(faked_build, "REFERENCE_CLIP", clip)
    absent = tmp_path / "absent" / "model"
    with pytest.raises(RuntimeError, match="is not 16 kHz mono PCM16"):
        faked_build.build(absent)
    assert not absent.parent.exists()


def test_the_clips_windows_are_the_services_windows_of_the_clip(
    script: types.ModuleType,
) -> None:
    stream = sound_events.SoundStream({})
    with wave.open(str(script.REFERENCE_CLIP), "rb") as reader:
        pcm_bytes = reader.readframes(reader.getnframes())
    hop_bytes = sound_events.HOP_SAMPLES * 2
    served: list[npt.NDArray[np.float32]] = []
    for start in range(0, len(pcm_bytes), hop_bytes):
        stream.add(pcm_bytes[start : start + hop_bytes])
        window = stream.next_window()
        if window is not None:
            served.append(window.samples[0])
            stream.scored(window, np.zeros((1, 1, 1), dtype=np.float32))
    windows = script.reference_windows()[script.NOISE_WINDOWS :]
    assert len(windows) == len(served) > 0
    assert all(
        np.array_equal(found, expected)
        for found, expected in zip(windows, served, strict=True)
    )


def _scores(*values: float, shape: tuple[int, ...] = (1, 2)) -> npt.NDArray[np.float32]:
    return np.array(values, dtype=np.float32).reshape(shape)


@pytest.mark.parametrize(
    ("found", "expected", "message"),
    [
        (_scores(0, 0), _scores(0, 0, 0, shape=(1, 3)), "the ONNX scores are"),
        (
            _scores(0, 0, 0, shape=(1, 3)),
            _scores(0, 0, 0, shape=(1, 3)),
            "the ONNX scores are",
        ),
        (_scores(0, np.nan), _scores(0, 0), "non-finite"),
        (_scores(0, np.inf), _scores(0, 0), "non-finite"),
    ],
    ids=[
        "scores_of_another_shape_than_pytorchs_are_refused",
        "scores_for_another_number_of_labels_are_refused",
        "a_non_finite_score_is_refused",
        "an_infinite_score_is_refused",
    ],
)
def test_score_difference_refuses_unsound_scores(
    script: types.ModuleType, found: np.ndarray, expected: np.ndarray, message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        script.score_difference(found, expected, 2)


@pytest.mark.parametrize(
    ("found", "expected", "gap"),
    [
        (_scores(0.25, 0.25), _scores(0.5, 0.5), 0.25),
        (_scores(0.5, 0.75), _scores(0.5, 0.25), 0.5),
    ],
    ids=["the_gap_is_absolute", "the_gap_is_the_largest_column"],
)
def test_score_difference_is_the_largest_gap(
    script: types.ModuleType, found: np.ndarray, expected: np.ndarray, gap: float
) -> None:
    assert script.score_difference(found, expected, 2) == pytest.approx(gap)
