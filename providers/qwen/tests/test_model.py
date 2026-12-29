"""The launcher serves the pinned checkpoint from the local Hub cache."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import TYPE_CHECKING

import pytest
from speech_provider_contract import QWEN_MODEL_ID, QWEN_REVISION

from support.import_path import prepend_to_import_path
from support.resolve_stages import autoregressive_cache_sizes

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType


@pytest.fixture
def model() -> ModuleType:
    from speech_qwen import model as module

    return module


def _fake_vllm_omni(directory: Path) -> Path:
    deploy_config = directory / "vllm_omni" / "deploy" / "qwen3_tts.yaml"
    deploy_config.parent.mkdir(parents=True)
    deploy_config.write_text("stages: []\n", encoding="utf-8")
    deploy_config.parents[1].joinpath("__init__.py").write_text("raise SystemExit\n")
    return deploy_config


def _hub_finds(monkeypatch: pytest.MonkeyPatch, snapshot: Path) -> None:
    def snapshot_download(**_: object) -> str:
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)


def _command(
    model: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """Return the command for the fake package and a snapshot the Hub finds."""
    _fake_vllm_omni(tmp_path)
    prepend_to_import_path(monkeypatch, tmp_path)
    _hub_finds(monkeypatch, tmp_path)
    return model.pinned_server_command(tmp_path, tmp_path / "server.sock")


def test_the_command_serves_the_pinned_local_snapshot_on_the_given_socket(
    model: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "snapshot"
    deploy_config = _fake_vllm_omni(tmp_path)
    snapshots: list[dict[str, object]] = []

    def snapshot_download(**arguments: object) -> str:
        snapshots.append(arguments)
        return str(checkpoint)

    prepend_to_import_path(monkeypatch, tmp_path)
    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)

    command = model.pinned_server_command(tmp_path, tmp_path / "server.sock")

    assert snapshots == [
        {
            "repo_id": QWEN_MODEL_ID,
            "repo_type": "model",
            "revision": QWEN_REVISION,
            "allow_patterns": model.QWEN_ARTIFACTS,
            "local_files_only": True,
            "cache_dir": tmp_path,
        }
    ]
    assert command[1:3] == ["serve", str(checkpoint)]
    assert command[command.index("--uds") + 1] == str(tmp_path / "server.sock")
    assert command[command.index("--deploy-config") + 1] == str(deploy_config)
    assert "--trust-remote-code" not in command
    assert "vllm_omni" not in sys.modules


def test_every_autoregressive_stage_is_given_a_cache_size(
    model: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Omni names the pipeline by these two keys; no weights are read.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_tts",
                "architectures": ["Qwen3TTSForConditionalGeneration"],
            }
        ),
        encoding="utf-8",
    )
    _hub_finds(monkeypatch, tmp_path)
    command = model.pinned_server_command(tmp_path, tmp_path / "server.sock")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as child:
        sizes = child.submit(
            autoregressive_cache_sizes,
            str(tmp_path),
            command[command.index("--deploy-config") + 1],
            command[command.index("--stage-overrides") + 1],
        ).result()

    assert sizes
    unsized = [stage for stage, size in sizes.items() if not size]
    assert not unsized, f"autoregressive stages without a cache size: {unsized}"


def test_a_command_without_vllm_omni_installed_fails(
    model: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hub_finds(monkeypatch, tmp_path)
    monkeypatch.setitem(sys.modules, "vllm_omni", None)

    with pytest.raises(ModuleNotFoundError):
        model.pinned_server_command(tmp_path, tmp_path / "server.sock")
