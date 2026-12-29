"""The cache sizes the installed vLLM-Omni resolves for a server command.

Resolving imports vLLM-Omni, which loads torch and patches vllm, so a test
calls this in a child process.
"""

from __future__ import annotations

import importlib


def autoregressive_cache_sizes(
    checkpoint: str, deploy_config: str, stage_overrides: str
) -> dict[int, int | None]:
    """Return each autoregressive stage's cache size in bytes, None if unstated."""
    # vllm_omni ships no types, so its modules are reached as untyped ones.
    utils = importlib.import_module("vllm_omni.entrypoints.utils")
    resolver = importlib.import_module("vllm_omni.config.resolver")
    stage_config = importlib.import_module("vllm_omni.config.stage_config")
    # The two calls vllm-omni's own command line resolves its stages with.
    inputs = utils.prepare_stage_config_inputs(
        checkpoint,
        {"deploy_config": deploy_config, "stage_overrides": stage_overrides},
        trust_remote_code=None,
    )
    resolved = resolver.resolve_omni_config(
        inputs.model,
        cli_overrides=inputs.kwargs,
        trust_remote_code=inputs.trust_remote_code,
        deploy_config_path=inputs.deploy_config_path,
        stage_overrides=inputs.stage_overrides,
        strategy_config_path=inputs.strategy_config_path,
    )
    return {
        stage.stage_id: stage.cache_config.kv_cache_memory_bytes
        for stage in resolved.stage_configs
        if stage.stage_pipeline_config.execution_type
        is stage_config.StageExecutionType.LLM_AR
    }
