"""Translate portable machine settings into the bundled rollout runtime's registry."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from memdist.config import RunConfig


def policy_ids(count: int) -> tuple[str, ...]:
    return tuple(f"policy_gpu_{index}_v1" for index in range(count))


def resource_registry(config: RunConfig) -> dict[str, object]:
    runtime = config.runtime
    deployments = {
        name: {
            "schema_version": 1,
            "endpoint": f"http://127.0.0.1:{runtime.policy_base_port + index}/v1",
            "model_id": config.policy_model_id,
            "credential_id": "qwen-vllm.key",
            "tensor_parallel_size": runtime.policy_tensor_parallel_size,
            "context_length": (
                config.automationbench.context_length
                if config.automationbench
                else 65536 if config.benchmark == "scienceworld"
                else 32768
            ),
            "default_max_tokens": (
                config.automationbench.max_output_tokens if config.automationbench
                else 4096
            ),
            "reasoning_parser": "qwen3",
            "tool_call_parser": "qwen3_coder",
            "health_path": "/health",
            "models_path": "/v1/models",
        }
        for index, name in enumerate(policy_ids(runtime.policy_replica_count))
    }
    registry = {
        "schema_version": 1,
        "deployments": deployments,
        "embeddings": {
            "qwen_embedding_v1": {
                "schema_version": 1,
                "endpoint": f"http://127.0.0.1:{runtime.embedding_port}/v1",
                "model_id": config.embedding_model.name,
                "credential_id": "qwen-embedding-local.key",
                "context_length": 8192,
                "dimension": 1024,
                "dtype": "f4",
                "normalized": True,
                "encoding_format": "float",
                "max_batch_size": 16,
                "request_timeout_seconds": 120.0,
                "embeddings_path": "/embeddings",
                "models_path": "/v1/models",
            }
        },
        "budgets": {
            "alfworld_smoke_v1": {
                "schema_version": 1,
                "max_agent_turns": 64,
                "max_input_tokens": 4000000,
                "max_output_tokens": 262144,
                "max_tool_calls": 50,
                "max_wall_time_seconds": 3600.0,
            },
            "full_l1_32k_v1": {
                "schema_version": 1,
                "max_agent_turns": 48,
                "max_input_tokens": 12000000,
                "max_output_tokens": 192000,
                "max_tool_calls": 240,
                "max_wall_time_seconds": 5400.0,
            },
        },
    }
    return registry


def prepare_runtime(config: RunConfig) -> Path:
    """Write only this run's machine config and fresh loopback-service credentials."""
    root = config.runtime_dir
    root.mkdir(parents=True, exist_ok=True)
    credentials = root / "credentials"
    credentials.mkdir(mode=0o700, exist_ok=True)
    for name in ("qwen-vllm.key", "qwen-embedding-local.key"):
        target = credentials / name
        if not target.exists():
            descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w") as stream:
                stream.write(secrets.token_urlsafe(32) + "\n")
    (root / "resources.json").write_text(
        json.dumps(resource_registry(config), indent=2) + "\n", encoding="utf-8"
    )
    path = root / "config.json"
    path.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path
