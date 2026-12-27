#!/usr/bin/env python3
"""Standard MemRL batch shim for the unchanged MemDist command session."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from typing import Any, Literal

from memdist.benchmarks.scienceworld.runtime import (
    ScienceWorldReActAgentRuntime,
    ScienceWorldScoreRewardMapper,
    ScienceWorldTextSuite,
    _profile_factory,
)
from memdist.benchmarks.scienceworld.selection import load_selection
from memdist.runtime.registry import policy_ids
from memrl.contracts.runtime import Budget
from memrl.experiment.concurrency import RunConcurrencyConfig, RuntimeReplica, RuntimeReplicaPool
from memrl.experiment.config import ArmSpec, ExperimentPlan, resolve_experiment
from memrl.experiment.resources import (
    load_resource_registry,
    resolve_deployment,
    resolve_embedding_deployment,
)
from memrl.experiment.runner import ExperimentDeps, ExperimentRunner
from memrl.memory.learner import MonteCarloUtilityUpdater
from memrl.memory.openai_embeddings import OpenAiEmbeddingProvider
from memrl.memory.profiles import PROFILE_A_ID, PROFILE_C_ID
from memrl.memory.recall import SimilarityRecallPolicy
from memrl.memory.selection import MemRLValueSelectionPolicy
from memrl.runtimes.model_agent import SingleTurnModelAgentRuntime
from memrl.runtimes.openai_model import OpenAiModelRuntime
from memrl.runtimes.openai_profile import CredentialBroker, OpenAiCompatibleProfile

# The common batch adapter wraps this exported suite and this module's
# ExperimentDeps to set disabled/read-only/mutable mode and the stock seed.
from memdist.benchmarks.scienceworld.paper_alignment import (
    aligned_backend_class, create_aligned_environment)
ScienceWorldTextAdapter = aligned_backend_class()
create_scienceworld_123 = create_aligned_environment
ScienceWorldTaskSuite = ScienceWorldTextSuite

HistoryMode = Literal["recent", "full"]


def _history_turns(history_mode: HistoryMode) -> int | None:
    if history_mode == "recent":
        return 2
    if history_mode == "full":
        return None
    raise ValueError(f"unsupported ScienceWorld history mode: {history_mode!r}")


def _prompt_history_metadata(history_mode: HistoryMode) -> dict[str, Any]:
    return {
        "protocol": "scienceworld_text_react_v2",
        "history_mode": history_mode,
        "history_turns": _history_turns(history_mode),
    }


def _scienceworld_runtime(model: Any, history_mode: HistoryMode, action_max_output_tokens: int = 512) -> ScienceWorldReActAgentRuntime:
    return ScienceWorldReActAgentRuntime(model, history_turns=_history_turns(history_mode), action_max_output_tokens=action_max_output_tokens)


def _resolved_memory_config(
    arm: str, scienceworld_memory: dict[str, Any] | None
) -> dict[str, Any]:
    """Translate the optional benchmark mapping into stock profile leaves."""
    profile_id = PROFILE_A_ID if arm == "A" else PROFILE_C_ID
    memory: dict[str, Any] = {
        "profile_id": profile_id,
        **({"credit": {"reward_source": "task_score_linear"}} if arm != "A" else {}),
        "learning_budget": Budget(
            max_agent_turns=1, max_output_tokens=1024, max_wall_time_seconds=120
        ).model_dump(mode="json"),
    }
    if scienceworld_memory is None or arm == "A":
        return memory
    if scienceworld_memory.get("mode") != "explicit_memrl_value":
        raise ValueError("unsupported ScienceWorld memory mapping mode")
    recall = scienceworld_memory["recall"]
    selection = scienceworld_memory["selection"]
    utility = scienceworld_memory["utility"]
    memory.update(
        {
            "recall": {
                "component_id": SimilarityRecallPolicy.component_id,
                "top_k": recall["top_k"],
                "min_similarity": recall["min_similarity"],
            },
            "selection": {
                "component_id": MemRLValueSelectionPolicy.component_id,
                "top_k1": selection["top_k1"],
                "top_k2": selection["top_k2"],
                "delta": selection["delta"],
                "lambda_": selection["lambda"],
                "default_utility": selection["default_utility"],
            },
            "utility": {
                "component_id": MonteCarloUtilityUpdater.component_id,
                "alpha": utility["alpha"],
                "initial_value": utility["initial_value"],
            },
        }
    )
    return memory


def deployment_profile(deployment: Any) -> OpenAiCompatibleProfile:
    spec = deployment.spec
    reserve = min(8192, max(4096, spec.context_length // 4))
    keep_recent = min(8192, max(1, (spec.context_length - reserve) // 2))
    return OpenAiCompatibleProfile.model_validate(
        {
            "profile_id": deployment.deployment_id,
            "provider": {
                "id": deployment.deployment_id,
                "base_url": spec.endpoint,
                "auth_mode": "bearer",
                "credential_id": spec.credential_id,
                "auth_header": True,
            },
            "model": {
                "id": spec.model_id,
                "context_window": spec.context_length,
                "max_tokens": spec.default_max_tokens,
                "reasoning": False,
                "compat": {
                    "supports_developer_role": False,
                    "supports_reasoning_effort": False,
                    "supports_usage_in_streaming": False,
                    "max_tokens_field": "max_tokens",
                    "thinking_format": "qwen-chat-template",
                    "requires_reasoning_content_on_assistant_messages": False,
                    "supports_strict_mode": False,
                },
            },
            "transport": {"request_timeout_seconds": 600.0, "redirect_policy": "none"},
            "session": {
                "compaction": "auto",
                "compaction_reserve_tokens": reserve,
                "compaction_keep_recent_tokens": keep_recent,
                "max_compactions_per_episode": 2,
            },
            "generation": {
                "temperature": 0.0,
                "seed_mode": "payload-hook",
                "thinking_enabled": False,
            },
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-config", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--selection-plan", type=Path, required=True)
    parser.add_argument("--resource-registry", type=Path, required=True)
    parser.add_argument("--credential-root", type=Path, required=True)
    parser.add_argument("--scienceworld-jar")
    parser.add_argument(
        "--memory-presentation",
        choices=("full", "compact", "evidence_full", "outcome_evidence"),
        default="full",
    )
    parser.add_argument("--history-mode", choices=("recent", "full"), default="recent")
    parser.add_argument("--policy-replicas", type=int, default=8)
    parser.add_argument("--replica-capacity", type=int, default=8)
    args = parser.parse_args(argv)
    if args.replica_capacity < 1:
        parser.error("--replica-capacity must be a positive integer")
    config = json.loads(args.experiment_config.read_text())
    selection = load_selection(args.selection_plan)
    known = selection.cases_by_id
    case_ids = config["dataset"]["case_ids"]
    cases = [known[case_id] for case_id in case_ids]
    experiment = config["experiment"]
    arm = experiment["arms"][0]
    action_cap = config.get("runtime", {}).get("action_max_output_tokens", 512)
    if type(action_cap) is not int or action_cap < 1:
        raise ValueError("action cap must be a positive integer")
    memory_config = _resolved_memory_config(arm, config.get("scienceworld_memory"))
    registry = load_resource_registry(args.resource_registry)
    deployments = [resolve_deployment(registry, item) for item in policy_ids(args.policy_replicas)]
    broker = CredentialBroker(args.credential_root)
    embedding = resolve_embedding_deployment(registry, "qwen_embedding_v1")

    def environment(_case: Any) -> ScienceWorldTextAdapter:
        return ScienceWorldTextAdapter(
            env_factory=lambda: create_scienceworld_123(args.scienceworld_jar)
        )

    suite = ScienceWorldTaskSuite(cases, environment)
    snapshot = suite.snapshot(None)
    budget = Budget(
        max_agent_turns=20, max_tool_calls=20, max_output_tokens=20 * action_cap, max_wall_time_seconds=600
    )
    resolved = resolve_experiment(
        ExperimentPlan(
            experiment_id=experiment["experiment_id"],
            seed=experiment["seed"],
            epochs=experiment["epochs"],
            replicates=experiment["replicates"],
            random_tape_contract="case_paired_v1",
            instance_ids=case_ids,
            base_config={
                "model": {"source": "caller-owned-model-runtime"},
                "runtime": {
                    "plugin_id": ScienceWorldReActAgentRuntime.component_id,
                    "version": "0.2.0",
                },
                "task": {"suite_id": "scienceworld-text", "snapshot_hash": snapshot.snapshot_hash},
                "static_knowledge": {"enabled": False},
                "tools": {"component_id": "scienceworld_step"},
                "prompt": _prompt_history_metadata(args.history_mode),
                "budget": budget.model_dump(mode="json"),
                "memory": memory_config,
            },
            arms=[ArmSpec(arm_id=arm)],
        )
    )

    def replica(item: Any) -> RuntimeReplica:
        profile = deployment_profile(item)

        def raw(_scheduled: Any, _instance: Any) -> OpenAiModelRuntime:
            return OpenAiModelRuntime(profile, credential_broker=broker)

        return RuntimeReplica(
            replica_id=item.deployment_id,
            max_active_tasks=args.replica_capacity,
            runtime_factory=lambda scheduled, instance: _scienceworld_runtime(
                raw(scheduled, instance), args.history_mode, action_cap
            ),
            reflection_runtime_factory=lambda scheduled, instance: SingleTurnModelAgentRuntime(
                raw(scheduled, instance),
                plugin_id=ScienceWorldReActAgentRuntime.component_id,
                plugin_version="0.2.0",
            ),
        )

    fallback = deployment_profile(deployments[0])
    runner = ExperimentRunner(
        ExperimentDeps(
            root=args.evidence_dir,
            concurrency=RunConcurrencyConfig(
                episode_batch_size=config["runtime"]["episode_batch_size"]
            ),
            runtime_replica_pool=RuntimeReplicaPool([replica(item) for item in deployments]),
            embedder_factory=lambda _run: OpenAiEmbeddingProvider.from_resolved_deployment(
                embedding, credential_broker=broker
            ),
            profile_factory=partial(_profile_factory, memory_presentation=args.memory_presentation),
            runtime_factory=lambda _scheduled, _instance: _scienceworld_runtime(
                OpenAiModelRuntime(fallback, credential_broker=broker), args.history_mode, action_cap
            ),
            reflection_runtime_factory=lambda _scheduled, _instance: SingleTurnModelAgentRuntime(
                OpenAiModelRuntime(fallback, credential_broker=broker),
                plugin_id=ScienceWorldReActAgentRuntime.component_id,
                plugin_version="0.2.0",
            ),
            reward_mapper=ScienceWorldScoreRewardMapper(),
            checkpoint_policy="epoch",
        ),
        resolved=resolved,
        suite=suite,
    )
    result = runner.run()
    with (args.evidence_dir / "report.json").open("x") as stream:
        json.dump(result.model_dump(mode="json"), stream)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
