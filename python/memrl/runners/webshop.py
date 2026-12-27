#!/usr/bin/env python3
"""Run a frozen official WebShop A/B/C experiment through ExperimentRunner."""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO, cast

from memrl.domain.base import JsonValue, canonical_json
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.engine.runner import EpisodeResult
from memrl.experiment.concurrency import RunConcurrencyConfig, RuntimeReplica, RuntimeReplicaPool
from memrl.experiment.config import (
    ArmSpec,
    ExperimentPlan,
    ResolvedExperiment,
    ScheduleMode,
    resolve_experiment,
)
from memrl.experiment.evidence_mirror import BatchEvidenceMirror, restore_evidence_mirror
from memrl.experiment.resources import (
    ResolvedBudgetProfile,
    ResolvedDeployment,
    ResolvedEmbeddingDeployment,
    load_resource_registry,
    resolve_budget_profile,
    resolve_deployment,
    resolve_embedding_deployment,
)
from memrl.experiment.resume import prepare_evidence_dir, seal_report
from memrl.experiment.runner import ExperimentDeps, ExperimentRunner, abc_profile_factory
from memrl.experiment.scheduler import ScheduledEpisode
from memrl.experiment.yaml_config import load_experiment_yaml
from memrl.memory.openai_embeddings import OpenAiEmbeddingProvider
from memrl.memory.profiles import PROFILE_A_ID, PROFILE_B_ID, PROFILE_C_ID
from memrl.runtimes.model_agent import SingleTurnModelAgentRuntime
from memrl.runtimes.openai_model import OpenAiModelRuntime
from memrl.runtimes.openai_profile import CredentialBroker, OpenAiCompatibleProfile
from memrl.tasks.webshop import OfficialWebShopBackend, make_case
from memrl.tasks.webshop_artifact import (
    WebShopStep150ArtifactReceipt,
    load_verified_step150_receipt,
)
from memrl.tasks.webshop_engine import (
    WEBSHOP_RUNTIME_ID,
    WEBSHOP_SUITE_VERSION,
    WebShopAgentRuntime,
    WebShopTaskSuite,
)
from memrl.tasks.webshop_experiment import (
    WEBSHOP_ALLOWED_ARM_DIFFERENCES,
    WebShopExperimentYaml,
    webshop_memory_config,
)


def webshop_profile_factory(*args: Any, **kwargs: Any):
    profile = abc_profile_factory(*args, **kwargs)
    projection = os.environ.get("MEMDIST_WEBSHOP_FAILED_MEMORY_VIEW", "stored")
    if projection == "stored":
        return profile
    if projection == "facts_v1":
        from memrl.memory.webshop_injector import project_failed_memories

        return project_failed_memories(profile)
    if projection == "success_only_v1":
        from memrl.memory.webshop_injector import project_successful_memories

        return project_successful_memories(profile)
    raise ValueError(f"Unknown WebShop Memory view: {projection}")


class _SGLangTokenizer:
    """Exact token counter over the already-probed local serving pool."""

    def __init__(
        self,
        deployments: Sequence[ResolvedDeployment],
        *,
        credential_broker: CredentialBroker,
    ) -> None:
        self._targets = tuple(
            (
                item.spec.endpoint.rstrip("/") + "/tokenize",
                item.spec.model_id,
                item.spec.credential_id,
            )
            for item in deployments
        )
        self._credential_broker = credential_broker
        if not self._targets:
            raise ValueError("WebShop tokenizer requires at least one deployment")

    def count_tokens(self, text: str) -> int:
        failures: list[str] = []
        for endpoint, model_id, credential_id in self._targets:
            credential = self._credential_broker.prepare(credential_id)
            request = urllib.request.Request(
                endpoint,
                data=json.dumps({"model": model_id, "prompt": text}).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {credential.file.read_text(encoding='utf-8')}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    value = json.load(response)
                count = value.get("count") if isinstance(value, dict) else None
                tokens = value.get("tokens") if isinstance(value, dict) else None
                if (
                    not isinstance(count, int)
                    or not isinstance(tokens, list)
                    or count != len(tokens)
                ):
                    raise ValueError("invalid tokenizer response")
                return count
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                failures.append(type(exc).__name__)
        raise ValueError("all WebShop tokenizer endpoints failed: " + ",".join(failures))


def _profile(
    deployment: ResolvedDeployment,
    *,
    temperature: float,
    thinking_enabled: bool = False,
) -> OpenAiCompatibleProfile:
    spec = deployment.spec
    reserve = min(8_192, max(4_096, spec.context_length // 4))
    keep = min(8_192, max(1, (spec.context_length - reserve) // 2))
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
                "reasoning": thinking_enabled,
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
                "compaction_keep_recent_tokens": keep,
                "max_compactions_per_episode": 2,
            },
            "generation": {
                "temperature": temperature,
                "seed_mode": "payload-hook",
                "thinking_enabled": thinking_enabled,
            },
        }
    )


def _reflection_profiles(
    deployment: ResolvedDeployment,
    replicas: Sequence[ResolvedDeployment],
    *,
    dedicated: bool,
    thinking_enabled: bool = False,
) -> dict[str, OpenAiCompatibleProfile]:
    """Keep reflection settings, and colocate its requests unless explicitly pinned."""
    base = _profile(deployment, temperature=0.0, thinking_enabled=thinking_enabled)
    return {
        item.deployment_id: (
            base
            if dedicated
            else base.model_copy(
                update={
                    "profile_id": item.deployment_id,
                    "provider": _profile(
                        item, temperature=0.0, thinking_enabled=thinking_enabled
                    ).provider,
                }
            )
        )
        for item in replicas
    }


def _resolve(
    config: WebShopExperimentYaml,
    suite: WebShopTaskSuite,
    deployment: ResolvedDeployment,
    deployments: list[ResolvedDeployment],
    reflection_deployment: ResolvedDeployment,
    reflection_profiles: dict[str, OpenAiCompatibleProfile],
    embedding: ResolvedEmbeddingDeployment,
    budget: ResolvedBudgetProfile,
    case_ids: list[str],
    artifact_receipt: WebShopStep150ArtifactReceipt | None,
) -> ResolvedExperiment:
    profile_ids = {"A": PROFILE_A_ID, "B": PROFILE_B_ID, "C": PROFILE_C_ID}
    snapshot = suite.snapshot(None)
    base: dict[str, JsonValue] = {
        "model": {
            "id": deployment.spec.model_id,
            "artifact_id": config.resources.model_artifact_id,
            "artifact_receipt": (
                None
                if artifact_receipt is None
                else artifact_receipt.model_dump(mode="json", by_alias=True)
            ),
            "deployment_id": deployment.deployment_id,
            "entry_sha256": deployment.entry_sha256,
            "runtime_replicas": [
                {
                    "deployment_id": item.deployment_id,
                    "entry_sha256": item.entry_sha256,
                    "max_active_episodes": config.resources.replica_capacity,
                }
                for item in deployments
            ],
            "reflection_deployment_id": reflection_deployment.deployment_id,
            "reflection_deployment_ids": [
                profile.provider.id for profile in reflection_profiles.values()
            ],
        },
        "runtime": {
            "plugin_id": WEBSHOP_RUNTIME_ID,
            "version": WEBSHOP_SUITE_VERSION,
            "session_policy": {"fresh_session": True, "raw_transport_logging": True},
            "max_steps": config.runtime.max_steps,
            "history_turns": config.runtime.history_turns,
            "action_max_output_tokens": config.runtime.action_max_output_tokens,
            "train_temperature": config.runtime.train_temperature,
            "test_temperature": config.runtime.test_temperature,
            "thinking_enabled": config.runtime.thinking_enabled,
            "prompt_contract": config.runtime.prompt_contract,
            "memory_access": config.runtime.memory_access,
            "episode_batch_size": config.experiment.episode_batch_size,
        },
        "task": {"suite_id": "webshop", "snapshot_hash": snapshot.snapshot_hash},
        "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
        "tools": {"schema_hash": "webshop-step-v1"},
        "prompt": {
            "contract": config.runtime.prompt_contract,
        },
        "budget": cast(JsonValue, budget.values),
        "embedding": {
            "component_id": OpenAiEmbeddingProvider.component_id,
            "deployment_id": embedding.embedding_deployment_id,
            "entry_sha256": embedding.entry_sha256,
            "model_id": embedding.spec.model_id,
            "dimension": embedding.spec.dimension,
            "normalized": embedding.spec.normalized,
        },
        "memory": webshop_memory_config(
            PROFILE_A_ID,
            config.memory,
            prompt_contract=config.runtime.prompt_contract,
            reflection_thinking_enabled=config.runtime.reflection_thinking_enabled,
        ),
    }
    return resolve_experiment(
        ExperimentPlan(
            experiment_id=config.experiment.experiment_id,
            seed=config.experiment.seed,
            rollout_sampling_seed=config.experiment.rollout_sampling_seed,
            epochs=config.experiment.epochs,
            replicates=config.experiment.replicates,
            instance_ids=case_ids,
            base_config=base,
            arms=[
                ArmSpec(
                    arm_id=arm,
                    overlay=(
                        {}
                        if arm == "A"
                        else {
                            "memory": webshop_memory_config(
                                profile_ids[arm],
                                config.memory,
                                prompt_contract=config.runtime.prompt_contract,
                                reflection_thinking_enabled=(
                                    config.runtime.reflection_thinking_enabled
                                ),
                            )
                        }
                    ),
                )
                for arm in config.experiment.arms
            ],
            allowed_arm_differences=WEBSHOP_ALLOWED_ARM_DIFFERENCES,
            schedule_mode=ScheduleMode(config.experiment.schedule_mode),
            random_tape_contract=config.experiment.random_tape_contract,
        )
    )


class _Progress:
    def __init__(self, total: int, path: Path, stream: TextIO = sys.stderr) -> None:
        self._total = total
        self._path = path
        self._stream = stream
        self._started = time.monotonic()
        self._seen = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def after_episode(self, scheduled: ScheduledEpisode, result: EpisodeResult) -> None:
        self._seen += 1
        outcome = result.outcome
        success = bool(
            outcome is not None
            and outcome.task_status is TaskStatus.PASS
            and outcome.failure_class is FailureClass.SUCCESS
        )
        infra = bool(
            outcome is not None and outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR
        )
        record = {
            "schema": "webshop_progress/v1",
            "episode_id": result.episode_id,
            "arm": scheduled.arm_id,
            "epoch": scheduled.epoch_index + 1,
            "case_id": scheduled.instance_id,
            "success": success,
            "infrastructure_error": infra,
            "elapsed_seconds": time.monotonic() - self._started,
        }
        self._file.write(canonical_json(record) + "\n")
        self._file.flush()
        print(
            f"[webshop] {self._seen}/{self._total} arm={scheduled.arm_id} "
            f"epoch={scheduled.epoch_index + 1} case={scheduled.instance_id} "
            f"status={'infra' if infra else 'success' if success else result.status.value}",
            file=self._stream,
            flush=True,
        )

    def close(self) -> None:
        self._file.close()


def _epoch_terminal_episode_ids(
    schedule: Sequence[ScheduledEpisode],
) -> frozenset[str]:
    terminals: dict[tuple[str, int], ScheduledEpisode] = {}
    for scheduled in schedule:
        key = (scheduled.run_id, scheduled.epoch_index)
        previous = terminals.get(key)
        if previous is None or scheduled.episode_index > previous.episode_index:
            terminals[key] = scheduled
    return frozenset(item.episode_id for item in terminals.values())


def _resolve_study_scope(config: object) -> str:
    experiment = config.experiment
    runtime = config.runtime
    if (
        experiment.arms == ["A", "C"]
        and runtime.prompt_contract == "plain_thought_action_v1"
    ):
        return "memrl_paired_pilot"
    if (
        len(experiment.arms) == 1
        and experiment.arms[0] in {"A", "C"}
        and runtime.prompt_contract
        in {
            "plain_thought_action_v1",
            "concise_native_thinking_action_v1",
            "seed_xml_action_v1",
            "seed_xml_think_action_v1",
        }
    ):
        return "memdist_v17_batch"
    raise ValueError(
        "maintained WebShop runner accepts paired plain Thought/Action A/C or "
        "single-arm plain/concise-native-thinking/XML evaluation"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", type=Path, required=True)
    parser.add_argument(
        "--webshop-assets",
        "--data-root",
        dest="asset_root",
        type=Path,
        required=True,
        help="root containing data/ and search_engine/indexes/",
    )
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--mirror-evidence-dir", type=Path)
    parser.add_argument("--resource-registry", type=Path, required=True)
    parser.add_argument("--model-artifact-receipt", type=Path)
    parser.add_argument("--expected-model-source-checkpoint", type=Path)
    parser.add_argument("--credential-source-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run and args.resume:
        parser.error("--dry-run and --resume are mutually exclusive")
    if not args.dry_run and args.credential_source_dir is None:
        parser.error("--credential-source-dir is required unless --dry-run is used")

    loaded = load_experiment_yaml(args.experiment_config, WebShopExperimentYaml)
    config = loaded.config
    if bool(args.model_artifact_receipt) != bool(args.expected_model_source_checkpoint):
        parser.error(
            "--model-artifact-receipt and --expected-model-source-checkpoint must be paired"
        )
    try:
        study_scope = _resolve_study_scope(config)
    except ValueError as error:
        parser.error(str(error))
    if args.mirror_evidence_dir is not None and args.resume and not args.evidence_dir.exists():
        restore_evidence_mirror(args.mirror_evidence_dir, args.evidence_dir)
    indices = config.dataset.ordered_indices()
    artifact_receipt = (
        None
        if args.model_artifact_receipt is None
        else load_verified_step150_receipt(
            args.model_artifact_receipt,
            expected_artifact_id=config.resources.model_artifact_id,
            expected_source_checkpoint=args.expected_model_source_checkpoint,
            expected_source_actor=(args.expected_model_source_checkpoint / "global_step_150/actor"),
        )
    )
    backend = OfficialWebShopBackend(
        args.asset_root,
        case_indices=indices,
        case_splits=config.dataset.case_splits(),
        seed=config.experiment.seed,
        test_count=config.dataset.test_count,
    )
    suite = WebShopTaskSuite(
        backend,
        journal_root=args.evidence_dir / "webshop-journals",
        max_steps=config.runtime.max_steps,
        history_turns=config.runtime.history_turns,
        prompt_contract=config.runtime.prompt_contract,
        memory_access=config.runtime.memory_access,
    )
    case_splits = config.dataset.case_splits()
    cases = [suite.case(make_case(index, split=case_splits[index]).case_id) for index in indices]
    case_ids = [case.case_id for case in cases]

    registry = load_resource_registry(args.resource_registry)
    deployment = resolve_deployment(registry, config.resources.deployment_id)
    deployments = [
        resolve_deployment(registry, item) for item in config.resources.deployment_pool_ids
    ]
    if any(item.spec.model_id != deployment.spec.model_id for item in deployments):
        parser.error("all WebShop replicas must serve the same model ID")
    reflection_deployment = (
        deployment
        if config.resources.reflection_deployment_id is None
        else resolve_deployment(registry, config.resources.reflection_deployment_id)
    )
    if reflection_deployment.spec.model_id != deployment.spec.model_id:
        parser.error("WebShop reflection deployment must serve the policy model ID")
    reflection_profiles = _reflection_profiles(
        reflection_deployment,
        deployments,
        dedicated=config.resources.reflection_deployment_id is not None,
        thinking_enabled=config.runtime.reflection_thinking_enabled,
    )
    embedding = resolve_embedding_deployment(registry, config.resources.embedding_deployment_id)
    budget = resolve_budget_profile(registry, config.resources.budget_profile_id)
    resolved = _resolve(
        config,
        suite,
        deployment,
        deployments,
        reflection_deployment,
        reflection_profiles,
        embedding,
        budget,
        case_ids,
        artifact_receipt,
    )
    plan = {
        "schema": "webshop_run_plan/v1",
        "experiment_config": config.model_dump(mode="json"),
        "experiment_config_semantic_sha256": loaded.semantic_sha256,
        "cases": [case.model_dump(mode="json") for case in cases],
        "split_counts": {
            "train": len(config.dataset.train_case_indices),
            "valid": len(config.dataset.valid_case_indices),
            "test": len(config.dataset.test_case_indices),
        },
        "dataset_snapshot": suite.snapshot(None).model_dump(mode="json"),
        "model_artifact_id": config.resources.model_artifact_id,
        "model_artifact_receipt_path": (
            None
            if args.model_artifact_receipt is None
            else str(args.model_artifact_receipt.resolve())
        ),
        "expected_model_source_checkpoint": (
            None
            if args.expected_model_source_checkpoint is None
            else str(args.expected_model_source_checkpoint.resolve())
        ),
        "model_artifact_receipt": (
            None
            if artifact_receipt is None
            else artifact_receipt.model_dump(mode="json", by_alias=True)
        ),
        "deployment_ids": config.resources.deployment_pool_ids,
        "reflection_deployment_id": reflection_deployment.deployment_id,
        "reflection_deployment_ids": [
            profile.provider.id for profile in reflection_profiles.values()
        ],
        "embedding_deployment_id": embedding.embedding_deployment_id,
        "budget_profile_id": budget.budget_profile_id,
        "prompt_contract": config.runtime.prompt_contract,
        "study_scope": study_scope,
        "resolved_experiment": resolved.model_dump(mode="json"),
        "dry_run": args.dry_run,
        "real_environment_started": False,
    }
    print(canonical_json(plan))
    if args.dry_run:
        return 0

    prepare_evidence_dir(args.evidence_dir, plan=plan, resume=args.resume)
    mirror = (
        None
        if args.mirror_evidence_dir is None
        else BatchEvidenceMirror(args.evidence_dir, args.mirror_evidence_dir, resume=args.resume)
    )
    if mirror is not None:
        mirror.sync()
    assert args.credential_source_dir is not None
    broker = CredentialBroker(args.credential_source_dir)
    tokenizer = _SGLangTokenizer(deployments, credential_broker=broker)

    def replica(item: ResolvedDeployment) -> RuntimeReplica:
        profile = _profile(
            item,
            temperature=config.runtime.train_temperature,
            thinking_enabled=config.runtime.thinking_enabled,
        )
        reflection_profile = reflection_profiles[item.deployment_id]

        def runtime_factory(scheduled, instance):  # type: ignore[no-untyped-def]
            del scheduled
            case = suite.case(str(instance.instance_id))
            return WebShopAgentRuntime(
                case,
                OpenAiModelRuntime(profile, credential_broker=broker),
                max_steps=config.runtime.max_steps,
                action_max_output_tokens=config.runtime.action_max_output_tokens,
                train_temperature=config.runtime.train_temperature,
                evaluation_temperature=config.runtime.test_temperature,
                prompt_contract=config.runtime.prompt_contract,
            )

        def reflection_runtime_factory(scheduled, instance):  # type: ignore[no-untyped-def]
            del scheduled, instance
            return SingleTurnModelAgentRuntime(
                OpenAiModelRuntime(reflection_profile, credential_broker=broker),
                plugin_id=WEBSHOP_RUNTIME_ID,
                plugin_version=WEBSHOP_SUITE_VERSION,
            )

        return RuntimeReplica(
            replica_id=item.deployment_id,
            runtime_factory=runtime_factory,
            reflection_runtime_factory=reflection_runtime_factory,
            max_active_tasks=config.resources.replica_capacity,
        )

    replicas = [replica(item) for item in deployments]
    pool = RuntimeReplicaPool(replicas)
    runner = ExperimentRunner(
        ExperimentDeps(
            root=args.evidence_dir / "engine",
            embedder_factory=lambda run: OpenAiEmbeddingProvider.from_resolved_deployment(
                embedding, credential_broker=broker
            ),
            profile_factory=functools.partial(webshop_profile_factory, tokenizer=tokenizer),
            runtime_factory=replicas[0].runtime_factory,
            reflection_runtime_factory=replicas[0].reflection_runtime_factory,
            concurrency=RunConcurrencyConfig(
                episode_batch_size=config.experiment.episode_batch_size
            ),
            runtime_replica_pool=pool,
            episode_batch_key_factory=lambda _scheduled, instance: (
                suite.case(str(instance.instance_id)).split
            ),
            checkpoint_policy="epoch",
        ),
        resolved=resolved,
        suite=suite,
    )
    progress = _Progress(len(runner.schedule), args.evidence_dir / "progress.jsonl")
    epoch_terminal_ids = _epoch_terminal_episode_ids(runner.schedule)

    def after_batch(
        completed_batch: Sequence[tuple[ScheduledEpisode, EpisodeResult]],
    ) -> None:
        if mirror is None or not completed_batch:
            return
        if completed_batch[-1][0].episode_id in epoch_terminal_ids:
            mirror.sync()

    try:
        result = runner.run(
            after_episode=progress.after_episode,
            after_batch=after_batch,
        )
    except BaseException:
        if mirror is not None:
            mirror.sync()
        raise
    finally:
        progress.close()

    schedule = {item.episode_id: item for item in runner.schedule}
    runs: list[dict[str, Any]] = []
    for run in result.runs:
        by_split: dict[str, list[Any]] = {"train": [], "valid": [], "test": []}
        by_epoch_split: dict[int, dict[str, list[Any]]] = {}
        for episode in run.episode_results:
            if episode.outcome is None:
                continue
            scheduled = schedule[episode.episode_id]
            split = suite.case(scheduled.instance_id).split
            by_split[split].append(episode.outcome)
            by_epoch_split.setdefault(
                scheduled.epoch_index + 1,
                {"train": [], "valid": [], "test": []},
            )[split].append(episode.outcome)
        runs.append(
            {
                **run.model_dump(mode="json"),
                "split_aggregate_metrics": {
                    split: suite.aggregate(outcomes)
                    for split, outcomes in by_split.items()
                    if outcomes
                },
                "epoch_split_aggregate_metrics": {
                    str(epoch): {
                        split: suite.aggregate(outcomes)
                        for split, outcomes in splits.items()
                        if outcomes
                    }
                    for epoch, splits in sorted(by_epoch_split.items())
                },
            }
        )
    report = {
        "schema": "webshop_memrl_report/v1",
        "failed_memory_view": os.environ.get("MEMDIST_WEBSHOP_FAILED_MEMORY_VIEW", "stored"),
        "experiment_id": result.experiment_id,
        "model_artifact_id": config.resources.model_artifact_id,
        "model_artifact_receipt": (
            None
            if artifact_receipt is None
            else artifact_receipt.model_dump(mode="json", by_alias=True)
        ),
        "prompt_contract": config.runtime.prompt_contract,
        "study_scope": plan["study_scope"],
        "runs": runs,
        "nonclaim": (
            "One internal MemDist v17 rollout batch; acceptance is decided by the "
            "campaign core, not by this report."
            if plan["study_scope"] == "memdist_v17_batch"
            else (
                "Bounded strict Thought/Action paired A/C pilot. A Memory-benefit "
                "conclusion requires a larger replicated held-out experiment."
            )
        ),
    }
    seal_report(args.evidence_dir, report, resume=args.resume)
    if mirror is not None:
        mirror.sync()
    print(canonical_json(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
