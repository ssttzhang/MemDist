#!/usr/bin/env python3
"""Run a declarative official ALFWorld experiment through ExperimentRunner."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO, cast

from memdist.benchmarks.alfworld.injection_dedup import deduplicate_profile
from memrl.contracts.model_runtime import ModelMessage
from memrl.domain.base import JsonValue, canonical_json
from memrl.domain.outcome import FailureClass, TaskStatus
from memrl.engine.runner import EpisodeResult
from memrl.experiment.concurrency import (
    RunConcurrencyConfig,
    RuntimeReplica,
    RuntimeReplicaPool,
)
from memrl.experiment.config import (
    ArmSpec,
    ExperimentPlan,
    ResolvedExperiment,
    ScheduleMode,
    config_hash,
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
from memrl.experiment.runner import (
    BatchTiming,
    ExperimentDeps,
    ExperimentRunner,
    abc_profile_factory,
)
from memrl.experiment.scheduler import ScheduledEpisode
from memrl.experiment.yaml_config import ExperimentYamlError, load_experiment_yaml
from memrl.memory.openai_embeddings import OpenAiEmbeddingProvider
from memrl.memory.profiles import PROFILE_A_ID, PROFILE_GROUP_B_ID, PROFILE_GROUP_C_ID
from memrl.runtimes.model_agent import SingleTurnModelAgentRuntime
from memrl.runtimes.openai_model import OpenAiModelRuntime
from memrl.runtimes.openai_profile import CredentialBroker, OpenAiCompatibleProfile
from memrl.tasks.alfworld import ALFWorldBackend, ALFWorldCase, OfficialALFWorldBackend
from memrl.tasks.alfworld_engine import (
    ALFWORLD_HYBRID_PROMPT_CONTRACT,
    ALFWORLD_HYBRID_RUNTIME_ID,
    ALFWORLD_HYBRID_RUNTIME_VERSION,
    ALFWORLD_RUNTIME_ID,
    ALFWORLD_SUITE_VERSION,
    ALFWorldAgentRuntime,
    ALFWorldHybridAgentRuntime,
    ALFWorldTaskSuite,
    hybrid_alfworld_prompt_digest,
)
from memrl.tasks.alfworld_experiment import (
    ALFWORLD_ALLOWED_ARM_DIFFERENCES,
    ALFWorldExperimentYaml,
    ALFWorldHybridExperimentYaml,
    ALFWorldMemorySpec,
    alfworld_hybrid_memory_config,
    alfworld_memory_config,
)

_YAML_SCIENTIFIC_OPTIONS = frozenset(
    {
        "--experiment-id",
        "--deployment-id",
        "--embedding-deployment-id",
        "--budget-profile",
        "--split",
        "--case-id",
        "--limit",
        "--epochs",
        "--arms",
        "--seed",
        "--max-steps",
        "--max-invalid-actions",
        "--history-turns",
    }
)

_MEMORY_DEDUPLICATE_ENV = "MEMDIST_ALFWORLD_MEMORY_DEDUPLICATE"


def alfworld_profile_factory(*positional: Any, **keywords: Any) -> Any:
    """Build the native profile and apply the explicitly configured ALF hook."""

    profile = abc_profile_factory(*positional, **keywords)
    mode = os.environ.get(_MEMORY_DEDUPLICATE_ENV, "0")
    if mode == "0":
        return profile
    if mode != "1":
        raise ValueError(f"{_MEMORY_DEDUPLICATE_ENV} must be 0 or 1, got {mode!r}")
    return deduplicate_profile(profile)


class _SGLangTokenCounter:
    """Exact raw and single-user-chat counter from sealed SGLang replicas."""

    def __init__(
        self,
        deployments: Sequence[ResolvedDeployment],
        *,
        credential_broker: CredentialBroker,
        thinking_enabled: bool = False,
    ) -> None:
        targets: list[tuple[str, str, str]] = []
        for deployment in deployments:
            spec = deployment.spec
            if spec.preflight_mode != "self_hosted_strict" or not spec.endpoint.endswith("/v1"):
                raise ValueError("exact ALFWorld Memory accounting requires local SGLang replicas")
            targets.append(
                (
                    spec.endpoint.rstrip("/") + "/tokenize",
                    spec.model_id,
                    spec.credential_id,
                )
            )
        if not targets:
            raise ValueError("exact ALFWorld Memory accounting has no serving replica")
        self._targets = tuple(targets)
        self._credential_broker = credential_broker
        self._thinking_enabled = thinking_enabled
        self._lock = threading.Lock()
        self._next = 0

    @property
    def endpoints(self) -> tuple[str, ...]:
        return tuple(endpoint for endpoint, _, _ in self._targets)

    def _ordered_targets(self) -> tuple[tuple[str, str, str], ...]:
        with self._lock:
            start = self._next
            self._next = (self._next + 1) % len(self._targets)
        return self._targets[start:] + self._targets[:start]

    def _tokenize(
        self,
        endpoint: str,
        model_id: str,
        credential_id: str,
        text: str,
        *,
        as_chat: bool,
        chat_messages: Sequence[ModelMessage] | None = None,
    ) -> tuple[int, ...]:
        document: dict[str, object] = {"model": model_id}
        if as_chat:
            messages = (
                list(chat_messages)
                if chat_messages is not None
                else [ModelMessage(role="user", content=text)]
            )
            document["messages"] = [
                {"role": message.role, "content": message.content} for message in messages
            ]
            document["chat_template_kwargs"] = {"enable_thinking": self._thinking_enabled}
        else:
            document["prompt"] = text
        body = json.dumps(document, ensure_ascii=False).encode("utf-8")
        credential = self._credential_broker.prepare(credential_id)
        try:
            secret = credential.file.read_text(encoding="utf-8")
            request = urllib.request.Request(
                endpoint,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {secret}",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                value = json.load(response)
        finally:
            credential.cleanup()
        count = value.get("count") if isinstance(value, dict) else None
        tokens = value.get("tokens") if isinstance(value, dict) else None
        if (
            not isinstance(count, int)
            or count < 0
            or not isinstance(tokens, list)
            or count != len(tokens)
            or not all(isinstance(item, int) for item in tokens)
        ):
            raise ValueError("invalid_response")
        return tuple(tokens)

    def count_tokens(self, text: str) -> int:
        failures: list[str] = []
        for endpoint, model_id, credential_id in self._ordered_targets():
            try:
                return len(
                    self._tokenize(
                        endpoint,
                        model_id,
                        credential_id,
                        text,
                        as_chat=False,
                    )
                )
            except (OSError, urllib.error.HTTPError, json.JSONDecodeError, ValueError) as exc:
                failures.append(type(exc).__name__)
                continue
        raise ValueError("all sealed SGLang tokenizer endpoints failed: " + ",".join(failures))

    def count_user_message_tokens(self, text: str) -> int:
        failures: list[str] = []
        for endpoint, model_id, credential_id in self._ordered_targets():
            try:
                return len(
                    self._tokenize(
                        endpoint,
                        model_id,
                        credential_id,
                        text,
                        as_chat=True,
                    )
                )
            except (OSError, urllib.error.HTTPError, json.JSONDecodeError, ValueError) as exc:
                failures.append(type(exc).__name__)
                continue
        raise ValueError("all sealed SGLang chat-tokenizer endpoints failed: " + ",".join(failures))

    def count_chat_message_tokens(self, messages: Sequence[ModelMessage]) -> int:
        if not messages:
            raise ValueError("chat tokenizer requires at least one message")
        failures: list[str] = []
        for endpoint, model_id, credential_id in self._ordered_targets():
            try:
                return len(
                    self._tokenize(
                        endpoint,
                        model_id,
                        credential_id,
                        "",
                        as_chat=True,
                        chat_messages=messages,
                    )
                )
            except (OSError, urllib.error.HTTPError, json.JSONDecodeError, ValueError) as exc:
                failures.append(type(exc).__name__)
                continue
        raise ValueError("all sealed SGLang chat-tokenizer endpoints failed: " + ",".join(failures))

    def seal_identity(self, corpus: Sequence[str]) -> dict[str, JsonValue]:
        """Verify every live replica uses exactly the same served tokenizer."""
        if not corpus:
            raise ValueError("tokenizer identity corpus must not be empty")
        expected: tuple[tuple[int, ...], ...] | None = None
        expected_chat: tuple[tuple[int, ...], ...] | None = None
        failures: list[str] = []
        for endpoint, model_id, credential_id in self._targets:
            try:
                observed = tuple(
                    self._tokenize(
                        endpoint,
                        model_id,
                        credential_id,
                        text,
                        as_chat=False,
                    )
                    for text in corpus
                )
                observed_chat = tuple(
                    self._tokenize(
                        endpoint,
                        model_id,
                        credential_id,
                        text,
                        as_chat=True,
                    )
                    for text in corpus
                )
            except (OSError, urllib.error.HTTPError, json.JSONDecodeError, ValueError) as exc:
                failures.append(f"{endpoint}:{type(exc).__name__}")
                continue
            if expected is None:
                expected = observed
                expected_chat = observed_chat
            elif observed != expected:
                raise ValueError("sealed SGLang replicas expose different tokenizer identities")
            elif observed_chat != expected_chat:
                raise ValueError("sealed SGLang replicas expose different chat-token identities")
        if failures:
            raise ValueError("tokenizer identity probe failed: " + ",".join(failures))
        if expected is None:
            raise ValueError("tokenizer identity probe produced no result")
        assert expected_chat is not None
        probes: list[dict[str, JsonValue]] = [
            {
                "text": text,
                "raw_token_ids": list(token_ids),
                "single_user_chat_token_ids": list(chat_token_ids),
            }
            for text, token_ids, chat_token_ids in zip(corpus, expected, expected_chat, strict=True)
        ]
        digest = hashlib.sha256(canonical_json(probes).encode("utf-8")).hexdigest()
        return {
            "request_semantics": "sglang_tokenize_raw_and_single_user_messages/v2",
            "replicas_verified": len(self._targets),
            "chat_template_kwargs": {"enable_thinking": self._thinking_enabled},
            "probes": probes,
            "token_ids_sha256": digest,
        }

    def seal_hybrid_chat_identity(self) -> dict[str, JsonValue]:
        """Verify system+user chat-template identity across every replica."""
        probes = (
            (
                ModelMessage(role="system", content="Prior ALFWorld experience."),
                ModelMessage(role="user", content="Current SEED observation and actions."),
            ),
            (ModelMessage(role="user", content="Arm A exact single-user probe."),),
        )
        expected: tuple[tuple[int, ...], ...] | None = None
        records: list[dict[str, JsonValue]] = []
        failures: list[str] = []
        for endpoint, model_id, credential_id in self._targets:
            try:
                observed = tuple(
                    self._tokenize(
                        endpoint,
                        model_id,
                        credential_id,
                        "",
                        as_chat=True,
                        chat_messages=messages,
                    )
                    for messages in probes
                )
            except (OSError, urllib.error.HTTPError, json.JSONDecodeError, ValueError) as exc:
                failures.append(f"{endpoint}:{type(exc).__name__}")
                continue
            if expected is None:
                expected = observed
                records = [
                    {
                        "messages": [
                            {"role": message.role, "content": message.content}
                            for message in messages
                        ],
                        "chat_token_ids": list(token_ids),
                    }
                    for messages, token_ids in zip(probes, observed, strict=True)
                ]
            elif observed != expected:
                raise ValueError(
                    "sealed SGLang replicas expose different hybrid chat-token identities"
                )
        if failures:
            raise ValueError("hybrid tokenizer identity probe failed: " + ",".join(failures))
        if expected is None:
            raise ValueError("hybrid tokenizer identity probe produced no result")
        return {
            "request_semantics": "sglang_complete_ordered_chat_messages/v1",
            "replicas_verified": len(self._targets),
            "probes": records,
            "token_ids_sha256": hashlib.sha256(canonical_json(records).encode("utf-8")).hexdigest(),
        }


def _load_memory_tokenizer(
    deployments: Sequence[ResolvedDeployment],
    *,
    credential_broker: CredentialBroker,
    thinking_enabled: bool = False,
    hybrid: bool = False,
) -> tuple[_SGLangTokenCounter, dict[str, JsonValue]]:
    tokenizer = _SGLangTokenCounter(
        deployments,
        credential_broker=credential_broker,
        thinking_enabled=thinking_enabled,
    )
    identity = tokenizer.seal_identity(
        (
            "MemRL exact tokenizer identity probe",
            "<think>inspect</think>\n<action>look</action>",
            "中文标点：检查当前状态。",  # noqa: RUF001 - tokenizer identity probe
            "Relevant retrieved Memory:\n[memory 1]\nOutcome: SUCCESS",
        )
    )
    binding: dict[str, JsonValue] = {
        "accounting_schema": (
            "sglang_served_tokenizer_complete_chat_exact/v3"
            if hybrid
            else "sglang_served_tokenizer_and_single_user_chat_exact/v2"
        ),
        "deployment_entries": [
            {
                "deployment_id": item.deployment_id,
                "entry_sha256": item.entry_sha256,
                "model_id": item.spec.model_id,
                "tokenize_endpoint": item.spec.endpoint.rstrip("/") + "/tokenize",
            }
            for item in deployments
        ],
        "identity": identity,
    }
    if hybrid:
        binding["hybrid_chat_identity"] = tokenizer.seal_hybrid_chat_identity()
    return tokenizer, binding


class _SelectedBackend:
    """Keep the official session implementation while freezing a bounded catalog."""

    def __init__(self, backend: ALFWorldBackend, cases: list[ALFWorldCase]) -> None:
        self._backend = backend
        self._cases = cases

    def list_cases(self) -> list[ALFWorldCase]:
        return list(self._cases)

    def open_session(self, case: ALFWorldCase):  # type: ignore[no-untyped-def]
        return self._backend.open_session(case)

    def environment_digest(self) -> str:
        backend = cast(Any, self._backend)
        return cast(str, backend.environment_digest())


def _profile(
    deployment: ResolvedDeployment, *, thinking_enabled: bool, temperature: float
) -> OpenAiCompatibleProfile:
    spec = deployment.spec
    compaction_reserve = min(49152, max(4096, spec.context_length // 4))
    compaction_keep_recent = min(20000, max(1, (spec.context_length - compaction_reserve) // 2))
    thinking_format = (
        "qwen-chat-template" if spec.reasoning_parser.startswith("qwen") else spec.reasoning_parser
    )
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
                "reasoning": thinking_format != "none",
                "thinking_level": "high",
                "compat": {
                    "supports_developer_role": False,
                    "supports_reasoning_effort": False,
                    "supports_usage_in_streaming": False,
                    "max_tokens_field": "max_tokens",
                    "thinking_format": thinking_format,
                    "requires_reasoning_content_on_assistant_messages": False,
                    "supports_strict_mode": False,
                },
            },
            "transport": {"request_timeout_seconds": 1800.0, "redirect_policy": "none"},
            "session": {
                "compaction": "auto",
                "compaction_reserve_tokens": compaction_reserve,
                "compaction_keep_recent_tokens": compaction_keep_recent,
                "max_compactions_per_episode": 2,
            },
            "generation": {
                "temperature": temperature,
                "seed_mode": "payload-hook",
                "thinking_enabled": thinking_enabled,
            },
        }
    )


def _select_cases(
    source: list[ALFWorldCase],
    *,
    split: str,
    case_ids: list[str] | None,
    limit: int,
    task_families: Sequence[str] | None = None,
) -> list[ALFWorldCase]:
    if case_ids:
        by_id = {case.case_id: case for case in source}
        missing = sorted(set(case_ids) - set(by_id))
        if missing:
            raise ValueError(f"unknown ALFWorld case id: {missing[0]!r}")
        selected = [by_id[case_id] for case_id in case_ids]
    else:
        allowed_splits = (
            {"train", "valid_seen"}
            if split == "train_valid_seen"
            else {"train", "valid_seen", "valid_unseen"}
            if split == "all"
            else {split}
        )
        selected = [case for case in source if case.split in allowed_splits]
    if task_families:
        allowed_families = set(task_families)
        selected = [case for case in selected if case.task_family in allowed_families]
    selected = sorted(selected, key=lambda case: case.case_id)
    if limit:
        selected = selected[:limit]
    if not selected:
        raise ValueError("ALFWorld selection is empty")
    return selected


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or not math.isfinite(seconds):
        return "--:--:--"
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class ALFWorldProgressReporter:
    """Durable episode-level progress without contaminating stdout JSON."""

    def __init__(
        self,
        *,
        schedule: Sequence[ScheduledEpisode],
        case_splits: dict[str, str],
        engine_root: Path,
        progress_path: Path,
        epochs: int,
        stream: TextIO = sys.stderr,
    ) -> None:
        self._schedule = list(schedule)
        self._case_splits = case_splits
        self._engine_root = engine_root
        self._progress_path = progress_path
        self._epochs = epochs
        self._stream = stream
        self._started = time.monotonic()
        self._seen: set[str] = set()
        self._stats = {
            split: {"episodes": 0, "valid": 0, "successes": 0, "infra": 0}
            for split in ("train", "valid_seen", "valid_unseen")
        }
        self._split_totals = {
            split: sum(case_splits[item.instance_id] == split for item in self._schedule)
            for split in self._stats
        }
        self._memory_count: int | None = None
        self._load_existing()
        self._initial_completed = len(self._seen)
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = progress_path.open("a", encoding="utf-8")

    def _load_existing(self) -> None:
        if not self._progress_path.exists():
            return
        try:
            lines = self._progress_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            try:
                record = json.loads(line)
                episode_id = str(record["episode_id"])
                split = str(record["split"])
                if episode_id in self._seen or split not in self._stats:
                    continue
                self._seen.add(episode_id)
                stats = self._stats[split]
                stats["episodes"] += 1
                stats["valid"] += int(bool(record.get("valid")))
                stats["successes"] += int(bool(record.get("success")))
                stats["infra"] += int(bool(record.get("infrastructure_error")))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue

    def _query_memory_count(self, run_id: str) -> int | None:
        store_path = self._engine_root / "runs" / run_id / "events.sqlite"
        if not store_path.exists():
            return self._memory_count
        try:
            connection = sqlite3.connect(f"file:{store_path}?mode=ro", uri=True, timeout=1.0)
            try:
                row = connection.execute(
                    "SELECT COUNT(*) FROM memory_entries WHERE namespace = ?", (run_id,)
                ).fetchone()
            finally:
                connection.close()
        except (OSError, sqlite3.Error):
            return self._memory_count
        return None if row is None else int(row[0])

    def after_episode(self, scheduled: ScheduledEpisode, result: EpisodeResult) -> None:
        split = self._case_splits[scheduled.instance_id]
        if result.episode_id in self._seen:
            return
        now = time.monotonic()

        outcome = result.outcome
        infrastructure = bool(
            outcome is not None and outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR
        )
        valid = outcome is not None and not infrastructure
        success = bool(
            outcome is not None
            and outcome.failure_class is FailureClass.SUCCESS
            and outcome.task_status is TaskStatus.PASS
        )
        stats = self._stats[split]
        stats["episodes"] += 1
        stats["valid"] += int(valid)
        stats["successes"] += int(success)
        stats["infra"] += int(infrastructure)
        self._seen.add(result.episode_id)
        completed = len(self._seen)
        total = len(self._schedule)
        elapsed = now - self._started
        # Synchronous batches commit in a quick burst after all Episodes finish.
        # Amortize wall time over every newly committed Episode rather than
        # attributing the whole batch duration to the first callback.
        newly_completed = completed - self._initial_completed
        mean_episode = elapsed / newly_completed if newly_completed > 0 else None
        eta = None if mean_episode is None else mean_episode * max(0, total - completed)
        split_rate = stats["successes"] / stats["valid"] if stats["valid"] else 0.0
        overall_valid = sum(item["valid"] for item in self._stats.values())
        overall_successes = sum(item["successes"] for item in self._stats.values())
        overall_rate = overall_successes / overall_valid if overall_valid else 0.0
        memory = "?" if self._memory_count is None else str(self._memory_count)
        status = "infra" if infrastructure else "success" if success else result.status.value
        message = (
            f"[progress] {completed}/{total} {100.0 * completed / total:5.1f}% "
            f"epoch={scheduled.epoch_index + 1}/{self._epochs} "
            f"split={split} {stats['episodes']}/{self._split_totals[split]} "
            f"status={status} split_sr={100.0 * split_rate:.1f}% "
            f"overall_sr={100.0 * overall_rate:.1f}% mem={memory} "
            f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)}"
        )
        terminal = stats["episodes"] == self._split_totals[split] or completed == total
        if self._stream.isatty():
            print(message, end="\n" if terminal else "\r", file=self._stream, flush=True)
        else:
            print(message, file=self._stream, flush=True)
        record = {
            "schema": "alfworld_progress/v1",
            "episode_id": result.episode_id,
            "run_id": scheduled.run_id,
            "epoch": scheduled.epoch_index + 1,
            "split": split,
            "completed": completed,
            "total": total,
            "valid": valid,
            "success": success,
            "infrastructure_error": infrastructure,
            "memory_count": self._memory_count,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta,
        }
        self._file.write(canonical_json(record) + "\n")
        self._file.flush()

    def after_batch(
        self,
        completed_batch: Sequence[tuple[ScheduledEpisode, EpisodeResult]],
    ) -> None:
        """Refresh the operational count once per durable batch, never per Episode."""
        if completed_batch:
            self._memory_count = self._query_memory_count(completed_batch[-1][0].run_id)

    def close(self) -> None:
        self._file.close()


class ALFWorldBatchTimingReporter:
    """Persist and print phase timings used to detect scale regressions."""

    def __init__(self, path: Path, *, stream: TextIO = sys.stderr) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        self._stream = stream

    def __call__(self, timing: BatchTiming) -> None:
        print(
            "[batch-timing] "
            f"epoch={timing.epoch_index + 1} batch={timing.batch_index + 1} "
            f"episodes={timing.episode_count} mem={timing.memory_count} "
            f"view={timing.view_load_seconds:.2f}s "
            f"index={timing.index_build_seconds:.2f}s "
            f"prepare={timing.prepare_seconds:.2f}s "
            f"commit={timing.commit_seconds:.2f}s "
            f"after={timing.after_batch_seconds:.2f}s "
            f"total={timing.total_seconds:.2f}s",
            file=self._stream,
            flush=True,
        )
        self._file.write(canonical_json(timing) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def _epoch_terminal_episode_ids(schedule: Sequence[ScheduledEpisode]) -> frozenset[str]:
    """Return the final scheduled Episode for every run/epoch lane."""
    terminals: dict[tuple[str, int], ScheduledEpisode] = {}
    for scheduled in schedule:
        key = (scheduled.run_id, scheduled.epoch_index)
        previous = terminals.get(key)
        if previous is None or scheduled.episode_index > previous.episode_index:
            terminals[key] = scheduled
    return frozenset(item.episode_id for item in terminals.values())


def _resolve(
    *,
    config: ALFWorldExperimentYaml | ALFWorldHybridExperimentYaml,
    suite: ALFWorldTaskSuite,
    deployment: ResolvedDeployment,
    deployment_pool: list[ResolvedDeployment],
    embedding: ResolvedEmbeddingDeployment,
    budget: ResolvedBudgetProfile,
    case_ids: list[str],
) -> ResolvedExperiment:
    hybrid = isinstance(config, ALFWorldHybridExperimentYaml)
    memory_config = alfworld_hybrid_memory_config if hybrid else alfworld_memory_config
    runtime_id = ALFWORLD_HYBRID_RUNTIME_ID if hybrid else ALFWORLD_RUNTIME_ID
    runtime_version = ALFWORLD_HYBRID_RUNTIME_VERSION if hybrid else ALFWORLD_SUITE_VERSION
    profile_ids = {"A": PROFILE_A_ID, "B": PROFILE_GROUP_B_ID, "C": PROFILE_GROUP_C_ID}
    arms = config.experiment.arms
    # Always overlay complete B/C configs on the minimal A schema.  This avoids
    # retaining profile-specific leaves when any ordered subset of arms is used.
    base_memory = memory_config(PROFILE_A_ID, config.memory)  # type: ignore[arg-type]
    snapshot = suite.snapshot(None)
    base: dict[str, JsonValue] = {
        "model": {
            "id": deployment.spec.model_id,
            "deployment_id": deployment.deployment_id,
            "entry_sha256": deployment.entry_sha256,
            "runtime_replicas": [
                {
                    "deployment_id": item.deployment_id,
                    "entry_sha256": item.entry_sha256,
                    "max_active_episodes": config.resources.replica_capacity,
                }
                for item in deployment_pool
            ],
        },
        "runtime": {
            "plugin_id": runtime_id,
            "version": runtime_version,
            "session_policy": {"fresh_session": True, "raw_transport_logging": True},
            "max_steps": suite.max_steps,
            "max_invalid_actions": suite.max_invalid_actions,
            "history_turns": suite.history_turns,
            "action_max_output_tokens": suite.action_max_output_tokens,
            "train_temperature": config.runtime.temperature,
            "evaluation_temperature": config.runtime.validation_temperature,
            "thinking_enabled": config.runtime.thinking_enabled,
            "prompt_contract": (ALFWORLD_HYBRID_PROMPT_CONTRACT if hybrid else "seed_alfworld_v1"),
            "message_layout": (
                "optional_system_memory_then_single_seed_user"
                if hybrid
                else "single_user_serialized_history"
            ),
            "response_format": "react_thought_action_lines_v1",
            "admissible_action_visibility": "full_current_list",
            "reference_prompt_max_tokens": None if hybrid else 2048,
            "reference_prompt_truncation": None if hybrid else "left",
            "prompt_limit_enforcement": (
                "provider_context_only_exact_complete_chat_usage_closure_v1"
                if hybrid
                else "exact_single_user_chat_with_usage_closure_v2"
            ),
            "provider_context_length": deployment.spec.context_length,
            "prompt_limit_priority": (
                "none_application_uncapped_preserve_all_seed_history_and_selected_memory"
                if hybrid
                else (
                    "preserve_current_then_all_selected_then_drop_oldest_history_then_memory_tail"
                )
            ),
            "episode_batch_size": config.experiment.episode_batch_size,
            "environment_execution": "spawn_process_per_episode_v1",
        },
        "task": {"suite_id": "alfworld", "snapshot_hash": snapshot.snapshot_hash},
        "static_knowledge": {"snapshot": "empty", "mode": "read_only"},
        "tools": {"schema_hash": "alfworld-step-v1"},
        "prompt": {
            "template_hash": (
                hybrid_alfworld_prompt_digest()
                if hybrid
                else cast(dict[str, Any], snapshot.config)["prompt_digest"]
            ),
            "decoder_policy": "single_action_line_v1",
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
        "memory": base_memory,
    }
    return resolve_experiment(
        ExperimentPlan(
            experiment_id=config.experiment.experiment_id,
            seed=config.experiment.seed,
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
                            "memory": memory_config(  # type: ignore[arg-type]
                                profile_ids[arm], config.memory
                            )
                        }
                    ),
                )
                for arm in arms
            ],
            # B/C are complete overlays on the fixed A base even when only a
            # single non-A arm is requested, so the same frozen difference
            # allow-list is required for every CLI arm selection.
            allowed_arm_differences=ALFWORLD_ALLOWED_ARM_DIFFERENCES,
            schedule_mode=ScheduleMode(config.experiment.schedule_mode),
            random_tape_contract=getattr(config.experiment, "random_tape_contract", "run_bound_v1"),
        )
    )


def _explicit_scientific_options(argv: Sequence[str]) -> list[str]:
    return sorted(
        option
        for option in _YAML_SCIENTIFIC_OPTIONS
        if any(token == option or token.startswith(f"{option}=") for token in argv)
    )


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-config", type=Path)
    parser.add_argument("--alfworld-config", type=Path, required=True)
    parser.add_argument("--experiment-id")
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument(
        "--mirror-evidence-dir",
        type=Path,
        help="durable epoch-boundary mirror when --evidence-dir is node-local",
    )
    parser.add_argument(
        "--defer-mirror-sync",
        action="store_true",
        help=(
            "resume against the existing mirror identity but keep subsequent evidence "
            "node-local; no automatic initial, epoch, error, or final mirror is published"
        ),
    )
    parser.add_argument("--credential-source-dir", type=Path)
    parser.add_argument(
        "--resource-registry",
        type=Path,
        default=Path("configs/experiment-resources.v1.json"),
    )
    parser.add_argument("--deployment-id", default="qwen36_tp8_legacy_v1")
    parser.add_argument(
        "--embedding-deployment-id", default="openai_text_embedding_3_large_4sapi_v1"
    )
    parser.add_argument("--budget-profile", default="alfworld_smoke_v1")
    parser.add_argument(
        "--split",
        choices=["train", "valid_seen", "valid_unseen", "train_valid_seen", "all"],
        default="train",
    )
    parser.add_argument("--case-id", dest="case_ids", action="append")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--arms", nargs="+", choices=["A", "B", "C"], default=["A"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--max-invalid-actions", type=int, default=2)
    parser.add_argument("--history-turns", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(raw_argv)
    if args.limit < 0 or args.epochs < 1 or args.max_steps < 1:
        parser.error("limit must be >= 0; epochs and max-steps must be >= 1")
    if args.dry_run and args.resume:
        parser.error("--dry-run and --resume are mutually exclusive")
    if args.defer_mirror_sync and not args.resume:
        parser.error("--defer-mirror-sync is only valid with --resume")
    if args.defer_mirror_sync and args.mirror_evidence_dir is None:
        parser.error("--defer-mirror-sync requires --mirror-evidence-dir")
    if not args.dry_run and args.credential_source_dir is None:
        parser.error("--credential-source-dir is required unless --dry-run is used")

    loaded_yaml = None
    if args.experiment_config is not None:
        conflicting = _explicit_scientific_options(raw_argv)
        if conflicting:
            parser.error(
                "--experiment-config cannot be combined with scientific CLI options: "
                + ", ".join(conflicting)
            )
        try:
            loaded_yaml = load_experiment_yaml(args.experiment_config, ALFWorldExperimentYaml)
        except ExperimentYamlError as legacy_exc:
            try:
                loaded_yaml = load_experiment_yaml(
                    args.experiment_config, ALFWorldHybridExperimentYaml
                )
            except ExperimentYamlError as hybrid_exc:
                parser.error(f"{legacy_exc}; hybrid schema: {hybrid_exc}")
        config = loaded_yaml.config
    else:
        if args.experiment_id is None:
            parser.error("--experiment-id is required without --experiment-config")
        config = ALFWorldExperimentYaml.model_validate(
            {
                "config_schema": "alfworld_memrl_experiment/v1",
                "experiment": {
                    "experiment_id": args.experiment_id,
                    "seed": args.seed,
                    "epochs": args.epochs,
                    "replicates": 1,
                    "arms": args.arms,
                    "schedule_mode": "interleaved",
                },
                "resources": {
                    "deployment_id": args.deployment_id,
                    "embedding_deployment_id": args.embedding_deployment_id,
                    "budget_profile_id": args.budget_profile,
                },
                "dataset": {
                    "split": args.split,
                    "case_ids": args.case_ids or [],
                    "limit": 0 if args.case_ids else args.limit,
                },
                "runtime": {
                    "max_steps": args.max_steps,
                    "max_invalid_actions": args.max_invalid_actions,
                    "history_turns": args.history_turns,
                    "action_max_output_tokens": 256,
                    "temperature": 0.0,
                    "thinking_enabled": True,
                },
                "memory": ALFWorldMemorySpec().model_dump(mode="json"),
            }
        )

    hybrid = isinstance(config, ALFWorldHybridExperimentYaml)
    resources = load_resource_registry(args.resource_registry)
    assert args.credential_source_dir is not None
    broker = CredentialBroker(args.credential_source_dir)
    deployment = resolve_deployment(resources, config.resources.deployment_id)
    deployment_ids = config.resources.deployment_pool_ids or [config.resources.deployment_id]
    deployments = [resolve_deployment(resources, item) for item in deployment_ids]
    if any(item.spec.model_id != deployment.spec.model_id for item in deployments):
        parser.error("all ALFWorld runtime replicas must serve the same model ID")
    try:
        memory_tokenizer, memory_tokenizer_binding = _load_memory_tokenizer(
            deployments,
            credential_broker=broker,
            thinking_enabled=config.runtime.thinking_enabled,
            hybrid=hybrid,
        )
    except ValueError as exc:
        parser.error(str(exc))
    embedding = resolve_embedding_deployment(resources, config.resources.embedding_deployment_id)
    budget = resolve_budget_profile(resources, config.resources.budget_profile_id)
    official = OfficialALFWorldBackend(args.alfworld_config)
    try:
        cases = _select_cases(
            list(official.list_cases()),
            split=config.dataset.split,
            case_ids=config.dataset.case_ids,
            limit=config.dataset.limit,
            task_families=config.dataset.task_families,
        )
    except ValueError as exc:
        parser.error(str(exc))
    suite = ALFWorldTaskSuite(
        _SelectedBackend(official, cases),
        journal_root=args.evidence_dir / "alfworld-journals",
        max_steps=config.runtime.max_steps,
        max_invalid_actions=config.runtime.max_invalid_actions,
        history_turns=config.runtime.history_turns,
        action_max_output_tokens=config.runtime.action_max_output_tokens,
    )
    resolved = _resolve(
        config=config,
        suite=suite,
        deployment=deployment,
        deployment_pool=deployments,
        embedding=embedding,
        budget=budget,
        case_ids=[case.case_id for case in cases],
    )
    plan = {
        "schema": "alfworld_run_plan/v1",
        "experiment_config": config.model_dump(mode="json"),
        # Resume binds semantic content, not comments, formatting or key order.
        "experiment_config_semantic_sha256": (
            config_hash(config.model_dump(mode="json"))
            if loaded_yaml is None
            else loaded_yaml.semantic_sha256
        ),
        "dry_run": args.dry_run,
        "cases": [case.case_id for case in cases],
        "split_counts": {
            split: sum(case.split == split for case in cases)
            for split in ("train", "valid_seen", "valid_unseen")
        },
        "dataset_snapshot": suite.snapshot(None).model_dump(mode="json"),
        "deployment_id": deployment.deployment_id,
        "runtime_replicas": [
            {
                "replica_id": item.deployment_id,
                "deployment_entry_sha256": item.entry_sha256,
                "max_active_episodes": config.resources.replica_capacity,
            }
            for item in deployments
        ],
        "embedding_deployment_id": embedding.embedding_deployment_id,
        "memory_tokenizer": memory_tokenizer_binding,
        "budget_profile": budget.budget_profile_id,
        "resolved_experiment": resolved.model_dump(mode="json"),
        "concurrency": {
            "max_active_runs": 1,
            "episode_batch_size": config.experiment.episode_batch_size,
        },
        "evidence_storage": {
            "mode": ("direct" if args.mirror_evidence_dir is None else "local_epoch_mirror_v1"),
            "durability_boundary": ("event" if args.mirror_evidence_dir is None else "epoch"),
            # Checkpoint/export records currently contain physical paths. Bind
            # the stable node-local path so cross-node resume fails early if a
            # caller overrides the standard /data location inconsistently.
            "work_path": str(args.evidence_dir.absolute()),
        },
        "real_environment_started": False,
    }
    print(canonical_json(plan))
    if args.dry_run:
        return 0

    if args.mirror_evidence_dir is not None and args.resume and not args.evidence_dir.exists():
        restore_evidence_mirror(args.mirror_evidence_dir, args.evidence_dir)
    prepare_evidence_dir(args.evidence_dir, plan=plan, resume=args.resume)
    evidence_mirror = (
        None
        if args.mirror_evidence_dir is None or args.defer_mirror_sync
        else BatchEvidenceMirror(
            args.evidence_dir,
            args.mirror_evidence_dir,
            resume=args.resume,
        )
    )
    if args.defer_mirror_sync:
        print(
            "[mirror] automatic publication deferred for this resume; "
            f"node-local evidence remains authoritative at {args.evidence_dir}",
            file=sys.stderr,
            flush=True,
        )

    def sync_evidence(reason: str) -> None:
        assert evidence_mirror is not None
        started = time.monotonic()
        print(
            f"[mirror] publishing {reason} snapshot #{evidence_mirror.sync_count + 1} to Ceph",
            file=sys.stderr,
            flush=True,
        )
        evidence_mirror.sync()
        print(
            f"[mirror] snapshot #{evidence_mirror.sync_count} complete "
            f"in {time.monotonic() - started:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    if evidence_mirror is not None:
        sync_evidence("initial")
    def runtime_replica(item: ResolvedDeployment) -> RuntimeReplica:
        primary_profile = _profile(
            item,
            thinking_enabled=config.runtime.thinking_enabled,
            temperature=config.runtime.temperature,
        )
        reflection_profile = _profile(
            item,
            thinking_enabled=config.memory.reflection_thinking_enabled,
            temperature=0.0,
        )

        def runtime_factory(scheduled, instance):  # type: ignore[no-untyped-def]
            del scheduled
            runtime_type = ALFWorldHybridAgentRuntime if hybrid else ALFWorldAgentRuntime
            kwargs: dict[str, Any] = {
                "max_steps": suite.max_steps,
                "max_invalid_actions": suite.max_invalid_actions,
                "history_turns": suite.history_turns,
                "action_max_output_tokens": suite.action_max_output_tokens,
                "train_temperature": config.runtime.temperature,
                "evaluation_temperature": config.runtime.validation_temperature,
                "prompt_tokenizer": memory_tokenizer,
            }
            if not hybrid:
                kwargs["prompt_max_tokens"] = 2048
            return runtime_type(
                suite.case(str(instance.instance_id)),
                OpenAiModelRuntime(primary_profile, credential_broker=broker),
                **kwargs,
            )

        def reflection_factory(scheduled, instance):  # type: ignore[no-untyped-def]
            del scheduled, instance
            return SingleTurnModelAgentRuntime(
                OpenAiModelRuntime(reflection_profile, credential_broker=broker),
                plugin_id=(ALFWORLD_HYBRID_RUNTIME_ID if hybrid else ALFWORLD_RUNTIME_ID),
                plugin_version=(
                    ALFWORLD_HYBRID_RUNTIME_VERSION if hybrid else ALFWORLD_SUITE_VERSION
                ),
            )

        return RuntimeReplica(
            replica_id=item.deployment_id,
            runtime_factory=runtime_factory,
            reflection_runtime_factory=reflection_factory,
            max_active_tasks=config.resources.replica_capacity,
        )

    replicas = [runtime_replica(item) for item in deployments]
    replica_pool = RuntimeReplicaPool(replicas)
    default_replica = replicas[0]

    batch_timing = ALFWorldBatchTimingReporter(args.evidence_dir / "batch-timing.jsonl")
    runner = ExperimentRunner(
        ExperimentDeps(
            root=args.evidence_dir / "engine",
            embedder_factory=lambda run: OpenAiEmbeddingProvider.from_resolved_deployment(
                embedding, credential_broker=broker
            ),
            profile_factory=functools.partial(
                alfworld_profile_factory,
                tokenizer=memory_tokenizer,
            ),
            runtime_factory=default_replica.runtime_factory,
            reflection_runtime_factory=default_replica.reflection_runtime_factory,
            concurrency=RunConcurrencyConfig(
                episode_batch_size=config.experiment.episode_batch_size
            ),
            runtime_replica_pool=(replica_pool if len(replicas) > 1 else None),
            # Do not let the final mutable train cases share a frozen Memory
            # view with the first held-out validation cases.
            episode_batch_key_factory=lambda _scheduled, instance: (
                suite.case(str(instance.instance_id)).split
            ),
            checkpoint_policy="epoch",
            batch_timing_hook=batch_timing,
        ),
        resolved=resolved,
        suite=suite,
    )
    progress = ALFWorldProgressReporter(
        schedule=runner.schedule,
        case_splits={case.case_id: case.split for case in cases},
        engine_root=args.evidence_dir / "engine",
        progress_path=args.evidence_dir / "progress.jsonl",
        epochs=config.experiment.epochs,
    )
    epoch_terminal_ids = _epoch_terminal_episode_ids(runner.schedule)

    def sync_after_epoch(
        completed_batch: Sequence[tuple[ScheduledEpisode, EpisodeResult]],
    ) -> None:
        if not completed_batch:
            return
        final_scheduled = completed_batch[-1][0]
        if final_scheduled.episode_id in epoch_terminal_ids:
            sync_evidence(f"epoch-{final_scheduled.epoch_index + 1}")

    def after_batch(
        completed_batch: Sequence[tuple[ScheduledEpisode, EpisodeResult]],
    ) -> None:
        progress.after_batch(completed_batch)
        if evidence_mirror is not None:
            sync_after_epoch(completed_batch)

    print(
        f"[progress] 0/{len(runner.schedule)} 0.0% starting "
        f"episode_batch_size={config.experiment.episode_batch_size}; "
        "durable completion updates appear after each batch commit",
        file=sys.stderr,
        flush=True,
    )
    try:
        result = runner.run(
            after_episode=progress.after_episode,
            after_batch=after_batch,
        )
    except BaseException:
        progress.close()
        batch_timing.close()
        if evidence_mirror is not None:
            try:
                sync_evidence("error")
            except Exception as mirror_error:
                print(
                    f"[mirror] final error snapshot also failed: {mirror_error}",
                    file=sys.stderr,
                    flush=True,
                )
        raise
    else:
        progress.close()
        batch_timing.close()

    schedule_by_episode = {item.episode_id: item for item in runner.schedule}
    split_metrics_by_run: dict[str, dict[str, dict[str, float]]] = {}
    for run in result.runs:
        split_outcomes: dict[str, list[Any]] = {
            "train": [],
            "valid_seen": [],
            "valid_unseen": [],
        }
        for episode_result in run.episode_results:
            scheduled = schedule_by_episode[episode_result.episode_id]
            outcome = episode_result.outcome
            if outcome is not None:
                split = suite.case(scheduled.instance_id).split
                split_outcomes[split].append(outcome)
        split_metrics_by_run[run.run_id] = {
            split: suite.aggregate(outcomes)
            for split, outcomes in split_outcomes.items()
            if outcomes
        }
    is_bounded_smoke = config.dataset.limit > 0 or bool(config.dataset.case_ids)
    report = {
        "schema": (
            "alfworld_smoke_report/v1" if is_bounded_smoke else "alfworld_experiment_report/v1"
        ),
        "experiment_id": result.experiment_id,
        "runs": [
            {
                **run.model_dump(mode="json"),
                "split_aggregate_metrics": split_metrics_by_run[run.run_id],
            }
            for run in result.runs
        ],
        "nonclaim": (
            "Smoke/mechanism evidence only; no Memory-benefit conclusion."
            if is_bounded_smoke
            else (
                "A single-arm run measures learning dynamics; it does not isolate "
                "a causal Memory benefit without matched A/B controls."
            )
        ),
    }
    seal_report(args.evidence_dir, report, resume=args.resume)
    if evidence_mirror is not None:
        sync_evidence("final-report")
    print(canonical_json(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
