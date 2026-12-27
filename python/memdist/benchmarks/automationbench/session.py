"""Bind native episodes, stock MemRL and exact SFT evidence to the core ports."""

from __future__ import annotations

import json
import re
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from threading import BoundedSemaphore

from memdist.benchmarks.evaluation import aggregate_evaluation_batches
from memdist.config import RunConfig
from memdist.contracts import MemoryAccess, RolloutBatch, RolloutPurpose
from memdist.contracts.base import atomic_write_json
from memdist.runtime.model_pool import ShellModelPool
from memrl.contracts.runtime import MemoryContext
from memrl.experiment.concurrency import ordered_parallel_preparation
from memrl.experiment.scheduler import stable_id
from memrl.memory.openai_embeddings import OpenAiEmbeddingProvider
from memrl.runtimes.openai_profile import CredentialBroker

from .adapter import rollout_batch
from .memory import (
    AutomationBenchMemorySession,
    ReflectionBudgetExhausted,
    ReflectionTransportTimeout,
)
from .runtime import NativeAutomationBenchRuntime
from .sft_data import record_from_episode


def _reflection_context_budget_details(http_response):
    """Match the native worker's explicit, numerically proven context errors."""
    if http_response.status_code != 400:
        return None
    try:
        response = json.loads(http_response.content)
    except (ValueError, TypeError):
        return None
    if not isinstance(response, dict):
        return None
    payload = response.get("error", response)
    if not isinstance(payload, dict) or str(payload.get("type", "")).lower() not in {
        "badrequesterror", "badrequest", "invalid_request_error",
    }:
        return None
    message = payload.get("message")
    if not isinstance(message, str):
        return None
    match = re.fullmatch(
        r"The input \((\d+) tokens\) is longer than the model's context length \((\d+) tokens\)\.",
        message, flags=re.IGNORECASE,
    )
    if match:
        inputs, limit = map(int, match.groups())
        return {"input_tokens": inputs, "context_length": limit} if inputs > limit else None
    match = re.fullmatch(
        r"Requested token count exceeds the model's maximum context length of (\d+) tokens\. "
        r"You requested a total of (\d+) tokens: (\d+) tokens from the input messages and "
        r"(\d+) tokens for the completion\. Please reduce the number of tokens in the input "
        r"messages or the completion to fit within the limit\.",
        message, flags=re.IGNORECASE,
    )
    if match:
        limit, total, inputs, completion = map(int, match.groups())
        if total == inputs + completion and total > limit:
            return {"input_tokens": inputs, "context_length": limit,
                    "requested_completion_tokens": completion, "requested_total_tokens": total}
    return None


class NativeTokenizerCounter:
    def __init__(self, model: Path) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=True)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        return len(self.tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=False,
            add_generation_prompt=True, enable_thinking=False,
        ))


class AutomationBenchSession:
    def __init__(self, config: RunConfig, pool: ShellModelPool,
                 train_case_ids: tuple[str, ...], *, memory_method: str = "memrl") -> None:
        from openai import OpenAI

        if memory_method not in {"memp", "memrl"}:
            raise ValueError(f"unknown Memory method {memory_method!r}")
        self.config, self.pool = config, pool
        settings = config.automationbench
        if settings is None:
            raise ValueError("AutomationBench session requires native settings")
        self.settings = settings
        self.train_case_ids = frozenset(train_case_ids)
        self.root = config.output_dir / "episodes"
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = stable_id("automationbench", str(config.output_dir))
        self.batch_index = 0
        self.discovery_index = 0
        self.recovery = None
        self.prompts: dict[str, str] = {}
        credentials = config.runtime_dir / "credentials"
        policy_key = (credentials / "qwen-vllm.key").read_text().strip()
        base_url = f"http://127.0.0.1:{config.runtime.policy_base_port}/v1"
        self.reflection_clients = [
            OpenAI(base_url=f"http://127.0.0.1:{config.runtime.policy_base_port + index}/v1",
                   api_key=policy_key, timeout=180, max_retries=1)
            for index in range(config.runtime.policy_replica_count)
        ]
        self.reflection_client = self.reflection_clients[0]
        self.native = NativeAutomationBenchRuntime(
            worker_command=settings.worker_command, output_root=self.root,
            source=config.data_root, base_url=base_url, model=config.policy_model_id,
            max_steps=settings.max_steps, max_tokens=settings.max_output_tokens,
            temperature=settings.temperature, seed=settings.seed,
            timeout_s=settings.timeout_seconds, api_key=policy_key,
            extra_request={"thinking_enabled": config.runtime.thinking_enabled,
                           "context_management": settings.context_management,
                           "no_tool_turn_limit": settings.no_tool_turn_limit},
        )
        embedder = OpenAiEmbeddingProvider(
            base_url=f"http://127.0.0.1:{config.runtime.embedding_port}/v1",
            model_id=config.embedding_model.name, model_version=config.embedding_model.name,
            credential_id="qwen-embedding-local.key", dimension=1024,
            credential_broker=CredentialBroker(credentials),
        )
        self.counter = NativeTokenizerCounter(config.model)
        self.memory = AutomationBenchMemorySession(
            config.output_dir / "memory", embedder, self.reflect,
            tokenizer=self.counter, top_k1=5, top_k2=config.memory.max_count,
            min_similarity=config.memory.min_similarity,
            score_margin=config.memory.score_margin,
            min_selected_count=config.memory.min_selected_count,
            lambda_weight=0.0 if memory_method == "memp" else 0.5,
            learn_utility=memory_method == "memrl",
        )

    def reflect(self, system: str, user: str, *, replica_index: int = 0) -> str:
        from uuid import uuid4

        from openai import APITimeoutError

        capture = self.config.output_dir / "reflection" / uuid4().hex
        capture.mkdir(parents=True, exist_ok=False)
        parameters = {
            "model": self.config.policy_model_id,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": 2048, "temperature": 0, "seed": self.settings.seed,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        atomic_write_json(capture / "parameters.json", parameters)
        started = time.monotonic()
        clients = getattr(self, "reflection_clients", None) or [self.reflection_client]
        selected_replica = replica_index % len(clients)
        client = clients[selected_replica]
        metadata = {
            "model": self.config.policy_model_id,
            "status": "started",
            "replica_index": selected_replica,
            "base_url": (
                str(client.base_url) if getattr(client, "base_url", None) is not None else None
            ),
            "started_at": datetime.now(UTC).isoformat(),
        }

        def record_http(http_response):
            # These are HTTP transport bytes, including SDK flattening of extra_body.
            # Do not persist headers: they may contain credentials.
            (capture / "request.json").write_bytes(http_response.request.content)
            (capture / "response.json").write_bytes(http_response.content)
            metadata["http_status"] = http_response.status_code

        try:
            if self.counter.count_messages(parameters["messages"]) + 2048 > self.settings.context_length:
                raise ReflectionBudgetExhausted("input_context", "AutomationBench reflection exceeds the configured context")
            raw = client.chat.completions.with_raw_response.create(**parameters)
            record_http(raw.http_response)
            response = raw.parse()
            if response.usage is not None:
                metadata["usage"] = response.usage.model_dump(mode="json")
            choice = response.choices[0]
            metadata["finish_reason"] = choice.finish_reason
            if choice.finish_reason == "length":
                raise ReflectionBudgetExhausted("model_output_length", "AutomationBench reflection reached its output budget")
            if not isinstance(choice.message.content, str) or not choice.message.content.strip():
                raise ValueError("AutomationBench reflection is empty")
            metadata["status"] = "completed"
            return choice.message.content
        except Exception as error:
            http_response = getattr(error, "response", None)
            if http_response is not None:
                record_http(http_response)
            budget = _reflection_context_budget_details(http_response) if http_response is not None else None
            if budget is not None:
                # Reuse the existing no-new-Memory/native-score-credit budget path.
                metadata.update(status="skipped_budget", skip_reason="input_context",
                                error_type=type(error).__name__, message=str(error),
                                context_budget=budget)
                raise ReflectionBudgetExhausted("input_context", str(error)) from error
            if isinstance(error, APITimeoutError):
                metadata.update(
                    status="skipped_transport_timeout", skip_reason="transport_timeout",
                    error_type=type(error).__name__, message=str(error),
                )
                raise ReflectionTransportTimeout(str(error)) from error
            metadata.update(status="error", error_type=type(error).__name__, message=str(error))
            if isinstance(error, ReflectionBudgetExhausted):
                metadata.update(status="skipped_budget", skip_reason=error.reason)
            raise
        finally:
            metadata["elapsed_seconds"] = time.monotonic() - started
            atomic_write_json(capture / "metadata.json", metadata)

    def _save_batch_receipt(self, receipt: dict) -> None:
        batch_id = receipt["batch"]
        atomic_write_json(self.root / f"batch-{batch_id:04d}.json", receipt)
        with (self.config.output_dir / "batches.jsonl").open("a") as stream:
            stream.write(json.dumps(receipt) + "\n")
        if self.settings.records_dir is not None:
            atomic_write_json(self.settings.records_dir / "batches" / f"batch-{batch_id:04d}.json", receipt)
        print(json.dumps({"event": "automationbench_batch_complete", **receipt}), flush=True)

    def _record_replayed_batch(self, original: dict) -> None:
        receipt = dict(original)
        receipt.update(
            recovered_from=str(self.recovery.source), recovery_replay=True,
            source_elapsed_seconds=receipt.get("source_elapsed_seconds", receipt["elapsed_seconds"]),
            elapsed_seconds=0.0,
        )
        self.batch_index = receipt["batch"]
        self._save_batch_receipt(receipt)

    def _batch(self, model_id: str, cases: tuple[str, ...], access: MemoryAccess,
               purpose: RolloutPurpose, *, seed: int, temperature: float,
               rest_outer: int | None = None) -> RolloutBatch:
        if access == "read_write" and (purpose != "discovery" or not set(cases) <= self.train_case_ids):
            raise ValueError("Only TRAIN discovery may update AutomationBench Memory")
        if purpose == "acquisition" and not set(cases) <= self.train_case_ids:
            raise ValueError("AutomationBench acquisition requires TRAIN cases")
        recovery = getattr(self, "recovery", None)
        if recovery is not None and purpose in {"teacher", "student", "test"}:
            next_batch = self.batch_index + 1
            cached = recovery.cached_readonly_batch(
                next_batch, cases, model_id=model_id, access=access,
                purpose=purpose, seed=seed, temperature=temperature,
            )
            if cached is not None:
                self._record_replayed_batch(recovery.readonly_receipt(next_batch))
                return cached
        self.pool.ensure(model_id)
        missing = [case for case in cases if case not in self.prompts]
        if missing:
            descriptions = self.native.describe(missing)
            if len(descriptions) != len(missing) or {row["task_name"] for row in descriptions} != set(missing):
                raise ValueError("Native task descriptions do not match requested cases")
            queries = {}
            for row in descriptions:
                prompt = row["prompt"]
                if not isinstance(prompt, list):
                    raise ValueError("Native task prompt must be a list of messages")
                users = [message.get("content") for message in prompt if message.get("role") == "user"]
                if len(users) != 1 or not isinstance(users[0], str) or not users[0].strip():
                    raise ValueError("AutomationBench requires one nonempty public user request")
                queries[row["task_name"]] = users[0]
            self.prompts.update(queries)
        self.batch_index += 1
        batch_id = self.batch_index
        started = time.monotonic()
        records, episodes, selected_counts = [], [], []
        recovered_cases = []
        batch_size = self.config.runtime.episode_batch_size
        replica_slots = [
            BoundedSemaphore(self.config.runtime.replica_capacity)
            for _ in range(self.config.runtime.policy_replica_count)
        ]
        # Read-only phases share an immutable bank, so completed episodes can
        # immediately release a worker to the next case. Discovery retains its
        # batch-start snapshot and ordered learning boundary.
        group_size = batch_size if access == "read_write" else max(1, len(cases))
        for offset in range(0, len(cases), group_size):
            group = cases[offset:offset + group_size]
            recovery = getattr(self, "recovery", None)
            cached = (
                recovery.cached_group(batch_id, group)
                if recovery is not None and purpose == "discovery" and access == "read_write"
                else None
            )
            if cached is not None:
                episodes.extend(cached.episodes)
                selected_counts.extend(cached.injected_memory_counts)
                recovered_cases.extend(group)
                continue
            identities = [stable_id(self.run_id, str(batch_id), case, str(seed)) for case in group]
            # Recall the entire batch before committing any of its outcomes.
            selections = [
                MemoryContext(injected_text="") if access == "none" else
                self.memory.recall(self.prompts[case], read_only=access == "read_only", episode_id=episode_id)
                for case, episode_id in zip(group, identities, strict=True)
            ]

            # Preserve the exact frozen selections for partial-group recovery.
            # Identical rendered texts can represent different credited IDs.
            for start in range(0, len(group), batch_size):
                manifest_offset = offset + start
                stop = start + batch_size
                atomic_write_json(self.root / f"group-{batch_id:04d}-{manifest_offset:04d}.json", {
                    "batch": batch_id, "offset": manifest_offset,
                    "case_ids": list(group[start:stop]),
                    "seed": seed, "purpose": purpose, "memory_access": access,
                    "episode_ids": identities[start:stop],
                    "selections": [
                        selection.model_dump(mode="json") for selection in selections[start:stop]
                    ],
                })

            def rollout(item):
                index, case, selection = item
                # Preserve the original per-group assignment, including when
                # batch size is not a multiple of the replica count.
                replica = index % batch_size % self.config.runtime.policy_replica_count
                port = self.config.runtime.policy_base_port + replica
                with replica_slots[replica]:
                    return self.native.run(
                        case, selection.injected_text or None,
                        base_url=f"http://127.0.0.1:{port}/v1",
                        seed=seed, temperature=temperature, purpose=purpose,
                    )

            operations = [
                partial(rollout, (index, case, selection))
                for index, (case, selection) in enumerate(zip(group, selections, strict=True))
            ]
            with ordered_parallel_preparation(
                operations, max_workers=batch_size, thread_name_prefix="automationbench-rollout",
            ) as prepared_results:
                group_episodes = list(prepared_results)
            rollout_batch(group_episodes, group)
            if any(episode["task_id"] != case for episode, case in zip(group_episodes, group, strict=True)):
                raise ValueError("Native rollout returned cases in a different order")
            if access == "read_write":
                learning = []
                for episode, episode_id, selection in zip(
                    group_episodes, identities, selections, strict=True
                ):
                    if episode.get("discard_trajectory"):
                        continue
                    public_messages = list(episode["messages"])
                    injected = episode.get("injected_memory_message")
                    if injected is not None:
                        public_messages.insert(0, injected)
                    learning.append({
                        "episode_id": episode_id,
                        "task_name": episode["task_id"],
                        "messages": public_messages,
                        "score": episode["score"],
                        "selection": selection,
                    })
                # SQLite stays on the coordinator. Only provider preparation is
                # concurrent; consume futures in the original episode order so
                # organizer decisions, Q updates and partial failure stay ordered.
                def reflect_with_capacity(system, user, *, replica_index):
                    replica = replica_index % self.config.runtime.policy_replica_count
                    with replica_slots[replica]:
                        return self.reflect(system, user, replica_index=replica_index)

                operations = [
                    (lambda: None) if self.memory.learning_completed(item["episode_id"]) else
                    partial(self.memory.prepare_reflection, **item,
                            reflector=partial(reflect_with_capacity, replica_index=index))
                    for index, item in enumerate(learning)
                ]
                with ordered_parallel_preparation(
                    operations,
                    max_workers=batch_size,
                    thread_name_prefix="automationbench-reflection",
                ) as prepared_results:
                    for item, prepared in zip(learning, prepared_results, strict=True):
                        self.memory.learn(**item, prepared_reflection=prepared)
            for episode, episode_id, selection in zip(group_episodes, identities, selections, strict=True):
                if (purpose == "acquisition" and access == "read_only"
                        or rest_outer is not None and episode["success"]):
                    record = record_from_episode(
                        episode, train_case_ids=self.train_case_ids, source_run_id=self.run_id,
                        source_episode_id=episode_id,
                        source_epoch_index=self.discovery_index if rest_outer is None else rest_outer,
                    )
                    if record is not None:
                        records.append(record)
                selected_counts.append(len(selection.memory_ids))
                episodes.append(episode)
        batch = rollout_batch(episodes, cases, trajectories=tuple(records), memory_entries=self.memory.count)
        auxiliary_calls = [call for episode in episodes for call in episode.get("auxiliary_calls", [])]
        usage_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        auxiliary_usage = None
        if all(isinstance(call.get("usage"), dict) and all(
            isinstance(call["usage"].get(key), int) for key in usage_fields
        ) for call in auxiliary_calls):
            auxiliary_usage = {key: sum(call["usage"][key] for call in auxiliary_calls) for key in usage_fields}
        receipt = {
            "batch": batch_id, "purpose": purpose, "memory_access": access,
            "model_id": model_id, "seed": seed, "temperature": temperature,
            "case_ids": list(cases), "task_scores": list(batch.metrics["task_scores"]),
            "successes": batch.outcomes.successes, "memory_entries": self.memory.count,
            "injected_memory_counts": selected_counts, "elapsed_seconds": time.monotonic() - started,
            "native_results": [episode["native_result_path"] for episode in episodes],
            "budget_stop_reasons": [episode.get("budget_stop_reason") for episode in episodes],
            "timeout_case_ids": list(batch.metrics["timeout_case_ids"]),
            "case_successes": list(batch.outcomes.passed),
            "truncated_response_counts": [episode.get("truncated_response_count", 0) for episode in episodes],
            "sft_decisions": sum(len(record.decision_contexts) for record in records),
            "recovered_case_ids": recovered_cases,
            "auxiliary_call_count": len(auxiliary_calls),
            "auxiliary_call_counts": [len(episode.get("auxiliary_calls", [])) for episode in episodes],
            "auxiliary_usage": auxiliary_usage,
            "auxiliary_actual_models": sorted({call["actual_model"] for call in auxiliary_calls}),
        }
        if purpose == "acquisition" and access == "none" and rest_outer is None:
            # A replay must rebuild the same teacher case list after this parent batch.
            receipt["student_reward_ceiling"] = 1.0
        self._save_batch_receipt(receipt)
        return batch

    def execute(self, model_id: str, cases: tuple[str, ...], access: MemoryAccess,
                purpose: RolloutPurpose) -> RolloutBatch:
        if purpose in {"teacher", "student", "test"}:
            return aggregate_evaluation_batches([
                self._batch(model_id, cases, access, purpose, seed=seed,
                            temperature=self.settings.validation_temperature)
                for seed in self.settings.evaluation_seeds
            ])
        self.discovery_index += 1
        recovery = getattr(self, "recovery", None)
        if recovery is not None and purpose == "discovery" and access == "read_write":
            cached = recovery.completed_batch(self.discovery_index, cases, model_id)
            if cached is not None:
                self._record_replayed_batch(recovery.completed_receipts[self.discovery_index - 1])
                return cached
        return self._batch(model_id, cases, access, purpose,
                           seed=self.settings.seed + self.discovery_index - 1,
                           temperature=self.settings.temperature)

    def execute_acquisition(self, model_id: str, cases: tuple[str, ...],
                            access: MemoryAccess, attempt_offset: int) -> RolloutBatch:
        return self._batch(model_id, cases, access, "acquisition",
                           seed=self.settings.seed + 10000 + attempt_offset,
                           temperature=self.settings.temperature)

    def execute_rest_attempt(self, model_id: str, cases: tuple[str, ...], *,
                             outer: int, attempt: int) -> RolloutBatch:
        return self._batch(model_id, cases, "none", "acquisition",
                           seed=self.settings.seed + 10000 + (outer - 1) * 10 + attempt - 1,
                           temperature=self.settings.temperature, rest_outer=outer)

    def close(self) -> None:
        self.memory.close()
        for client in getattr(self, "reflection_clients", None) or [self.reflection_client]:
            client.close()
