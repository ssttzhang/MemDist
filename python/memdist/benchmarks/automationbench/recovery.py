"""Recover closed first-outer work without repeating Memory, Q or teacher draws.

Operations must establish that the previous owner and its writers have stopped
before calling prepare_recovery. Original native records stay at their old paths.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from memdist.config import RunConfig
from memdist.contracts import RolloutBatch
from memdist.contracts.base import atomic_write_json
from memrl.experiment.scheduler import stable_id

from .adapter import rollout_batch
from .data import AutomationBenchSelection
from .memory import observable_messages


@dataclass(frozen=True)
class CachedDiscoveryGroup:
    episodes: tuple[dict[str, Any], ...]
    injected_memory_counts: tuple[int, ...]


@dataclass(frozen=True)
class DiscoveryRecovery:
    source: Path
    run_id: str
    completed_receipts: tuple[dict[str, Any], ...]
    partial_batch_id: int
    partial_cases: tuple[str, ...]
    partial_group: CachedDiscoveryGroup | None
    readonly_receipts: tuple[dict[str, Any], ...] = ()

    def completed_batch(self, discovery_index: int, cases: tuple[str, ...], model_id: str) -> RolloutBatch | None:
        if discovery_index > len(self.completed_receipts):
            return None
        if discovery_index < 1:
            raise ValueError("discovery indices start at one")
        receipt = self.completed_receipts[discovery_index - 1]
        if tuple(receipt["case_ids"]) != cases or receipt["model_id"] != model_id:
            raise ValueError("cached discovery differs from the requested model or cases")
        return rollout_batch([
            {"task_id": case, "score": score, "success": score == 1}
            for case, score in zip(cases, receipt["task_scores"], strict=True)
        ], cases, memory_entries=receipt["memory_entries"],
            metrics={"recovered_from": str(self.source), "source_batch": receipt["batch"]})

    def cached_group(self, batch_id: int, cases: tuple[str, ...]) -> CachedDiscoveryGroup | None:
        if batch_id != self.partial_batch_id or not set(cases) & set(self.partial_cases):
            return None
        if cases != self.partial_cases:
            raise ValueError("recovery must reuse the original complete episode group")
        return self.partial_group

    def readonly_receipt(self, batch_id: int) -> dict[str, Any]:
        return next(receipt for receipt in self.readonly_receipts if receipt["batch"] == batch_id)

    def cached_readonly_batch(self, batch_id: int, cases: tuple[str, ...], model_id: str,
                              access: str, purpose: str, seed: int, temperature: float) -> RolloutBatch | None:
        if batch_id not in {receipt["batch"] for receipt in self.readonly_receipts}:
            return None
        receipt = self.readonly_receipt(batch_id)
        if (tuple(receipt["case_ids"]) != cases or receipt["model_id"] != model_id
                or receipt["memory_access"] != access or receipt["purpose"] != purpose
                or receipt["seed"] != seed or receipt["temperature"] != temperature):
            raise ValueError("cached read-only evaluation differs from the requested call")
        return rollout_batch([
            {"task_id": case, "score": score, "success": score == 1}
            for case, score in zip(cases, receipt["task_scores"], strict=True)
        ], cases, memory_entries=receipt["memory_entries"],
            metrics={"recovered_from": str(self.source), "source_batch": receipt["batch"]})


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _native_episode(path: Path) -> tuple[dict[str, Any], int, float]:
    """Project a successful native export to the existing public runtime result."""
    result, state = _read(path), _read(path.parent / "worker-status.json")
    if state.get("provider_errors") != [] or state.get("auxiliary_calls") != []:
        raise ValueError("native recovery candidate has provider or auxiliary errors")
    tasks = result.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != 1 or tasks[0].get("errors"):
        raise ValueError("native recovery candidate has no unique completed task")
    if result.get("summary", {}).get("aborted_tasks") and not state.get("budget_stop_reason"):
        raise ValueError("native recovery candidate has an unexplained abort")
    exchanges_path = path.parent / "provider-exchanges.jsonl"
    exchanges = [json.loads(line) for line in exchanges_path.read_text().splitlines() if line.strip()]
    if not exchanges:
        raise ValueError("native recovery candidate has no captured provider request")
    for exchange in exchanges:
        if exchange.get("error") or exchange.get("http_status", 200) >= 400:
            if not (exchange.get("error_kind") == "context_budget" and exchange.get("http_status") == 400
                    and state.get("budget_stop_reason") == "context_budget"):
                raise ValueError("native recovery candidate has an unexpected provider error")
    first = exchanges[0]["request"]
    injections = [message for message in first["messages"]
                  if message.get("role") == "system" and "<automationbench_retrieved_memory>" in str(message.get("content", ""))]
    if len(injections) > 1:
        raise ValueError("native recovery candidate has ambiguous Memory injection")
    task = tasks[0]
    episode = {
        "task_id": task["name"], "score": float(task["score"]), "success": task["passed"],
        "messages": task.get("messages", []), "trajectory": task.get("messages", []),
        "provider_exchanges_path": str(exchanges_path), "provider_exchanges": exchanges,
        "injected_memory_message": injections[0] if injections else None,
        "native_result_path": str(path), "model": first["model"], "seed": first["seed"],
        "purpose": "discovery", "status": "completed", "benchmark_version": "1.0.6",
        "budget_stop_reason": state.get("budget_stop_reason"),
        "budget_stops": state.get("budget_stops", []),
        "truncated_response_count": state.get("truncated_response_count", 0),
    }
    rollout_batch([episode], (episode["task_id"],))
    return episode, first["seed"], first["temperature"]


def prepare_recovery(config: RunConfig, selection: AutomationBenchSelection) -> DiscoveryRecovery | None:
    """Copy an operationally confirmed closed bank and recover exact committed groups.

    Supports discovery before the first audit, or five discovery batches followed
    by the complete three-seed baseline and Memory teacher audit. It does not
    infer intermediate Memory snapshots or rerun already committed trajectories.
    """
    settings = config.automationbench
    if settings is None or settings.recovery_from is None:
        return None
    source = settings.recovery_from
    previous = _read(source / "config.json")
    plan = _read(source / "plan.json")
    for name in ("model", "embedding_model", "memory", "sft_max_length"):
        if previous[name] != config.model_dump(mode="json")[name]:
            raise ValueError(f"recovery changes {name}")
    for name in ("seed", "temperature", "validation_temperature", "evaluation_seeds", "train_per_outer",
                 "max_outers", "control_size", "max_steps", "max_output_tokens", "context_length", "sft_seed"):
        if previous["automationbench"][name] != settings.model_dump(mode="json")[name]:
            raise ValueError(f"recovery changes AutomationBench {name}")
    if previous["automationbench"].get("no_tool_turn_limit", 3) != settings.no_tool_turn_limit:
        raise ValueError("recovery changes AutomationBench no_tool_turn_limit")
    group_size = config.runtime.episode_batch_size
    if previous["runtime"]["episode_batch_size"] != group_size:
        raise ValueError("recovery changes the discovery frozen-Memory group size")
    if tuple(plan["control_panel"]) != selection.control_panel or tuple(map(tuple, plan["discovery_batches"])) != selection.discovery_batches:
        raise ValueError("recovery changes fixed data selections")
    all_receipts = tuple(_read(p) for p in sorted((source / "episodes").glob("batch-*.json")))
    receipts = tuple(r for r in all_receipts if r["purpose"] == "discovery")
    readonly = tuple(r for r in all_receipts if r["purpose"] != "discovery")
    if len(receipts) > 5 or any(r["batch"] != i or r["purpose"] != "discovery" or r["memory_access"] != "read_write"
                                 or r["seed"] != settings.seed + i - 1
                                 or tuple(r["case_ids"]) != selection.discovery_batches[0]
                                 for i, r in enumerate(receipts, 1)):
        raise ValueError("recovery supports only the first discovery/teacher boundary")
    if readonly:
        expected_audits = [(access, seed) for access in ("none", "read_only") for seed in settings.evaluation_seeds]
        if len(receipts) != 5 or len(readonly) != len(expected_audits):
            raise ValueError("post-teacher recovery requires five discovery and six complete evaluation batches")
        for receipt, (access, seed), index in zip(readonly, expected_audits, range(6, 12), strict=True):
            if (receipt["batch"] != index or receipt["purpose"] != "teacher" or receipt["memory_access"] != access
                    or receipt["seed"] != seed or tuple(receipt["case_ids"]) != selection.control_panel
                    or receipt["model_id"] != str(config.model) or receipt["temperature"] != settings.validation_temperature
                    or receipt["memory_entries"] != receipts[-1]["memory_entries"]):
                raise ValueError("cached teacher audit differs from the original fixed protocol")
    for receipt in all_receipts:
        native_paths = receipt.get("native_results", [])
        if len(native_paths) != len(receipt["case_ids"]):
            raise ValueError("completed discovery receipt requires all native evidence paths")
        for case, score, path in zip(receipt["case_ids"], receipt["task_scores"], native_paths, strict=True):
            episode, native_seed, temperature = _native_episode(Path(path))
            if (episode["task_id"] != case or episode["score"] != score or native_seed != receipt["seed"]
                    or temperature != receipt["temperature"] or episode["model"] != config.policy_model_id):
                raise ValueError("completed receipt differs from its original native evidence")
    prior_recovery = source / "recovery.json"
    run_id = _read(prior_recovery)["run_id"] if prior_recovery.is_file() else stable_id("automationbench", previous["output_dir"])
    pointer = _read(source / "memory/current.json")
    bank = source / "memory" / f"generation-{pointer['generation']:04d}"
    with sqlite3.connect(f"file:{bank / 'events.sqlite'}?mode=ro", uri=True) as connection:
        committed = {row[0] for row in connection.execute("SELECT episode_id FROM events WHERE event_type='memories_committed' AND operation_id LIKE 'episode:%:memory'")}
        utilities = {row[0]: len(json.loads(row[1])["estimates"]) for row in connection.execute("SELECT episode_id,payload_json FROM events WHERE event_type='utilities_updated'")}
        reflections = {row[0]: json.loads(row[1]) for row in connection.execute("SELECT episode_id,payload_json FROM events WHERE event_type='memory_reflection_finished'")}
    expected = {stable_id(run_id, str(receipt["batch"]), case, str(receipt["seed"]))
                for receipt in receipts for case in receipt["case_ids"]}
    if not expected <= committed:
        raise ValueError("completed discovery receipt lacks its committed Memory operation")
    batch_id = len(receipts) + 1
    cases = selection.discovery_batches[0]
    seed = settings.seed + batch_id - 1
    partial = tuple(case for case in cases if stable_id(run_id, str(batch_id), case, str(seed)) in committed)
    if partial != cases[:len(partial)] or len(partial) % group_size or (readonly and partial):
        raise ValueError("partial discovery commits are not complete original rollout groups")
    partial_ids = {stable_id(run_id, str(batch_id), case, str(seed)) for case in partial}
    if committed != expected | partial_ids:
        raise ValueError("Memory contains commits outside the recovered discovery prefix")
    recovered_group = None
    if partial:
        if len(partial) > group_size:
            raise ValueError("recovery currently supports one committed partial-batch group")
        matches: dict[str, list[dict[str, Any]]] = {case: [] for case in partial}
        for path in (source / "episodes").glob("*/native-result.json"):
            try:
                episode, candidate_seed, temperature = _native_episode(path)
            except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError):
                continue  # Failed attempts remain evidence and are never reused.
            if episode["task_id"] in matches and candidate_seed == seed and temperature == settings.temperature and episode["model"] == config.policy_model_id:
                matches[episode["task_id"]].append(episode)
        if any(len(values) != 1 for values in matches.values()):
            raise ValueError("committed partial cases require unique successful native evidence")
        episodes = tuple(matches[case][0] for case in partial)
        for case, episode in zip(partial, episodes, strict=True):
            episode_id = stable_id(run_id, str(batch_id), case, str(seed))
            reflection = reflections[episode_id]
            request_id = reflection.get("request_artifact") or reflection["reflection"]["assembled_request_artifact"]
            prompt = _read(bank / "artifacts/sha256" / request_id[:2] / request_id)
            learned = json.loads(prompt["user_prompt"].split("\n", 1)[1])
            public = list(episode["messages"])
            if episode["injected_memory_message"] is not None:
                public.insert(0, episode["injected_memory_message"])
            if learned != {"task_name": case, "messages": observable_messages(public), "aggregate_score": episode["score"]}:
                raise ValueError("native partial episode differs from the committed Memory evidence")
        counts = tuple(utilities[stable_id(run_id, str(batch_id), case, str(seed))] for case in partial)
        recovered_group = CachedDiscoveryGroup(episodes, counts)
    shutil.copytree(source / "memory", config.output_dir / "memory")
    recovery = DiscoveryRecovery(source, run_id, receipts, batch_id, partial, recovered_group, readonly)
    atomic_write_json(config.output_dir / "recovery.json", {
        "source": str(source), "run_id": run_id, "completed_batches": len(receipts),
        "partial_batch": batch_id, "partial_cases": list(partial),
        "reused_readonly_batches": [r["batch"] for r in readonly],
        "reused_native_results": [e["native_result_path"] for e in recovered_group.episodes] if recovered_group else [],
        "source_owner": "operations confirmed previous owner and writers closed before preparation",
    })
    return recovery
