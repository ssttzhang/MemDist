"""Stateful command adapter from rollouts to the existing MemRL runner."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from memdist.benchmarks.memrl import MemRLBatchResult
from memdist.benchmarks.seed_event_store import SFTEvidenceContract, extract_episode
from memdist.contracts import MemoryAccess, MemoryCarry, RolloutPurpose
from memdist.sft.records import FullTrajectorySFTRecord

ConfigBuilder = Callable[
    [str, tuple[str, ...], MemoryAccess, RolloutPurpose, str], Mapping[str, object]
]
ModelPreparer = Callable[[str], None]
EpisodeExtractor = Callable[..., FullTrajectorySFTRecord]


@dataclass(frozen=True)
class MemorySource:
    checkpoint_dir: Path
    artifact_root: Path
    manifest_hash: str


@dataclass(frozen=True)
class _RunState:
    run: dict[str, object]
    memory: MemorySource | None
    memory_entries: int
    episode_ids: tuple[str, ...]
    database: Path
    artifact_root: Path


class MemRLCommandSession:
    """Execute batches in subprocesses while carrying one Memory bank forward."""

    def __init__(
        self,
        *,
        python: Path,
        runner: Path,
        root: Path,
        runner_args: Sequence[str],
        batch_runner_args: Sequence[str] = (),
        build_config: ConfigBuilder,
        sft_contract: SFTEvidenceContract,
        prepare_model: ModelPreparer | None = None,
        episode_extractor: EpisodeExtractor = extract_episode,
        runner_environment: Mapping[str, str] | None = None,
    ) -> None:
        self.python = python
        self.runner = runner
        self.root = root
        self.runner_args = tuple(runner_args)
        self.batch_runner_args = tuple(batch_runner_args)
        self.build_config = build_config
        self.sft_contract = sft_contract
        self.prepare_model = prepare_model
        self.episode_extractor = episode_extractor
        self.runner_environment = dict(runner_environment or {})
        self._memory: MemorySource | None = None
        self._memory_entries = 0
        self._prune_next: float | None = None
        self._batch_index = 0

    @property
    def memory_source(self) -> MemorySource | None:
        return self._memory

    def execute(
        self,
        backend: object,
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
    ) -> MemRLBatchResult:
        return self._execute(
            backend,
            model_id,
            case_ids,
            memory_access,
            purpose,
            attempts=1,
            attempt_offset=0,
            successful_only=False,
        )

    def execute_attempts(
        self,
        backend: object,
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
        *,
        attempts: int,
        attempt_offset: int = 0,
        successful_only: bool = True,
    ) -> MemRLBatchResult:
        """Run independent epochs for pass@k acquisition.

        WebShop uses the experiment seed to construct its catalog. Vary
        only the policy RNG there so a retry keeps the original goal.
        """

        if purpose != "acquisition":
            raise ValueError("multi-attempt execution is reserved for acquisition")
        if attempts < 1 or attempt_offset < 0:
            raise ValueError("attempts must be positive and attempt_offset non-negative")
        return self._execute(
            backend,
            model_id,
            case_ids,
            memory_access,
            purpose,
            attempts=attempts,
            attempt_offset=attempt_offset,
            successful_only=successful_only,
        )

    def restore_memory(self, source: MemorySource, *, entries: int) -> None:
        """Seed a standalone read-only acquisition from existing Memory evidence."""

        if self._batch_index != 0 or self._memory is not None:
            raise ValueError("Memory can only be restored into a fresh command session")
        if entries < 0:
            raise ValueError("Memory entry count cannot be negative")
        self._memory = source
        self._memory_entries = entries

    def _execute(
        self,
        backend: object,
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
        *,
        attempts: int,
        attempt_offset: int,
        successful_only: bool,
    ) -> MemRLBatchResult:
        del backend
        if self.prepare_model is not None:
            self.prepare_model(model_id)
        self._batch_index += 1
        batch_id = f"{self._batch_index:04d}-{purpose}"
        batch_root = self.root / "batches" / batch_id
        evidence = batch_root / "evidence"
        config_path = batch_root / "experiment.json"
        batch_root.mkdir(parents=True, exist_ok=False)
        config = deepcopy(
            dict(self.build_config(model_id, case_ids, memory_access, purpose, batch_id))
        )
        if attempts != 1 or attempt_offset != 0:
            experiment = config.get("experiment")
            if not isinstance(experiment, dict):
                raise ValueError("MemRL experiment config has no experiment section")
            seed = experiment.get("seed")
            if not isinstance(seed, int):
                raise ValueError("MemRL experiment seed must be an integer")
            experiment["epochs"] = attempts
            if config.get("config_schema") == "webshop_memrl_experiment/v1":
                # The same numeric goal index denotes another product if the
                # catalog seed changes. Keep the data RNG fixed across retries.
                sampling_seed = experiment.get("rollout_sampling_seed")
                if sampling_seed is None:
                    sampling_seed = seed
                experiment["rollout_sampling_seed"] = sampling_seed + attempt_offset
            else:
                experiment["seed"] = seed + attempt_offset
        config_path.write_text(
            json.dumps(
                config,
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        command = [
            str(self.python),
            "-m",
            "memdist.benchmarks.memrl_batch_runner",
            "--memrl-runner",
            str(self.runner),
            "--memory-access",
            memory_access,
            *self.batch_runner_args,
        ]
        if memory_access != "none" and self._memory is not None and self._memory_entries > 0:
            command.extend(
                [
                    "--memory-checkpoint",
                    str(self._memory.checkpoint_dir),
                    "--memory-artifacts",
                    str(self._memory.artifact_root),
                    "--memory-manifest-hash",
                    self._memory.manifest_hash,
                ]
            )
            if self._prune_next is not None:
                command.extend(["--prune-fraction", str(self._prune_next)])
        command.extend(
            [
                "--experiment-config",
                str(config_path),
                "--evidence-dir",
                str(evidence),
                *self.runner_args,
            ]
        )
        if self.runner_environment:
            subprocess.run(command, check=True, env={**os.environ, **self.runner_environment})
        else:
            subprocess.run(command, check=True)
        experiment = config.get("experiment")
        replicates = experiment.get("replicates", 1) if isinstance(experiment, dict) else 1
        states = (
            _load_run_states(evidence)
            if isinstance(replicates, int) and replicates > 1
            else (_load_run_state(evidence),)
        )
        state = states[0]
        invalid_multi_run = (
            purpose not in ("teacher", "student", "test") or memory_access == "read_write"
        )
        if len(states) > 1 and invalid_multi_run:
            raise ValueError("multiple MemRL runs are reserved for read-only validation")
        trajectories: tuple[object, ...] = ()
        if purpose == "acquisition":
            trajectories = _extract_trajectories(
                state,
                self.sft_contract,
                successful_only=successful_only,
                episode_extractor=self.episode_extractor,
            )
        if memory_access == "read_write":
            if state.memory is None:
                raise ValueError("mutable MemRL batch did not export a Memory checkpoint")
            self._memory = state.memory
            self._memory_entries = state.memory_entries
            self._prune_next = None
        return MemRLBatchResult(
            run=state.run,
            runs=tuple(item.run for item in states),
            trajectories=trajectories,
            memory_entries=state.memory_entries,
        )

    def carry_memory(self, carry: MemoryCarry) -> None:
        if self._memory is None:
            raise ValueError("cannot carry Memory before a mutable discovery batch")
        self._prune_next = carry.prune_fraction


def _load_run_state(evidence: Path) -> _RunState:
    states = _load_run_states(evidence)
    if len(states) != 1:
        raise ValueError("MemDist batch must produce exactly one MemRL run")
    return states[0]


def _load_run_states(evidence: Path) -> tuple[_RunState, ...]:
    report = json.loads((evidence / "report.json").read_text(encoding="utf-8"))
    runs = report.get("runs")
    if not isinstance(runs, list) or not runs or not all(isinstance(run, dict) for run in runs):
        raise ValueError("MemDist batch must produce one or more MemRL runs")
    return tuple(_load_single_run_state(run) for run in runs)


def _load_single_run_state(run: dict[str, object]) -> _RunState:
    database = Path(str(run["store_path"]))
    artifact_root = Path(str(run["artifact_path"]))
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro&immutable=1", uri=True)
    try:
        checkpoint = connection.execute(
            "SELECT manifest_hash, export_path FROM checkpoints ORDER BY up_to_seq DESC LIMIT 1"
        ).fetchone()
        memory_entries = int(
            connection.execute("SELECT COUNT(*) FROM memory_entries").fetchone()[0]
        )
        episode_ids = tuple(
            str(row[0])
            for row in connection.execute(
                "SELECT episode_id FROM episodes "
                "WHERE status IN ('complete', 'effective_failure') ORDER BY episode_id"
            )
        )
    finally:
        connection.close()
    memory = (
        None
        if checkpoint is None
        else MemorySource(
            checkpoint_dir=Path(str(checkpoint[1])),
            artifact_root=artifact_root,
            manifest_hash=str(checkpoint[0]),
        )
    )
    return _RunState(
        run=run,
        memory=memory,
        memory_entries=memory_entries,
        episode_ids=episode_ids,
        database=database,
        artifact_root=artifact_root,
    )


def _extract_trajectories(
    state: _RunState,
    contract: SFTEvidenceContract,
    *,
    successful_only: bool = False,
    episode_extractor: EpisodeExtractor = extract_episode,
) -> tuple[object, ...]:
    connection = sqlite3.connect(f"file:{state.database.resolve()}?mode=ro&immutable=1", uri=True)
    try:
        episode_ids = state.episode_ids
        if successful_only:
            # A failed episode can stop before its first model call (for
            # example, initial context overflow). It has no SFT decisions.
            successful_ids = {
                str(row[0]) for row in connection.execute(
                    "SELECT episode_id FROM events WHERE event_type = 'evaluation_completed' "
                    "AND json_extract(payload_json, '$.outcome.task_status') = 'pass'"
                )
            }
            episode_ids = tuple(item for item in episode_ids if item in successful_ids)
        records = tuple(
            episode_extractor(
                connection,
                episode_id,
                contract=contract,
                artifact_root=state.artifact_root,
            )
            for episode_id in episode_ids
        )
    finally:
        connection.close()
    if successful_only:
        records = tuple(record for record in records if record.outcome == "pass")
    return tuple(
        sorted(
            records,
            key=lambda record: (
                record.case_id,
                record.source_epoch_index,
                record.source_episode_id,
            ),
        )
    )
