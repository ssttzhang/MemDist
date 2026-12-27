"""Assemble the ALFWorld adapter around the official MemRL backend."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from pathlib import Path

from memdist.benchmarks.alfworld.adapter import (
    STUDENT_HEADROOM_DENOMINATOR,
    TEACHER_HEADROOM_DENOMINATOR,
    AlfworldAdapter,
)
from memdist.benchmarks.alfworld.report import rollout_batch
from memdist.benchmarks.alfworld.sft_data import alfworld_to_sft_examples
from memdist.benchmarks.alfworld.splits import load_case_selection
from memdist.benchmarks.evaluation import aggregate_evaluation_batches
from memdist.benchmarks.memrl import MemRLBatchResult
from memdist.contracts import MemoryAccess, MemoryCarry, RolloutBatch, RolloutPurpose

OfficialExecutor = Callable[
    [object, str, tuple[str, ...], MemoryAccess, RolloutPurpose], MemRLBatchResult
]
OfficialAttemptExecutor = Callable[..., MemRLBatchResult]


def build_official_adapter(
    *,
    config_path: Path,
    control_manifest: Path,
    execute: OfficialExecutor,
    execute_attempts: OfficialAttemptExecutor | None = None,
    apply_memory_carry: Callable[[MemoryCarry], None],
    teacher_headroom_denominator: int = TEACHER_HEADROOM_DENOMINATOR,
    student_headroom_denominator: int = STUDENT_HEADROOM_DENOMINATOR,
) -> AlfworldAdapter:
    """Bind the official catalog and case selection to MemRL execution."""

    alfworld = import_module("memrl.tasks.alfworld")
    backend = alfworld.OfficialALFWorldBackend(config_path)
    selection = load_case_selection(control_manifest)
    available = {case.case_id for case in backend.list_cases()}
    selected = {
        *selection.development_panel,
        *selection.test_cases,
        *(case for batch in selection.discovery_batches for case in batch),
    }
    if not selected <= available:
        raise ValueError("ALFWorld config and selected cases differ")

    def run(
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
    ) -> RolloutBatch:
        result = execute(backend, model_id, case_ids, memory_access, purpose)
        batches = tuple(
            rollout_batch(run, case_ids, memory_entries=result.memory_entries)
            for run in result.all_runs
        )
        if len(batches) > 1:
            return aggregate_evaluation_batches(batches)
        return rollout_batch(result.run, case_ids, trajectories=result.trajectories,
                             metrics=result.metrics, memory_entries=result.memory_entries)

    def run_acquisition(
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        attempt_offset: int,
    ) -> RolloutBatch:
        if execute_attempts is None:
            raise RuntimeError("ALFWorld acquisition attempts executor is not configured")
        result = execute_attempts(
            backend,
            model_id,
            case_ids,
            memory_access,
            "acquisition",
            attempts=1,
            attempt_offset=attempt_offset,
            successful_only=False,
        )
        return rollout_batch(
            result.run,
            case_ids,
            trajectories=result.trajectories,
            metrics=result.metrics,
            memory_entries=result.memory_entries,
        )

    return AlfworldAdapter.from_selection(
        selection,
        execute=run,
        convert_to_sft=alfworld_to_sft_examples,
        apply_memory_carry=apply_memory_carry,
        execute_acquisition=run_acquisition,
        teacher_headroom_denominator=teacher_headroom_denominator,
        student_headroom_denominator=student_headroom_denominator,
    )
