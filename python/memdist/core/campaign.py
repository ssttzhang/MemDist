"""Run one complete outer iteration through the environment and trainer ports."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol

from memdist.contracts import BenchmarkAdapter, MemoryCarry, ModelTrainer, RolloutBatch
from memdist.core import (
    FIRST_TEACHER_AUDIT_EPOCH,
    MAX_DISCOVERY_EPOCHS,
    STUDENT_CHECK_EPOCHS,
)
from memdist.core.memory_carry import project_for_next_outer
from memdist.core.outer_loop import CampaignStop, OuterResult, OuterState, advance
from memdist.core.workflow import (
    AcceptanceEvaluator,
    Acquisition,
    StudentLook,
    TeacherLook,
    acquire,
    binary_headroom_acceptance,
    discover,
    final_test,
    final_test_if_updated,
)
from memdist.core.workflow import student_look as evaluate_student
from memdist.core.workflow import teacher_look as evaluate_teacher


class AcquisitionStrategy(Protocol):
    """Produce one outer's SFT data without changing the default core policy."""

    def __call__(
        self,
        adapter: BenchmarkAdapter,
        *,
        model_id: str,
        data_index: int,
    ) -> Acquisition: ...


@dataclass(frozen=True)
class OuterExecution:
    discovery: tuple[RolloutBatch, ...]
    teacher: tuple[TeacherLook, ...]
    acquisition: Acquisition | None
    student: tuple[StudentLook, ...]
    result: OuterResult
    next_state: OuterState | CampaignStop


@dataclass(frozen=True)
class CampaignExecution:
    """Completed campaign result without retaining rollout trajectories."""

    outer_results: tuple[OuterResult, ...]
    stop: CampaignStop
    final_test: RolloutBatch | None


def _advance(
    state: OuterState,
    result: OuterResult,
    adapter: BenchmarkAdapter,
) -> OuterState | CampaignStop:
    prune_fraction = adapter.memory_prune_fraction
    next_state = advance(state, result, prune_fraction=prune_fraction)
    if isinstance(next_state, OuterState):
        projection = project_for_next_outer(
            result.memory_entries, prune_fraction=prune_fraction
        )
        adapter.carry_memory(
            MemoryCarry(
                source_entries=projection.source_entries,
                retained_entries=projection.retained_entries,
                prune_fraction=projection.prune_fraction,
                reset_utilities=projection.utility_policy == "reset",
                reset_visit_counts=projection.reset_visit_counts,
                reset_retrieval_state=projection.reset_retrieval_state,
            )
        )
    return next_state


def run_outer(
    state: OuterState,
    *,
    adapter: BenchmarkAdapter,
    trainer: ModelTrainer,
    reuse_teacher_baseline: bool = True,
    acquisition_strategy: AcquisitionStrategy = acquire,
    acceptance_evaluator: AcceptanceEvaluator = binary_headroom_acceptance,
) -> OuterExecution:
    """Execute the fixed discovery→teacher→SFT→student flow for one data batch."""

    discovery_runs: list[RolloutBatch] = []
    teacher_looks: list[TeacherLook] = []
    fixed_base = state.control_outcomes if reuse_teacher_baseline else None
    certified_teacher: TeacherLook | None = None
    memory_entries = state.memory_entries

    for epoch in range(1, MAX_DISCOVERY_EPOCHS + 1):
        discovery_run = discover(
            adapter,
            model_id=state.model_id,
            data_index=state.discovery_data_index,
        )
        if discovery_run.memory_entries is None:
            raise ValueError("discovery rollout did not report the resulting Memory size")
        memory_entries = discovery_run.memory_entries
        discovery_runs.append(discovery_run)

        if epoch < FIRST_TEACHER_AUDIT_EPOCH:
            continue
        look = evaluate_teacher(
            adapter,
            model_id=state.model_id,
            baseline=fixed_base,
            acceptance_evaluator=acceptance_evaluator,
        )
        fixed_base = look.measured_base or look.base
        teacher_looks.append(look)
        if look.decision.accepted:
            certified_teacher = look
            break

    if certified_teacher is None:
        result = OuterResult(
            outcome="STOP_NO_TEACHER",
            promoted_model_id=state.model_id,
            memory_entries=memory_entries,
        )
        return OuterExecution(
            discovery=tuple(discovery_runs),
            teacher=tuple(teacher_looks),
            acquisition=None,
            student=(),
            result=result,
            next_state=_advance(state, result, adapter),
        )

    training_data = acquisition_strategy(
        adapter,
        model_id=state.model_id,
        data_index=state.discovery_data_index,
    )
    if not training_data.examples:
        result = OuterResult(
            outcome="STOP_NO_STUDENT",
            promoted_model_id=state.model_id,
            memory_entries=memory_entries,
        )
        return OuterExecution(
            discovery=tuple(discovery_runs),
            teacher=tuple(teacher_looks),
            acquisition=training_data,
            student=(),
            result=result,
            next_state=_advance(state, result, adapter),
        )
    student_looks: list[StudentLook] = []
    checkpoints = iter(
        trainer.train(
            base_model_id=state.model_id,
            examples=training_data.examples,
            checkpoint_epochs=STUDENT_CHECK_EPOCHS,
        )
    )
    accepted_student: StudentLook | None = None
    accepted_model: str | None = None
    for expected_epoch in STUDENT_CHECK_EPOCHS:
        try:
            checkpoint = next(checkpoints)
        except StopIteration as error:
            raise ValueError("trainer stopped before the final student checkpoint") from error
        if checkpoint.epoch != expected_epoch:
            raise ValueError("trainer returned a checkpoint outside the fixed student schedule")
        look = evaluate_student(
            adapter,
            baseline=certified_teacher.measured_base or certified_teacher.base,
            candidate_model_id=checkpoint.model_id,
            acceptance_evaluator=acceptance_evaluator,
        )
        student_looks.append(look)
        if look.decision.accepted:
            accepted_student = look
            accepted_model = checkpoint.model_id
            break

    if accepted_student is None:
        result = OuterResult(
            outcome="STOP_NO_STUDENT",
            promoted_model_id=state.model_id,
            memory_entries=memory_entries,
        )
    else:
        assert accepted_model is not None
        result = OuterResult(
            outcome="STUDENT_ACCEPTED",
            promoted_model_id=accepted_model,
            memory_entries=memory_entries,
            control_outcomes=accepted_student.candidate.outcomes,
        )
    return OuterExecution(
        discovery=tuple(discovery_runs),
        teacher=tuple(teacher_looks),
        acquisition=training_data,
        student=tuple(student_looks),
        result=result,
        next_state=_advance(state, result, adapter),
    )


def run_campaign(
    state: OuterState,
    *,
    adapter: BenchmarkAdapter,
    trainer: ModelTrainer,
    reuse_teacher_baseline: bool = True,
    acquisition_strategy: AcquisitionStrategy = acquire,
    acceptance_evaluator: AcceptanceEvaluator = binary_headroom_acceptance,
) -> Iterator[OuterExecution]:
    """Run until the horizon or two consecutive non-improving outers stop it."""

    while True:
        execution = run_outer(
            state,
            adapter=adapter,
            trainer=trainer,
            reuse_teacher_baseline=reuse_teacher_baseline,
            acquisition_strategy=acquisition_strategy,
            acceptance_evaluator=acceptance_evaluator,
        )
        yield execution
        if isinstance(execution.next_state, CampaignStop):
            return
        state = execution.next_state


def execute_campaign(
    state: OuterState,
    *,
    adapter: BenchmarkAdapter,
    trainer: ModelTrainer,
    on_outer: Callable[[OuterExecution], None] | None = None,
    reuse_teacher_baseline: bool = True,
    acquisition_strategy: AcquisitionStrategy = acquire,
    acceptance_evaluator: AcceptanceEvaluator = binary_headroom_acceptance,
) -> CampaignExecution:
    """Run all outers and perform the one final held-out evaluation."""

    initial_model_id = state.model_id
    results: list[OuterResult] = []
    stop: CampaignStop | None = None
    for execution in run_campaign(
        state,
        adapter=adapter,
        trainer=trainer,
        reuse_teacher_baseline=reuse_teacher_baseline,
        acquisition_strategy=acquisition_strategy,
        acceptance_evaluator=acceptance_evaluator,
    ):
        if on_outer is not None:
            on_outer(execution)
        results.append(execution.result)
        if isinstance(execution.next_state, CampaignStop):
            stop = execution.next_state
    assert stop is not None
    terminal_test = (
        final_test(adapter, model_id=stop.final_model_id)
        if stop.outcome == "NO_IMPROVEMENT"
        else final_test_if_updated(
            adapter,
            initial_model_id=initial_model_id,
            final_model_id=stop.final_model_id,
        )
    )
    return CampaignExecution(
        outer_results=tuple(results),
        stop=stop,
        final_test=terminal_test,
    )
