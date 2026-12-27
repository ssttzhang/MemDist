"""Environment-independent execution steps of one MemDist outer."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from memdist.contracts import (
    BenchmarkAdapter,
    CaseOutcomes,
    GateDecision,
    MemoryAccess,
    RolloutBatch,
    RolloutPurpose,
    SFTExample,
)
from memdist.core.acceptance import (
    STUDENT_HEADROOM_DENOMINATOR,
    TEACHER_HEADROOM_DENOMINATOR,
    HeadroomGate,
    replicated_headroom_decision,
)


class AcceptanceDecision(Protocol):
    """Minimum decision surface consumed by the campaign and its receipt."""

    accepted: bool

    def model_dump(self, *, mode: str = "python") -> dict[str, object]: ...


AcceptanceEvaluator = Callable[
    [CaseOutcomes | RolloutBatch, RolloutBatch, int], AcceptanceDecision
]


@dataclass(frozen=True)
class TeacherLook:
    base: CaseOutcomes
    memory: RolloutBatch
    decision: AcceptanceDecision
    measured_base: RolloutBatch | None


@dataclass(frozen=True)
class Acquisition:
    examples: tuple[SFTExample, ...]
    rollout: RolloutBatch | None = None
    receipt: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class StudentLook:
    base: CaseOutcomes
    candidate: RolloutBatch
    decision: AcceptanceDecision


def decide_teacher(
    base: CaseOutcomes,
    memory: CaseOutcomes,
    *,
    denominator: int = TEACHER_HEADROOM_DENOMINATOR,
) -> GateDecision:
    return HeadroomGate(denominator=denominator).evaluate(base, memory)


def decide_student(
    base: CaseOutcomes,
    candidate: CaseOutcomes,
    *,
    denominator: int = STUDENT_HEADROOM_DENOMINATOR,
) -> GateDecision:
    return HeadroomGate(denominator=denominator).evaluate(base, candidate)


def binary_headroom_acceptance(
    base: CaseOutcomes | RolloutBatch,
    candidate: RolloutBatch,
    denominator: int,
) -> AcceptanceDecision:
    """Adapt the existing binary gate to the rollout-aware callback shape."""

    replicated = replicated_headroom_decision(base, candidate, denominator=denominator)
    if replicated is not None:
        return replicated
    outcomes = base.outcomes if isinstance(base, RolloutBatch) else base
    return HeadroomGate(denominator=denominator).evaluate(outcomes, candidate.outcomes)


def _rollout(
    adapter: BenchmarkAdapter,
    *,
    model_id: str,
    case_ids: Sequence[str],
    memory_access: MemoryAccess,
    purpose: RolloutPurpose,
) -> RolloutBatch:
    batch = adapter.rollout(
        model_id=model_id,
        case_ids=case_ids,
        memory_access=memory_access,
        purpose=purpose,
    )
    if batch.outcomes.case_ids != tuple(case_ids):
        raise ValueError("environment returned outcomes in a different case order")
    return batch


def discover(adapter: BenchmarkAdapter, *, model_id: str, data_index: int) -> RolloutBatch:
    return _rollout(
        adapter,
        model_id=model_id,
        case_ids=adapter.discovery_cases(data_index),
        memory_access="read_write",
        purpose="discovery",
    )


def teacher_look(
    adapter: BenchmarkAdapter,
    *,
    model_id: str,
    baseline: CaseOutcomes | RolloutBatch | None,
    acceptance_evaluator: AcceptanceEvaluator = binary_headroom_acceptance,
) -> TeacherLook:
    cases = adapter.development_cases()
    measured_base = None
    if baseline is None:
        measured_base = _rollout(
            adapter,
            model_id=model_id,
            case_ids=cases,
            memory_access="none",
            purpose="teacher",
        )
        baseline = measured_base
    baseline_outcomes = baseline.outcomes if isinstance(baseline, RolloutBatch) else baseline
    if baseline_outcomes.case_ids != cases:
        raise ValueError("inherited student baseline differs from the development panel")

    memory = _rollout(
        adapter,
        model_id=model_id,
        case_ids=cases,
        memory_access="read_only",
        purpose="teacher",
    )
    return TeacherLook(
        base=baseline_outcomes,
        memory=memory,
        decision=acceptance_evaluator(
            baseline,
            memory,
            adapter.teacher_headroom_denominator,
        ),
        measured_base=(baseline if isinstance(baseline, RolloutBatch) else None),
    )


def acquire(
    adapter: BenchmarkAdapter,
    *,
    model_id: str,
    data_index: int,
) -> Acquisition:
    rollout = _rollout(
        adapter,
        model_id=model_id,
        case_ids=adapter.discovery_cases(data_index),
        memory_access="read_only",
        purpose="acquisition",
    )
    examples = adapter.to_sft_examples(rollout.trajectories)
    return Acquisition(
        examples=examples,
        rollout=rollout,
        receipt={
            "strategy": "pass1",
            "attempts_executed": 1,
            "requested_cases": len(rollout.outcomes.case_ids),
            "rollout_episodes": len(rollout.outcomes.case_ids),
            "coverage_at_max_k": rollout.outcomes.successes,
            "selected_trajectories": len(rollout.trajectories),
            "selected_policy_decisions": len(examples),
        },
    )


def student_look(
    adapter: BenchmarkAdapter,
    *,
    baseline: CaseOutcomes | RolloutBatch,
    candidate_model_id: str,
    acceptance_evaluator: AcceptanceEvaluator = binary_headroom_acceptance,
) -> StudentLook:
    cases = adapter.development_cases()
    baseline_outcomes = baseline.outcomes if isinstance(baseline, RolloutBatch) else baseline
    if baseline_outcomes.case_ids != cases:
        raise ValueError("student baseline differs from the development panel")
    candidate = _rollout(
        adapter,
        model_id=candidate_model_id,
        case_ids=cases,
        memory_access="none",
        purpose="student",
    )
    return StudentLook(
        base=baseline_outcomes,
        candidate=candidate,
        decision=acceptance_evaluator(
            baseline,
            candidate,
            adapter.student_headroom_denominator,
        ),
    )


def final_test(adapter: BenchmarkAdapter, *, model_id: str) -> RolloutBatch:
    """Evaluate one model on the held-out split after the campaign terminates."""

    return _rollout(
        adapter,
        model_id=model_id,
        case_ids=adapter.test_cases(),
        memory_access="none",
        purpose="test",
    )


def final_test_if_updated(
    adapter: BenchmarkAdapter,
    *,
    initial_model_id: str,
    final_model_id: str,
) -> RolloutBatch | None:
    """Evaluate the held-out split once, and only after a model update."""

    if final_model_id == initial_model_id:
        return None
    return final_test(adapter, model_id=final_model_id)
