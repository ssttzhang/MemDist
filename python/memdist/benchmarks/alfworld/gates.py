"""Turn ALFWorld report rows into the benchmark-independent gate inputs."""

from __future__ import annotations

from collections.abc import Mapping

from memdist.benchmarks.alfworld.report import ordered_outcomes
from memdist.contracts import CaseOutcomes, GateDecision
from memdist.core.workflow import decide_student, decide_teacher


def _arms(report: Mapping[str, object]) -> dict[str, dict[str, object]]:
    runs = report.get("runs")
    if not isinstance(runs, list) or any(not isinstance(run, dict) for run in runs):
        raise ValueError("ALFWorld report has no Runs")
    arms = {str(run.get("arm_id")): run for run in runs}
    if len(arms) != len(runs):
        raise ValueError("ALFWorld report repeats an Arm")
    return arms


def teacher_decision(
    report: Mapping[str, object],
    *,
    case_ids: tuple[str, ...],
    baseline: CaseOutcomes | None,
) -> tuple[CaseOutcomes, GateDecision]:
    """Evaluate Arm C, reading Arm A only when no baseline was carried in."""

    arms = _arms(report)
    if baseline is None:
        if set(arms) != {"A", "C"}:
            raise ValueError("first ALFWorld teacher look requires Arms A and C")
        baseline = ordered_outcomes(arms["A"], case_ids)
    elif set(arms) != {"C"}:
        raise ValueError("a teacher look with a fixed baseline runs only Arm C")
    memory = ordered_outcomes(arms["C"], case_ids)
    return baseline, decide_teacher(baseline, memory)


def student_decision(
    report: Mapping[str, object],
    *,
    case_ids: tuple[str, ...],
    baseline: CaseOutcomes,
) -> tuple[CaseOutcomes, GateDecision]:
    """Evaluate one no-Memory student lane against the fixed teacher baseline."""

    arms = _arms(report)
    if set(arms) != {"A"}:
        raise ValueError("ALFWorld student report must contain exactly Arm A")
    candidate = ordered_outcomes(arms["A"], case_ids)
    return candidate, decide_student(baseline, candidate)
