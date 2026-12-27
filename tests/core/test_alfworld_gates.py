from __future__ import annotations

import pytest

from memdist.benchmarks.alfworld.gates import student_decision, teacher_decision
from memdist.contracts import CaseOutcomes


def _run(arm: str, case_ids: tuple[str, ...], passed: tuple[bool, ...]) -> dict[str, object]:
    return {
        "arm_id": arm,
        "episode_results": [
            {
                "outcome": {
                    "per_case_results": [
                        {"case_id": case_id, "status": "pass" if success else "fail"}
                    ]
                }
            }
            for case_id, success in zip(case_ids, passed, strict=True)
        ],
    }


@pytest.mark.parametrize("cases", [140, 128])
def test_teacher_report_projects_to_the_shared_headroom_gate(cases: int) -> None:
    case_ids = tuple(f"case:{index}" for index in range(cases))
    base_flags = (True,) * (cases - 20) + (False,) * 20
    memory_flags = (True,) * (cases - 20) + (True,) * 2 + (False,) * 18
    report = {"runs": [_run("A", case_ids, base_flags), _run("C", case_ids, memory_flags)]}

    baseline, decision = teacher_decision(report, case_ids=case_ids, baseline=None)

    assert baseline.passed == base_flags
    assert decision.accepted is True
    assert decision.observed_net_success_gain == 2
    assert decision.required_net_success_gain == 2


def test_later_teacher_report_uses_the_carried_arm_a() -> None:
    case_ids = tuple(f"case:{index}" for index in range(140))
    baseline = CaseOutcomes(
        case_ids=case_ids,
        passed=(True,) * 120 + (False,) * 20,
    )
    report = {"runs": [_run("C", case_ids, (True,) * 122 + (False,) * 18)]}

    observed_base, decision = teacher_decision(
        report,
        case_ids=case_ids,
        baseline=baseline,
    )

    assert observed_base is baseline
    assert decision.accepted is True
    assert decision.tally.base_successes == 120


@pytest.mark.parametrize("cases", [140, 128])
def test_student_report_uses_the_same_fixed_baseline(cases: int) -> None:
    case_ids = tuple(f"case:{index}" for index in range(cases))
    baseline = CaseOutcomes(
        case_ids=case_ids,
        passed=(True,) * (cases - 20) + (False,) * 20,
    )
    report = {"runs": [_run("A", case_ids, (True,) * (cases - 20) + (True,) + (False,) * 19)]}

    candidate, decision = student_decision(
        report,
        case_ids=case_ids,
        baseline=baseline,
    )

    assert candidate.successes == baseline.successes + 1
    assert decision.accepted is True
    assert decision.required_net_success_gain == 1
