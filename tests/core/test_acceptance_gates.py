"""The shared integer-headroom acceptance gates."""

from __future__ import annotations

import math

import pytest

from memdist.contracts import CaseOutcomes
from memdist.core.acceptance import (
    STUDENT_HEADROOM_DENOMINATOR,
    TEACHER_HEADROOM_DENOMINATOR,
    HeadroomGate,
    required_net_success_gain,
    student_gate,
    teacher_gate,
)


def _panels(*, cases: int, both_success: int, base_only: int, candidate_only: int):
    both_fail = cases - both_success - base_only - candidate_only
    assert both_fail >= 0
    base_flags = [True] * both_success + [True] * base_only
    base_flags += [False] * candidate_only + [False] * both_fail
    candidate_flags = [True] * both_success + [False] * base_only
    candidate_flags += [True] * candidate_only + [False] * both_fail
    case_ids = tuple(f"panel:{index:04d}" for index in range(cases))
    return (
        CaseOutcomes(case_ids=case_ids, passed=tuple(base_flags)),
        CaseOutcomes(case_ids=case_ids, passed=tuple(candidate_flags)),
    )


@pytest.mark.parametrize(
    ("both_success", "base_only", "candidate_only", "accepted"),
    [
        (126, 0, 0, False),
        (126, 0, 1, True),
        (120, 2, 2, False),
        (120, 2, 3, True),
    ],
)
def test_student_gate_covers_stalls_losses_and_net_improvements(
    both_success: int,
    base_only: int,
    candidate_only: int,
    accepted: bool,
) -> None:
    gate = student_gate()
    assert gate.denominator == STUDENT_HEADROOM_DENOMINATOR == 20
    base, candidate = _panels(
        cases=140,
        both_success=both_success,
        base_only=base_only,
        candidate_only=candidate_only,
    )
    decision = gate.evaluate(base, candidate)
    assert decision.tally.base_successes == both_success + base_only
    assert decision.tally.candidate_successes == both_success + candidate_only
    assert decision.observed_net_success_gain == candidate_only - base_only
    assert decision.accepted is accepted


def test_teacher_gate_accepts_exactly_at_its_integer_threshold() -> None:
    gate = teacher_gate()
    assert gate.denominator == TEACHER_HEADROOM_DENOMINATOR == 10
    base, below = _panels(cases=140, both_success=120, base_only=0, candidate_only=1)
    _, at_threshold = _panels(cases=140, both_success=120, base_only=0, candidate_only=2)
    rejected = gate.evaluate(base, below)
    accepted = gate.evaluate(base, at_threshold)
    assert rejected.required_net_success_gain == 2
    assert rejected.accepted is False
    assert accepted.observed_net_success_gain == accepted.required_net_success_gain == 2
    assert accepted.accepted is True


def test_threshold_is_an_exact_integer_ceiling() -> None:
    for denominator in (TEACHER_HEADROOM_DENOMINATOR, STUDENT_HEADROOM_DENOMINATOR):
        for failures in range(0, 141):
            assert required_net_success_gain(
                parent_failures=failures, denominator=denominator
            ) == math.ceil(failures / denominator)


def test_threshold_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="invalid integer headroom"):
        required_net_success_gain(parent_failures=-1, denominator=20)
    with pytest.raises(ValueError, match="invalid integer headroom"):
        required_net_success_gain(parent_failures=1, denominator=0)


def test_saturated_panel_is_not_accepted() -> None:
    base, candidate = _panels(cases=140, both_success=140, base_only=0, candidate_only=0)
    decision = student_gate().evaluate(base, candidate)
    assert decision.accepted is False
    assert decision.required_net_success_gain == 0


def test_one_remaining_failure_still_demands_a_real_win() -> None:
    base, candidate = _panels(cases=140, both_success=139, base_only=0, candidate_only=0)
    stalled = student_gate().evaluate(base, candidate)
    assert stalled.required_net_success_gain == 1
    assert stalled.accepted is False

    base, candidate = _panels(cases=140, both_success=139, base_only=0, candidate_only=1)
    won = student_gate().evaluate(base, candidate)
    assert won.observed_net_success_gain == 1
    assert won.accepted is True


def test_gate_denominator_must_be_positive() -> None:
    with pytest.raises(ValueError):
        HeadroomGate(denominator=0)


def test_the_same_gate_accepts_a_128_case_environment_panel() -> None:
    base, candidate = _panels(cases=128, both_success=100, base_only=0, candidate_only=2)
    decision = student_gate().evaluate(base, candidate)
    assert decision.required_net_success_gain == 2
    assert decision.accepted is True
