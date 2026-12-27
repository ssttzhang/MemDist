"""The outer loop, its gates, and the state they carry between iterations."""

from __future__ import annotations

import pytest

from memdist.contracts.acceptance import CaseOutcomes
from memdist.core import MAX_DISCOVERY_EPOCHS, MAX_OUTERS, STUDENT_CHECK_EPOCHS
from memdist.core.baseline_reuse import (
    paired_baseline,
    plan_teacher_arms,
)
from memdist.core.gates import (
    TEACHER_LOOK_EPOCHS,
    GateOutcome,
    run_student_gate,
    run_teacher_gate,
)
from memdist.core.memory_carry import (
    PRUNE_FRACTION,
    MemoryProjection,
    project_for_next_outer,
    project_for_teacher_look,
    pruned_entry_count,
    retained_entry_count,
)
from memdist.core.outer_loop import (
    CampaignStop,
    OuterResult,
    OuterState,
    advance,
    carries_memory_forward,
    consumes_data_batch,
    initial_state,
)

MODEL_A = "a" * 64
MODEL_B = "b" * 64
MODEL_C = "c" * 64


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


# --------------------------------------------------------------------------- #
# Memory carry
# --------------------------------------------------------------------------- #


def test_pruning_uses_a_floor_so_a_small_bank_keeps_its_entries() -> None:
    assert PRUNE_FRACTION == 0.2
    assert pruned_entry_count(0) == 0
    assert pruned_entry_count(4) == 0
    assert pruned_entry_count(5) == 1
    assert pruned_entry_count(16_973) == 3394
    assert retained_entry_count(16_973) == 13_579
    assert retained_entry_count(16_973, prune_fraction=0.5) == 8487


def test_pruning_rejects_impossible_input() -> None:
    with pytest.raises(ValueError, match="negative number of entries"):
        pruned_entry_count(-1)
    for fraction in (0.0, 1.0):
        with pytest.raises(ValueError, match="strictly between zero and one"):
            pruned_entry_count(10, prune_fraction=fraction)


def test_a_teacher_look_preserves_the_utilities_it_is_measuring() -> None:
    projection = project_for_teacher_look(16_973)
    assert projection.utility_policy == "preserve"
    assert projection.reset_visit_counts is False
    assert projection.reset_retrieval_state is False
    assert projection.pruned_entries == 0
    assert projection.retained_entries == 16_973


def test_an_outer_boundary_resets_value_estimates_for_the_next_model() -> None:
    projection = project_for_next_outer(16_973, prune_fraction=0.5)
    assert projection.utility_policy == "reset"
    assert projection.reset_visit_counts is True
    assert projection.reset_retrieval_state is True
    assert projection.retained_entries == 8487


def test_value_policy_cannot_contradict_the_purpose_of_a_projection() -> None:
    """Mixing the two projections is the mistake worth failing loudly on."""

    with pytest.raises(ValueError, match="measures the model that earned its utilities"):
        MemoryProjection(
            purpose="teacher_look",
            source_entries=100,
            pruned_entries=0,
            retained_entries=100,
            utility_policy="reset",
            reset_visit_counts=True,
            reset_retrieval_state=True,
        )
    with pytest.raises(ValueError, match="hands the bank to a different model"):
        MemoryProjection(
            purpose="outer_boundary",
            source_entries=100,
            pruned_entries=50,
            retained_entries=50,
            prune_fraction=0.5,
            utility_policy="preserve",
            reset_visit_counts=True,
            reset_retrieval_state=True,
        )


def test_projection_arithmetic_must_account_for_the_whole_bank() -> None:
    with pytest.raises(ValueError, match="disagrees with the projection purpose"):
        MemoryProjection(
            purpose="outer_boundary",
            source_entries=100,
            pruned_entries=25,
            retained_entries=75,
            utility_policy="reset",
            reset_visit_counts=True,
            reset_retrieval_state=True,
        )


# --------------------------------------------------------------------------- #
# Gates
# --------------------------------------------------------------------------- #


def test_teacher_looks_span_the_audit_window() -> None:
    assert TEACHER_LOOK_EPOCHS == (5, 6, 7, 8)
    assert TEACHER_LOOK_EPOCHS[-1] == MAX_DISCOVERY_EPOCHS


def test_teacher_gate_runs_all_looks_until_the_first_threshold_gain() -> None:
    """Four looks, the first three failing, the fourth passing at threshold."""

    arms = {
        epoch: _panels(
            cases=140,
            both_success=120,
            base_only=0,
            candidate_only=2 if epoch == 8 else 1,
        )
        for epoch in TEACHER_LOOK_EPOCHS
    }

    outcome = run_teacher_gate(arms)
    assert outcome.accepted is True
    assert outcome.accepted_at_epoch == 8
    assert outcome.looks_used == 4
    assert [look.epoch for look in outcome.looks] == [5, 6, 7, 8]
    assert [look.accepted for look in outcome.looks] == [False, False, False, True]
    assert outcome.looks[-1].terminal is True

    assert [look.decision.observed_net_success_gain for look in outcome.looks] == [1, 1, 1, 2]


def test_student_gate_stops_after_the_first_improving_checkpoint() -> None:
    """Three checks: rejected at 5, rejected at 7, accepted at 9."""

    arms = {
        epoch: _panels(
            cases=140,
            both_success=126,
            base_only=0,
            candidate_only=1 if epoch == 9 else 0,
        )
        for epoch in STUDENT_CHECK_EPOCHS
    }

    outcome = run_student_gate(arms)
    assert outcome.accepted_at_epoch == 9
    assert outcome.looks_used == 3
    assert [look.accepted for look in outcome.looks] == [False, False, True]


def test_a_gate_stops_at_its_first_acceptance() -> None:
    arms = {
        epoch: _panels(cases=140, both_success=120, base_only=0, candidate_only=5)
        for epoch in STUDENT_CHECK_EPOCHS
    }
    outcome = run_student_gate(arms)
    assert outcome.looks_used == 1
    assert outcome.accepted_at_epoch == STUDENT_CHECK_EPOCHS[0]


def test_a_gate_that_never_accepts_uses_every_registered_look() -> None:
    arms = {
        epoch: _panels(cases=140, both_success=126, base_only=0, candidate_only=0)
        for epoch in STUDENT_CHECK_EPOCHS
    }
    outcome = run_student_gate(arms)
    assert outcome.accepted is False
    assert outcome.looks_used == len(STUDENT_CHECK_EPOCHS)
    assert outcome.looks[-1].terminal is True


def test_a_gate_refuses_to_run_without_measurements_for_a_registered_epoch() -> None:
    with pytest.raises(ValueError, match="no measured arms for pre-registered epoch"):
        run_student_gate(
            {
                STUDENT_CHECK_EPOCHS[0]: _panels(
                    cases=10, both_success=1, base_only=0, candidate_only=0
                )
            }
        )


def test_gate_schedule_cannot_be_overridden_by_the_caller() -> None:
    arms = {
        epoch: _panels(cases=10, both_success=8, base_only=0, candidate_only=1)
        for epoch in STUDENT_CHECK_EPOCHS
    }
    with pytest.raises(TypeError):
        run_student_gate(arms, epochs=(5,))  # type: ignore[call-arg]


def test_gate_outcome_rejects_a_look_after_an_acceptance() -> None:
    arms = {
        epoch: _panels(cases=140, both_success=120, base_only=0, candidate_only=5)
        for epoch in STUDENT_CHECK_EPOCHS
    }
    accepted = run_student_gate(arms)
    stalled = run_student_gate(
        {
            epoch: _panels(cases=140, both_success=126, base_only=0, candidate_only=0)
            for epoch in STUDENT_CHECK_EPOCHS
        }
    )
    with pytest.raises(ValueError, match="no look may follow an acceptance"):
        GateOutcome(
            looks=accepted.looks + stalled.looks,
            accepted_at_epoch=accepted.accepted_at_epoch,
        )


# --------------------------------------------------------------------------- #
# Baseline reuse
# --------------------------------------------------------------------------- #


def _baseline(cases: int = 140, successes: int = 130) -> CaseOutcomes:
    case_ids = tuple(f"panel:{index:04d}" for index in range(cases))
    passed = tuple(index < successes for index in range(cases))
    return CaseOutcomes(case_ids=case_ids, passed=passed)


def test_the_first_outer_has_to_measure_both_arms() -> None:
    plan = plan_teacher_arms(None)
    assert plan.baseline_source == "measure_both_arms"
    assert plan.run_arm_a is True


def test_an_accepted_student_lets_the_next_look_skip_arm_a() -> None:
    """Re-measuring one unchanged model gave 130, 128, 127 in one campaign."""

    baseline = _baseline()
    plan = plan_teacher_arms(baseline)
    assert plan.baseline_source == "reuse_accepted_student"
    assert plan.run_arm_a is False
    assert plan.run_arm_c is True
    assert baseline.successes == 130


def test_reuse_refuses_a_baseline_from_a_different_or_reordered_panel() -> None:
    baseline = _baseline(cases=140)
    _, arm_c = _panels(cases=140, both_success=126, base_only=0, candidate_only=4)
    assert paired_baseline(baseline, arm_c) is baseline

    _, smaller = _panels(cases=139, both_success=126, base_only=0, candidate_only=4)
    with pytest.raises(ValueError, match="different or reordered panels"):
        paired_baseline(baseline, smaller)

    reordered = CaseOutcomes(case_ids=tuple(reversed(arm_c.case_ids)), passed=arm_c.passed)
    with pytest.raises(ValueError, match="different or reordered panels"):
        paired_baseline(baseline, reordered)


# --------------------------------------------------------------------------- #
# Outer loop
# --------------------------------------------------------------------------- #


def test_a_campaign_starts_without_memory_or_a_reusable_baseline() -> None:
    state = initial_state(base_model_id=MODEL_A)
    assert state.outer_iteration == 0
    assert state.campaign_max_outers == MAX_OUTERS == 10
    assert state.memory_entries == 0
    assert state.accepted_updates == 0
    assert state.consecutive_no_improvement_outers == 0
    assert state.control_outcomes is None
    assert plan_teacher_arms(None).run_arm_a is True


def test_every_outcome_consumes_its_data_batch_and_carries_its_bank() -> None:
    """Both were checked against the frozen campaign rather than assumed."""

    for outcome in ("STUDENT_ACCEPTED", "STOP_NO_TEACHER", "STOP_NO_STUDENT"):
        assert consumes_data_batch(outcome) is True
        assert carries_memory_forward(outcome) is True


def test_an_accepted_student_advances_the_model_and_publishes_its_baseline() -> None:
    state = initial_state(base_model_id=MODEL_A)
    outcomes = _baseline(successes=130)
    result = OuterResult(
        outcome="STUDENT_ACCEPTED",
        promoted_model_id=MODEL_B,
        memory_entries=1000,
        control_outcomes=outcomes,
    )
    nxt = advance(state, result)
    assert isinstance(nxt, OuterState)
    assert nxt.outer_iteration == 1
    assert nxt.model_id == MODEL_B
    assert nxt.accepted_updates == 1
    assert nxt.consecutive_no_improvement_outers == 0
    assert nxt.discovery_data_index == 1
    assert nxt.memory_entries == 800
    assert nxt.control_outcomes == outcomes


def test_an_uncertified_teacher_keeps_the_model_and_still_grows_the_bank() -> None:
    state = initial_state(base_model_id=MODEL_A)
    nxt = advance(
        state,
        OuterResult(
            outcome="STOP_NO_TEACHER",
            promoted_model_id=MODEL_A,
            memory_entries=16_096,
        ),
    )
    assert isinstance(nxt, OuterState)
    assert nxt.model_id == MODEL_A
    assert nxt.accepted_updates == 0
    assert nxt.consecutive_no_improvement_outers == 1
    assert nxt.discovery_data_index == 1
    assert nxt.memory_entries == 12_877
    # No accepted student, so the next look must measure arm A itself.
    assert nxt.control_outcomes is None


def test_an_outer_that_accepted_nothing_cannot_change_the_model() -> None:
    state = initial_state(base_model_id=MODEL_A)
    for outcome in ("STOP_NO_TEACHER", "STOP_NO_STUDENT"):
        with pytest.raises(ValueError, match="cannot change the model"):
            advance(
                state,
                OuterResult(
                    outcome=outcome,
                    promoted_model_id=MODEL_B,
                    memory_entries=10,
                ),
            )


def test_an_accepted_student_must_differ_from_the_model_it_replaces() -> None:
    state = initial_state(base_model_id=MODEL_A)
    with pytest.raises(ValueError, match="must differ from the model it replaces"):
        advance(
            state,
            OuterResult(
                outcome="STUDENT_ACCEPTED",
                promoted_model_id=MODEL_A,
                memory_entries=10,
                control_outcomes=_baseline(),
            ),
        )


def test_only_an_accepted_student_publishes_control_outcomes() -> None:
    with pytest.raises(ValueError, match="must publish its per-case control outcomes"):
        OuterResult(
            outcome="STUDENT_ACCEPTED",
            promoted_model_id=MODEL_B,
            memory_entries=10,
        )
    with pytest.raises(ValueError, match="only an accepted student publishes"):
        OuterResult(
            outcome="STOP_NO_STUDENT",
            promoted_model_id=MODEL_A,
            memory_entries=10,
            control_outcomes=_baseline(),
        )


def test_the_campaign_stops_when_the_horizon_is_exhausted() -> None:
    state = OuterState(
        outer_iteration=MAX_OUTERS - 1,
        discovery_data_index=9,
        model_id=MODEL_B,
        memory_entries=16_973,
        accepted_updates=5,
    )
    assert state.is_final_outer is True
    stop = advance(
        state,
        OuterResult(
            outcome="STOP_NO_TEACHER",
            promoted_model_id=MODEL_B,
            memory_entries=16_973,
        ),
    )
    assert isinstance(stop, CampaignStop)
    assert stop.outcome == "HORIZON_EXHAUSTED"
    assert stop.outers_run == MAX_OUTERS
    assert stop.accepted_updates == 5
    assert stop.consecutive_no_improvement_outers == 1
    assert stop.final_memory_entries == 16_973


def test_state_refuses_an_iteration_beyond_the_horizon() -> None:
    with pytest.raises(ValueError, match="outside the pre-registered campaign horizon"):
        OuterState(
            outer_iteration=MAX_OUTERS,
            discovery_data_index=0,
            model_id=MODEL_A,
            memory_entries=0,
        )


def test_state_refuses_more_acceptances_than_outers_run() -> None:
    with pytest.raises(ValueError, match="accepted more students than outers run"):
        OuterState(
            outer_iteration=1,
            discovery_data_index=1,
            model_id=MODEL_A,
            memory_entries=0,
            accepted_updates=2,
        )


def test_legacy_state_without_a_streak_field_resumes_from_zero() -> None:
    state = OuterState.model_validate(
        {
            "outer_iteration": 1,
            "campaign_max_outers": MAX_OUTERS,
            "discovery_data_index": 1,
            "model_id": MODEL_A,
            "memory_entries": 100,
            "accepted_updates": 0,
            "control_outcomes": None,
        }
    )
    assert state.consecutive_no_improvement_outers == 0


def test_two_consecutive_non_improving_outers_stop_the_campaign() -> None:
    """Teacher and student misses share one streak after accepted updates."""

    state = OuterState(
        outer_iteration=0,
        discovery_data_index=6,
        model_id=MODEL_A,
        memory_entries=0,
    )
    first_baseline = _baseline(successes=129)
    state = advance(
        state,
        OuterResult(
            outcome="STUDENT_ACCEPTED",
            promoted_model_id=MODEL_B,
            memory_entries=12_000,
            control_outcomes=first_baseline,
        ),
    )
    assert isinstance(state, OuterState)
    assert (state.outer_iteration, state.discovery_data_index) == (1, 7)

    second_baseline = _baseline(successes=130)
    state = advance(
        state,
        OuterResult(
            outcome="STUDENT_ACCEPTED",
            promoted_model_id=MODEL_C,
            memory_entries=14_000,
            control_outcomes=second_baseline,
        ),
    )
    assert isinstance(state, OuterState)
    assert (state.outer_iteration, state.discovery_data_index) == (2, 8)
    assert state.accepted_updates == 2
    assert state.consecutive_no_improvement_outers == 0

    state = advance(
        state,
        OuterResult(
            outcome="STOP_NO_STUDENT",
            promoted_model_id=MODEL_C,
            memory_entries=16_096,
        ),
    )
    assert isinstance(state, OuterState)
    assert (state.outer_iteration, state.discovery_data_index) == (3, 9)
    assert state.model_id == MODEL_C
    assert state.control_outcomes == second_baseline
    assert state.consecutive_no_improvement_outers == 1

    stop = advance(
        state,
        OuterResult(
            outcome="STOP_NO_TEACHER",
            promoted_model_id=MODEL_C,
            memory_entries=16_973,
        ),
    )
    assert isinstance(stop, CampaignStop)
    assert stop.outcome == "NO_IMPROVEMENT"
    assert stop.outers_run == 4
    assert stop.accepted_updates == 2
    assert stop.consecutive_no_improvement_outers == 2
    assert stop.final_model_id == MODEL_C


def test_an_accepted_student_resets_a_one_outer_no_improvement_streak() -> None:
    state = initial_state(base_model_id=MODEL_A)
    state = advance(
        state,
        OuterResult(
            outcome="STOP_NO_TEACHER",
            promoted_model_id=MODEL_A,
            memory_entries=100,
        ),
    )
    assert isinstance(state, OuterState)
    assert state.consecutive_no_improvement_outers == 1

    state = advance(
        state,
        OuterResult(
            outcome="STUDENT_ACCEPTED",
            promoted_model_id=MODEL_B,
            memory_entries=200,
            control_outcomes=_baseline(),
        ),
    )
    assert isinstance(state, OuterState)
    assert state.consecutive_no_improvement_outers == 0
