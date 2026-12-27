from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from memdist.contracts import (
    CaseOutcomes,
    MemoryCarry,
    RolloutBatch,
    SFTExample,
    SFTMessage,
    TrainingCheckpoint,
)
from memdist.core import STUDENT_CHECK_EPOCHS
from memdist.core.campaign import execute_campaign, run_campaign, run_outer
from memdist.core.outer_loop import CampaignStop, OuterState, initial_state
from memdist.core.workflow import Acquisition


@dataclass
class Adapter:
    panel_size: int = 140
    memory_entries: int = 0
    teacher_look: int = 0
    student_accept_epoch: int | None = 7
    calls: list[tuple[str, str]] = field(default_factory=list)
    carries: list[MemoryCarry] = field(default_factory=list)
    suite_id: str = "fake"
    teacher_headroom_denominator: int = 10
    student_headroom_denominator: int = 20
    memory_prune_fraction: float = 0.2

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        return tuple(f"train:{data_index}:{index}" for index in range(512))

    def development_cases(self) -> tuple[str, ...]:
        return tuple(f"valid:{index}" for index in range(self.panel_size))

    def test_cases(self) -> tuple[str, ...]:
        return tuple(f"test:{index}" for index in range(3))

    def rollout(self, *, model_id, case_ids, memory_access, purpose):
        case_ids = tuple(case_ids)
        self.calls.append((memory_access, purpose))
        if purpose == "discovery":
            self.memory_entries += len(case_ids)
            successes = len(case_ids)
        elif purpose == "acquisition":
            successes = len(case_ids)
        elif purpose == "teacher" and memory_access == "none":
            successes = self.panel_size - 20
        elif purpose == "teacher":
            self.teacher_look += 1
            successes = self.panel_size - 20 + (2 if self.teacher_look == 4 else 0)
        elif purpose == "student":
            epoch = int(model_id.rsplit("@", 1)[1])
            gains = self.student_accept_epoch is not None and epoch >= self.student_accept_epoch
            successes = self.panel_size - 20 + (1 if gains else 0)
        elif purpose == "test":
            successes = len(case_ids)
        else:  # pragma: no cover
            raise AssertionError((memory_access, purpose))
        return RolloutBatch(
            outcomes=CaseOutcomes(
                case_ids=case_ids,
                passed=(True,) * successes + (False,) * (len(case_ids) - successes),
            ),
            trajectories=tuple(case_ids),
            memory_entries=self.memory_entries,
        )

    def to_sft_examples(self, trajectories):
        return tuple(
            SFTExample(
                context=(SFTMessage(role="user", content=str(item)),),
                target="answer",
            )
            for item in trajectories
        )

    def carry_memory(self, carry: MemoryCarry) -> None:
        self.carries.append(carry)
        self.memory_entries = carry.retained_entries


@dataclass
class Trainer:
    events: list[tuple[str, int]] | None = None

    def train(self, *, base_model_id, examples, checkpoint_epochs):
        assert len(examples) == 512
        for epoch in checkpoint_epochs:
            if self.events is not None:
                self.events.append(("train", epoch))
            yield TrainingCheckpoint(epoch=epoch, model_id=f"{base_model_id}@{epoch}")


@pytest.mark.parametrize("panel_size", [140, 128])
def test_complete_outer_accepts_at_student_epoch_seven(panel_size: int) -> None:
    state = initial_state(base_model_id="base")
    adapter = Adapter(panel_size=panel_size)
    execution = run_outer(state, adapter=adapter, trainer=Trainer())
    assert len(execution.discovery) == 8
    assert len(execution.teacher) == 4
    assert len(execution.student) == 2
    assert execution.result.outcome == "STUDENT_ACCEPTED"
    assert execution.result.promoted_model_id == "base@7"
    assert isinstance(execution.next_state, OuterState)
    assert execution.next_state.discovery_data_index == 1
    assert execution.next_state.model_id == "base@7"
    assert execution.next_state.memory_entries == 3277
    assert execution.next_state.control_outcomes == execution.result.control_outcomes
    assert adapter.carries == [
        MemoryCarry(
            source_entries=4096,
            retained_entries=3277,
            prune_fraction=0.2,
            reset_utilities=True,
            reset_visit_counts=True,
            reset_retrieval_state=True,
        )
    ]


def test_outer_can_inject_acquisition_without_changing_the_default_adapter_port() -> None:
    adapter = Adapter()
    calls: list[tuple[str, int]] = []

    def target2(adapter, *, model_id: str, data_index: int) -> Acquisition:
        calls.append((model_id, data_index))
        examples = adapter.to_sft_examples(adapter.discovery_cases(data_index))
        return Acquisition(
            examples=examples,
            receipt={"strategy": "target2", "selected_trajectories": 512},
        )

    execution = run_outer(
        initial_state(base_model_id="base"),
        adapter=adapter,
        trainer=Trainer(),
        acquisition_strategy=target2,
    )

    assert calls == [("base", 0)]
    assert execution.acquisition is not None
    assert execution.acquisition.rollout is None
    assert execution.acquisition.receipt == {
        "strategy": "target2",
        "selected_trajectories": 512,
    }
    assert ("read_only", "acquisition") not in adapter.calls


def test_empty_success_acquisition_skips_training_and_advances_the_outer() -> None:
    adapter = Adapter()

    class TrainerMustNotRun:
        called = False

        def train(self, *, base_model_id, examples, checkpoint_epochs):
            self.called = True
            return iter(())

    trainer = TrainerMustNotRun()

    def no_successes(adapter, *, model_id: str, data_index: int) -> Acquisition:
        return Acquisition(
            examples=(),
            receipt={
                "strategy": "target2",
                "success_only": True,
                "selected_trajectories": 0,
                "failed_at_max_k": len(adapter.discovery_cases(data_index)),
            },
        )

    execution = run_outer(
        initial_state(base_model_id="base"),
        adapter=adapter,
        trainer=trainer,
        acquisition_strategy=no_successes,
    )

    assert trainer.called is False
    assert execution.result.outcome == "STOP_NO_STUDENT"
    assert execution.result.promoted_model_id == "base"
    assert execution.student == ()
    assert execution.acquisition is not None
    assert execution.acquisition.receipt == {
        "strategy": "target2",
        "success_only": True,
        "selected_trajectories": 0,
        "failed_at_max_k": 512,
    }
    assert isinstance(execution.next_state, OuterState)
    assert execution.next_state.discovery_data_index == 1
    assert execution.next_state.memory_entries == 3277
    assert adapter.carries == [
        MemoryCarry(
            source_entries=4096,
            retained_entries=3277,
            prune_fraction=0.2,
            reset_utilities=True,
            reset_visit_counts=True,
            reset_retrieval_state=True,
        )
    ]


def test_failed_teacher_continues_to_next_data_and_keeps_accepted_baseline() -> None:
    baseline = CaseOutcomes(
        case_ids=tuple(f"valid:{index}" for index in range(140)),
        passed=(True,) * 130 + (False,) * 10,
    )
    state = initial_state(base_model_id="accepted").model_copy(
        update={"outer_iteration": 1, "accepted_updates": 1, "control_outcomes": baseline}
    )
    adapter = Adapter()
    adapter.teacher_look = -100
    execution = run_outer(state, adapter=adapter, trainer=Trainer())
    assert execution.result.outcome == "STOP_NO_TEACHER"
    assert isinstance(execution.next_state, OuterState)
    assert execution.next_state.discovery_data_index == 1
    assert execution.next_state.model_id == "accepted"
    assert execution.next_state.control_outcomes == baseline
    assert execution.acquisition is None


def test_tenth_outer_stops_only_after_finishing_its_data() -> None:
    state = initial_state(base_model_id="base").model_copy(update={"outer_iteration": 9})
    adapter = Adapter()
    adapter.teacher_look = -100
    execution = run_outer(state, adapter=adapter, trainer=Trainer())
    assert isinstance(execution.next_state, CampaignStop)
    assert execution.next_state.outcome == "HORIZON_EXHAUSTED"
    assert execution.next_state.outers_run == 10
    assert adapter.carries == []


def test_four_rejected_students_continue_with_the_model_and_baseline() -> None:
    baseline = CaseOutcomes(
        case_ids=tuple(f"valid:{index}" for index in range(140)),
        passed=(True,) * 120 + (False,) * 20,
    )
    state = initial_state(base_model_id="accepted").model_copy(
        update={"outer_iteration": 1, "accepted_updates": 1, "control_outcomes": baseline}
    )
    adapter = Adapter(student_accept_epoch=None)
    execution = run_outer(state, adapter=adapter, trainer=Trainer())
    assert execution.result.outcome == "STOP_NO_STUDENT"
    assert len(execution.student) == 4
    assert isinstance(execution.next_state, OuterState)
    assert execution.next_state.discovery_data_index == 1
    assert execution.next_state.model_id == "accepted"
    assert execution.next_state.control_outcomes == baseline


def test_next_outer_uses_the_pruned_memory_and_skips_teacher_arm_a() -> None:
    adapter = Adapter()
    first = run_outer(initial_state(base_model_id="base"), adapter=adapter, trainer=Trainer())
    assert isinstance(first.next_state, OuterState)
    first_call_count = len(adapter.calls)

    second = run_outer(first.next_state, adapter=adapter, trainer=Trainer())
    second_calls = adapter.calls[first_call_count:]
    assert second.discovery[0].memory_entries == 3277 + 512
    assert ("none", "teacher") not in second_calls
    assert ("read_only", "teacher") in second_calls


def test_fresh_teacher_a_runs_once_per_outer_not_once_per_teacher_look() -> None:
    adapter = Adapter()
    first = run_outer(
        initial_state(base_model_id="base"),
        adapter=adapter,
        trainer=Trainer(),
        reuse_teacher_baseline=False,
    )
    assert isinstance(first.next_state, OuterState)
    assert adapter.calls.count(("none", "teacher")) == 1

    first_call_count = len(adapter.calls)
    run_outer(
        first.next_state,
        adapter=adapter,
        trainer=Trainer(),
        reuse_teacher_baseline=False,
    )
    second_calls = adapter.calls[first_call_count:]
    assert second_calls.count(("none", "teacher")) == 1
    assert second_calls.count(("read_only", "teacher")) >= 1


@pytest.mark.parametrize(
    ("prune_fraction", "retained"),
    [(0.2, 3277), (0.5, 2048)],
)
def test_adapter_prune_fraction_drives_state_and_memory_carry(
    prune_fraction: float, retained: int
) -> None:
    adapter = Adapter(memory_prune_fraction=prune_fraction)
    execution = run_outer(
        initial_state(base_model_id="base"), adapter=adapter, trainer=Trainer()
    )
    assert isinstance(execution.next_state, OuterState)
    assert execution.next_state.memory_entries == retained
    assert adapter.carries[0].retained_entries == retained
    assert adapter.carries[0].prune_fraction == prune_fraction


def test_student_schedule_is_the_fixed_five_seven_nine_eleven_sequence() -> None:
    checkpoints = Trainer().train(
        base_model_id="base",
        examples=tuple(
            SFTExample(context=(SFTMessage(role="user", content="x"),), target="y")
            for _ in range(512)
        ),
        checkpoint_epochs=STUDENT_CHECK_EPOCHS,
    )
    assert tuple(checkpoint.epoch for checkpoint in checkpoints) == STUDENT_CHECK_EPOCHS


def test_training_and_student_evaluation_are_strictly_interleaved() -> None:
    events: list[tuple[str, int]] = []

    class InterleavedAdapter(Adapter):
        def rollout(self, *, model_id, case_ids, memory_access, purpose):
            if purpose == "student":
                events.append(("student", int(model_id.rsplit("@", 1)[1])))
            return super().rollout(
                model_id=model_id,
                case_ids=case_ids,
                memory_access=memory_access,
                purpose=purpose,
            )

    run_outer(
        initial_state(base_model_id="base"),
        adapter=InterleavedAdapter(),
        trainer=Trainer(events=events),
    )
    assert events == [("train", 5), ("student", 5), ("train", 7), ("student", 7)]


def test_campaign_stops_after_two_consecutive_non_improving_outers() -> None:
    adapter = Adapter()
    adapter.teacher_look = -100
    executions = tuple(
        run_campaign(initial_state(base_model_id="base"), adapter=adapter, trainer=Trainer())
    )
    assert len(executions) == 2
    assert all(execution.result.outcome == "STOP_NO_TEACHER" for execution in executions)
    assert isinstance(executions[-1].next_state, CampaignStop)
    assert executions[-1].next_state.outcome == "NO_IMPROVEMENT"
    assert executions[-1].next_state.outers_run == 2
    assert executions[-1].next_state.consecutive_no_improvement_outers == 2
    assert len(adapter.carries) == 1


def test_no_improvement_stop_tests_the_base_when_no_student_was_accepted() -> None:
    adapter = Adapter()
    adapter.teacher_look = -100
    execution = execute_campaign(
        initial_state(base_model_id="base"),
        adapter=adapter,
        trainer=Trainer(),
    )

    assert execution.stop.outcome == "NO_IMPROVEMENT"
    assert execution.stop.final_model_id == "base"
    assert execution.final_test is not None
    assert execution.final_test.outcomes.case_ids == adapter.test_cases()
    assert adapter.calls[-1] == ("none", "test")


def test_complete_campaign_tests_the_last_accepted_model_after_early_stop() -> None:
    adapter = Adapter()
    seen: list[int] = []
    execution = execute_campaign(
        initial_state(base_model_id="base"),
        adapter=adapter,
        trainer=Trainer(),
        on_outer=lambda outer: seen.append(outer.result.memory_entries),
    )

    assert len(execution.outer_results) == 3
    assert len(seen) == 3
    assert execution.outer_results[0].outcome == "STUDENT_ACCEPTED"
    assert [item.outcome for item in execution.outer_results[1:]] == [
        "STOP_NO_TEACHER",
        "STOP_NO_TEACHER",
    ]
    assert execution.stop.outcome == "NO_IMPROVEMENT"
    assert execution.stop.final_model_id == "base@7"
    assert execution.final_test is not None
    assert execution.final_test.outcomes.case_ids == adapter.test_cases()
    assert adapter.calls[-1] == ("none", "test")
