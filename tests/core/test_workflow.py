from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from memdist.contracts import (
    CaseOutcomes,
    ModelTrainer,
    RolloutBatch,
    SFTExample,
    SFTMessage,
    TrainingCheckpoint,
)
from memdist.core import STUDENT_CHECK_EPOCHS
from memdist.core.workflow import (
    acquire,
    discover,
    final_test_if_updated,
    student_look,
    teacher_look,
)


@dataclass
class RecordingAdapter:
    panel_size: int
    calls: list[tuple[str, str, str, tuple[str, ...]]] = field(default_factory=list)
    suite_id: str = "fake"
    teacher_headroom_denominator: int = 10
    student_headroom_denominator: int = 20

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        return tuple(f"train:{data_index}:{index}" for index in range(4))

    def development_cases(self) -> tuple[str, ...]:
        return tuple(f"valid:{index}" for index in range(self.panel_size))

    def test_cases(self) -> tuple[str, ...]:
        return tuple(f"test:{index}" for index in range(4))

    def rollout(self, *, model_id, case_ids, memory_access, purpose):
        case_ids = tuple(case_ids)
        self.calls.append((model_id, memory_access, purpose, case_ids))
        if len(case_ids) == self.panel_size:
            failures = 20 if self.panel_size == 140 else 16
            successes = self.panel_size - failures
            if memory_access == "read_only" or model_id == "candidate":
                successes += 2
        else:
            successes = len(case_ids)
        return RolloutBatch(
            outcomes=CaseOutcomes(
                case_ids=case_ids,
                passed=(True,) * successes + (False,) * (len(case_ids) - successes),
            ),
            trajectories=tuple(f"trajectory:{case_id}" for case_id in case_ids),
            metrics={"task_score": -1.0},
        )

    def to_sft_examples(self, trajectories):
        return tuple(
            SFTExample(
                context=(SFTMessage(role="user", content=str(item)),),
                target="Thought: useful\nAction: act",
            )
            for item in trajectories
        )

    def carry_memory(self, carry):
        raise AssertionError("workflow steps do not cross an outer boundary")


def test_discovery_uses_the_selected_batch_with_mutable_memory() -> None:
    adapter = RecordingAdapter(panel_size=140)
    result = discover(adapter, model_id="base", data_index=3)
    assert result.outcomes.case_ids == adapter.discovery_cases(3)
    assert adapter.calls == [("base", "read_write", "discovery", result.outcomes.case_ids)]


@pytest.mark.parametrize("panel_size", [140, 128])
def test_teacher_uses_the_same_binary_headroom_for_both_benchmarks(panel_size: int) -> None:
    adapter = RecordingAdapter(panel_size=panel_size)
    result = teacher_look(adapter, model_id="base", baseline=None)
    assert result.decision.accepted is True
    assert result.decision.required_net_success_gain == 2
    assert [(call[1], call[2]) for call in adapter.calls] == [
        ("none", "teacher"),
        ("read_only", "teacher"),
    ]


def test_teacher_uses_the_adapter_denominator() -> None:
    adapter = RecordingAdapter(panel_size=128, teacher_headroom_denominator=20)
    result = teacher_look(adapter, model_id="base", baseline=None)
    assert result.decision.required_net_success_gain == 1


def test_inherited_student_baseline_skips_the_next_teacher_arm_a() -> None:
    adapter = RecordingAdapter(panel_size=140)
    baseline = CaseOutcomes(
        case_ids=adapter.development_cases(),
        passed=(True,) * 120 + (False,) * 20,
    )
    result = teacher_look(adapter, model_id="accepted", baseline=baseline)
    assert result.measured_base is None
    assert result.base is baseline
    assert [(call[1], call[2]) for call in adapter.calls] == [("read_only", "teacher")]


def test_acquisition_is_read_only_and_returns_wrapper_sft_examples() -> None:
    adapter = RecordingAdapter(panel_size=140)
    result = acquire(adapter, model_id="base", data_index=4)
    assert len(result.examples) == 4
    assert result.examples[0].context[0].content == "trajectory:train:4:0"
    assert [(call[1], call[2]) for call in adapter.calls] == [("read_only", "acquisition")]


def test_student_uses_the_teacher_baseline_and_ignores_report_only_score() -> None:
    adapter = RecordingAdapter(panel_size=140)
    baseline = CaseOutcomes(
        case_ids=adapter.development_cases(),
        passed=(True,) * 120 + (False,) * 20,
    )
    result = student_look(adapter, baseline=baseline, candidate_model_id="candidate")
    assert result.decision.accepted is True
    assert result.decision.required_net_success_gain == 1
    assert result.candidate.metrics["task_score"] == -1.0
    assert [(call[1], call[2]) for call in adapter.calls] == [("none", "student")]


def test_student_uses_the_adapter_denominator() -> None:
    adapter = RecordingAdapter(panel_size=128, student_headroom_denominator=25)
    baseline = CaseOutcomes(
        case_ids=adapter.development_cases(),
        passed=(True,) * 107 + (False,) * 21,
    )
    result = student_look(adapter, baseline=baseline, candidate_model_id="candidate")
    assert result.decision.required_net_success_gain == 1


def test_final_test_runs_once_for_an_updated_model() -> None:
    adapter = RecordingAdapter(panel_size=140)
    result = final_test_if_updated(
        adapter,
        initial_model_id="base",
        final_model_id="accepted",
    )
    assert result is not None
    assert result.outcomes.case_ids == adapter.test_cases()
    assert adapter.calls == [("accepted", "none", "test", adapter.test_cases())]


def test_final_test_is_skipped_when_the_campaign_never_updated_the_model() -> None:
    adapter = RecordingAdapter(panel_size=140)
    assert final_test_if_updated(adapter, initial_model_id="base", final_model_id="base") is None
    assert adapter.calls == []


def test_trainer_port_exposes_only_the_registered_student_checkpoints() -> None:
    class Trainer:
        def train(self, *, base_model_id, examples, checkpoint_epochs):
            for epoch in checkpoint_epochs:
                yield TrainingCheckpoint(epoch=epoch, model_id=f"{base_model_id}@{epoch}")

    trainer = Trainer()
    assert isinstance(trainer, ModelTrainer)
    checkpoints = trainer.train(
        base_model_id="base",
        examples=(SFTExample(context=(), target="target"),),
        checkpoint_epochs=STUDENT_CHECK_EPOCHS,
    )
    assert tuple(checkpoint.epoch for checkpoint in checkpoints) == STUDENT_CHECK_EPOCHS
