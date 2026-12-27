from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from memdist.benchmarks.webshop.score_acceptance import paired_task_score_acceptance
from memdist.contracts import (
    CaseOutcomes,
    RolloutBatch,
    SFTExample,
    SFTMessage,
    TrainingCheckpoint,
)
from memdist.core.campaign import run_outer
from memdist.core.outer_loop import initial_state
from memdist.sft.h20_trainer import write_training_examples
from memdist.sft.records import FullTrajectorySFTRecord


def _batch(
    scores: tuple[float, ...],
    passed: tuple[bool, ...],
    *,
    case_ids: tuple[str, ...] | None = None,
) -> RolloutBatch:
    ids = case_ids or tuple(f"webshop:train:{index:06d}" for index in range(len(scores)))
    return RolloutBatch(
        outcomes=CaseOutcomes(case_ids=ids, passed=passed),
        metrics={"task_score": sum(scores) / len(scores), "task_scores": scores},
    )


def test_five_percent_score_headroom_accepts_even_when_binary_success_declines() -> None:
    base = _batch((0.2, 0.2), (True, False))
    candidate = _batch((0.3, 0.3), (False, False))

    decision = paired_task_score_acceptance(base, candidate, denominator=20)

    assert decision.accepted is True
    assert math.isclose(decision.paired_mean_task_score_gain, 0.1)
    assert math.isclose(decision.required_mean_task_score_gain, 0.04)
    assert decision.observed_net_success_gain == -1
    assert decision.binary_success_veto is False


def test_exact_five_percent_score_headroom_boundary_accepts() -> None:
    base = _batch((0.2, 0.2), (False, False))
    candidate = _batch((0.24, 0.24), (True, False))

    decision = paired_task_score_acceptance(base, candidate, denominator=20)

    assert decision.accepted is True
    assert math.isclose(
        decision.paired_mean_task_score_gain,
        decision.required_mean_task_score_gain,
    )


@pytest.mark.parametrize(
    "candidate_scores",
    [(0.2, 0.2), (0.3, 0.1), (0.23, 0.23)],
)
def test_insufficient_score_headroom_rejects_even_when_binary_success_improves(
    candidate_scores: tuple[float, ...],
) -> None:
    base = _batch((0.2, 0.2), (False, False))
    candidate = _batch(candidate_scores, (True, False))

    decision = paired_task_score_acceptance(base, candidate, denominator=20)

    assert decision.accepted is False
    assert decision.observed_net_success_gain == 1


@pytest.mark.parametrize(
    "metrics",
    [
        {},
        {"task_scores": (0.1,)},
        {"task_scores": (0.1, float("nan"))},
        {"task_scores": (0.1, 1.1)},
        {"task_scores": (0.1, "0.2")},
    ],
)
def test_score_acceptance_refuses_incomplete_or_invalid_per_case_scores(
    metrics: dict[str, object],
) -> None:
    base = _batch((0.1, 0.2), (False, False))
    candidate = RolloutBatch(
        outcomes=base.outcomes,
        metrics=metrics,
    )

    with pytest.raises(ValueError, match=r"task.score|scores"):
        paired_task_score_acceptance(base, candidate, denominator=25)


def test_score_acceptance_refuses_unpaired_case_order() -> None:
    base = _batch((0.1, 0.2), (False, False))
    candidate = _batch(
        (0.2, 0.3),
        (False, False),
        case_ids=tuple(reversed(base.outcomes.case_ids)),
    )

    with pytest.raises(ValueError, match=r"identical.*ordered"):
        paired_task_score_acceptance(base, candidate, denominator=25)


def test_score_acceptance_refuses_nonpositive_headroom_denominator() -> None:
    base = _batch((0.1, 0.2), (False, False))
    candidate = _batch((0.9, 1.0), (True, True))

    with pytest.raises(ValueError, match="denominator"):
        paired_task_score_acceptance(base, candidate, denominator=0)


@dataclass
class _ScoreAdapter:
    memory_entries: int = 0
    suite_id: str = "webshop"
    teacher_headroom_denominator: int = 20
    student_headroom_denominator: int = 20
    memory_prune_fraction: float = 0.2

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        assert data_index == 0
        return ("webshop:train:000000",)

    def development_cases(self) -> tuple[str, ...]:
        return ("webshop:train:control:000000", "webshop:train:control:000001")

    def test_cases(self) -> tuple[str, ...]:
        raise AssertionError("valid/test must not run during checkpoint selection")

    def rollout(self, *, model_id, case_ids, memory_access, purpose):
        del model_id
        case_ids = tuple(case_ids)
        if purpose == "discovery":
            self.memory_entries += 1
            return RolloutBatch(
                outcomes=CaseOutcomes(case_ids=case_ids, passed=(True,)),
                trajectories=(case_ids[0],),
                memory_entries=self.memory_entries,
            )
        if purpose == "teacher" and memory_access == "none":
            return _batch((0.20, 0.20), (True, False), case_ids=case_ids)
        if purpose == "teacher":
            return _batch((0.30, 0.30), (False, False), case_ids=case_ids)
        if purpose == "acquisition":
            return RolloutBatch(
                outcomes=CaseOutcomes(case_ids=case_ids, passed=(True,)),
                trajectories=(case_ids[0],),
            )
        if purpose == "student":
            return _batch((0.25, 0.25), (False, False), case_ids=case_ids)
        raise AssertionError(purpose)

    def to_sft_examples(self, trajectories):
        return tuple(
            SFTExample(context=(SFTMessage(role="user", content=str(item)),), target="answer")
            for item in trajectories
        )

    def carry_memory(self, carry) -> None:
        self.memory_entries = carry.retained_entries


class _Trainer:
    def train(self, *, base_model_id, examples, checkpoint_epochs):
        assert examples
        yield TrainingCheckpoint(epoch=checkpoint_epochs[0], model_id=f"{base_model_id}@5")


def test_one_outer_uses_the_same_train_control_scores_for_teacher_and_student() -> None:
    execution = run_outer(
        initial_state(base_model_id="base"),
        adapter=_ScoreAdapter(),
        trainer=_Trainer(),
        reuse_teacher_baseline=False,
        acceptance_evaluator=paired_task_score_acceptance,
    )

    assert execution.result.outcome == "STUDENT_ACCEPTED"
    assert len(execution.discovery) == 5
    assert execution.teacher[0].decision.accepted is True
    assert execution.teacher[0].decision.observed_net_success_gain == -1
    assert execution.student[0].decision.accepted is True
    assert execution.student[0].decision.observed_net_success_gain == -1


def test_training_jsonl_is_unweighted_and_keeps_all_assistant_turns(tmp_path: Path) -> None:
    examples = (
        SFTExample(
            context=(SFTMessage(role="user", content="state 0"),),
            target="<think>x</think><action>search[a]</action>",
            trajectory_id="trajectory-a",
            decision_index=0,
        ),
        SFTExample(
            context=(SFTMessage(role="user", content="state 1"),),
            target="<think>y</think><action>click[b]</action>",
            trajectory_id="trajectory-a",
            decision_index=1,
        ),
    )
    path = tmp_path / "train.jsonl"

    assert write_training_examples(path, examples) == 1
    raw = json.loads(path.read_text())
    record = FullTrajectorySFTRecord.model_validate(raw)
    assert [message.role for message in record.messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert "weight" not in raw
    assert "task_score" not in raw
    assert record.outcome == "pass"
