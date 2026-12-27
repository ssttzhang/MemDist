from __future__ import annotations

import json
from argparse import Namespace
from dataclasses import dataclass, field

import pytest

from memdist.benchmarks.alfworld.adapter import AlfworldAdapter
from memdist.benchmarks.memrl_campaign import _acquisition_strategy
from memdist.benchmarks.seed_event_store import to_sft_examples
from memdist.benchmarks.webshop.adapter import WebshopAdapter
from memdist.contracts import MemoryCarry, RolloutBatch
from memdist.contracts.acceptance import CaseOutcomes
from memdist.core.paired_advantage import acquire_paired_advantage
from memdist.sft.h20_trainer import write_training_examples
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord


def _record(case_id: str, attempt: int, *, memory_removed: bool = True):
    token = f"{attempt + 1:064x}"[-64:]
    return FullTrajectorySFTRecord(
        record_id=token,
        suite_id="synthetic",
        task_family="synthetic",
        case_id=case_id,
        source_run_id=f"{attempt + 101:064x}"[-64:],
        source_episode_id=f"{attempt + 201:064x}"[-64:],
        source_epoch_index=attempt,
        outcome="pass",
        source_memory_context_removed=memory_removed,
        source_raw_response_sha256=(f"{attempt + 301:064x}"[-64:],),
        messages=(
            ChatMessage(role="user", content=f"state {case_id}"),
            ChatMessage(role="assistant", content=f"action {attempt}"),
        ),
    )


@dataclass
class _Adapter:
    cases: tuple[str, ...]
    student: dict[str, float]
    teacher: tuple[dict[str, float], ...]
    teacher_calls: list[tuple[str, ...]] = field(default_factory=list)
    memory_removed: dict[str, bool] | None = None

    suite_id = "synthetic"
    teacher_headroom_denominator = 10
    student_headroom_denominator = 20
    memory_prune_fraction = 0.5

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        assert data_index == 0
        return self.cases

    def development_cases(self):
        return ()

    def test_cases(self):
        return ()

    def rollout(self, **kwargs):
        raise AssertionError(kwargs)

    def acquisition_rollout(
        self, *, model_id, case_ids, memory_access, attempt_offset
    ) -> RolloutBatch:
        assert model_id == "model"
        rewards = self.student if memory_access == "none" else self.teacher[attempt_offset]
        if memory_access != "none":
            self.teacher_calls.append(tuple(case_ids))
        values = tuple(rewards[case] for case in case_ids)
        trajectories = (
            ()
            if memory_access == "none"
            else tuple(
                _record(
                    case,
                    attempt_offset,
                    memory_removed=(
                        self.memory_removed.get(case, True)
                        if self.memory_removed is not None
                        else True
                    ),
                )
                for case in case_ids
            )
        )
        return RolloutBatch(
            outcomes=CaseOutcomes(
                case_ids=tuple(case_ids),
                passed=tuple(value > 0 for value in values),
            ),
            trajectories=trajectories,
            metrics={"rewards": values},
        )

    @staticmethod
    def acquisition_rewards(rollout: RolloutBatch) -> tuple[float, ...]:
        return tuple(rollout.metrics["rewards"])

    @staticmethod
    def to_sft_examples(trajectories):
        return to_sft_examples(trajectories)

    def carry_memory(self, carry: MemoryCarry) -> None:
        del carry


def test_binary_awt_keeps_only_strict_teacher_advantages() -> None:
    adapter = _Adapter(
        cases=("a", "b", "c"),
        student={"a": 0.0, "b": 1.0, "c": 0.0},
        teacher=(
            {"a": 1.0, "b": 1.0, "c": 0.0},
            {"b": 0.0, "c": 1.0},
        ),
    )

    result = acquire_paired_advantage(
        adapter, model_id="model", data_index=0, teacher_max_attempts=2
    )

    assert {example.context[0].content for example in result.examples} == {
        "state a",
        "state c",
    }
    assert result.receipt["selected_trajectories"] == 2
    assert result.receipt["unsolved_or_unusable_cases"] == 1
    assert result.receipt["teacher_stop_policy"] == "usable_positive"
    assert adapter.teacher_calls == [("a", "b", "c"), ("b", "c")]


def test_first_success_stops_student_success_tie_without_sft() -> None:
    adapter = _Adapter(
        cases=("a",),
        student={"a": 1.0},
        teacher=({"a": 1.0},),
    )

    result = acquire_paired_advantage(
        adapter,
        model_id="model",
        data_index=0,
        teacher_max_attempts=3,
        teacher_stop_policy="first_success",
    )

    assert result.examples == ()
    assert adapter.teacher_calls == [("a",)]
    assert result.receipt["tie_pairs_observed"] == 1
    assert result.receipt["teacher_stop_on_first_success"] is True


def test_first_success_retries_failure_then_keeps_trainable_positive() -> None:
    adapter = _Adapter(
        cases=("a",),
        student={"a": 0.0},
        teacher=({"a": 0.0}, {"a": 1.0}),
    )

    result = acquire_paired_advantage(
        adapter,
        model_id="model",
        data_index=0,
        teacher_max_attempts=3,
        teacher_stop_policy="first_success",
    )

    assert len(result.examples) == 1
    assert adapter.teacher_calls == [("a",), ("a",)]
    assert result.receipt["selected_trajectories"] == 1


@pytest.mark.parametrize(
    ("stop_policy", "expected_order"),
    (
        ("first_success", ("state a", "state b")),
        ("usable_positive", ("state b", "state a")),
    ),
)
def test_acquisition_preserves_policy_specific_training_record_order(
    stop_policy, expected_order, tmp_path
) -> None:
    adapter = _Adapter(
        cases=("a", "b"),
        student={"a": 0.0, "b": 0.0},
        teacher=({"a": 0.0, "b": 1.0}, {"a": 1.0}),
    )
    options = (
        {"teacher_stop_policy": stop_policy}
        if stop_policy == "first_success"
        else {}
    )

    result = acquire_paired_advantage(
        adapter,
        model_id="model",
        data_index=0,
        teacher_max_attempts=2,
        **options,
    )

    assert adapter.teacher_calls == [("a", "b"), ("a",)]
    assert result.receipt["selected_trajectories"] == 2
    assert (
        tuple(example.context[0].content for example in result.examples) == expected_order
    )
    dataset = tmp_path / "training.jsonl"
    assert write_training_examples(dataset, result.examples) == 2
    records = [json.loads(line) for line in dataset.read_text().splitlines()]
    assert (
        tuple(record["messages"][0]["content"] for record in records) == expected_order
    )


def test_first_success_stops_even_when_positive_record_is_not_trainable() -> None:
    adapter = _Adapter(
        cases=("a",),
        student={"a": 0.0},
        teacher=({"a": 1.0},),
        memory_removed={"a": False},
    )

    result = acquire_paired_advantage(
        adapter,
        model_id="model",
        data_index=0,
        teacher_max_attempts=3,
        teacher_stop_policy="first_success",
    )

    assert result.examples == ()
    assert adapter.teacher_calls == [("a",)]
    assert result.receipt["excluded_without_memory"] == 1


def test_score_awt_uses_strict_ordering_without_binary_threshold() -> None:
    adapter = _Adapter(
        cases=("a", "b"),
        student={"a": 0.4, "b": 0.7},
        teacher=(
            {"a": 0.4, "b": 0.7001},
            {"a": 0.5},
        ),
    )

    result = acquire_paired_advantage(
        adapter, model_id="model", data_index=0, teacher_max_attempts=2
    )

    assert len(result.examples) == 2
    assert result.receipt["selected_trajectories"] == 2
    assert result.receipt["tie_pairs_observed"] == 1
    assert result.receipt["negative_pairs_observed"] == 0


def test_score_awt_quality_floor_keeps_sampling_partial_improvements() -> None:
    adapter = _Adapter(
        cases=("a", "b"),
        student={"a": 0.0, "b": 0.5},
        teacher=(
            {"a": 0.5, "b": 0.75},
            {"a": 1.0, "b": 0.4},
        ),
    )

    result = acquire_paired_advantage(
        adapter,
        model_id="model",
        data_index=0,
        teacher_max_attempts=2,
        minimum_teacher_reward=1.0,
    )

    assert {example.context[0].content for example in result.examples} == {"state a"}
    assert result.receipt["minimum_teacher_reward"] == 1.0
    assert result.receipt["quality_filter"] == (
        "teacher_reward_gte_minimum_teacher_reward"
    )
    assert result.receipt["positive_pairs_observed"] == 3
    assert result.receipt["positive_below_minimum_teacher_reward"] == 2
    assert result.receipt["selected_trajectories"] == 1
    assert result.receipt["unsolved_or_unusable_cases"] == 1


def test_binary_awt_default_does_not_apply_quality_floor() -> None:
    adapter = _Adapter(
        cases=("a",),
        student={"a": 0.0},
        teacher=({"a": 0.5},),
    )

    result = acquire_paired_advantage(
        adapter, model_id="model", data_index=0, teacher_max_attempts=1
    )

    assert result.receipt["selected_trajectories"] == 1
    assert result.receipt["minimum_teacher_reward"] is None
    assert result.receipt["quality_filter"] is None


@pytest.mark.parametrize("benchmark", ["alfworld", "webshop"])
def test_awt_campaign_skips_only_maximum_reward_before_teacher(benchmark):
    args = Namespace(benchmark=benchmark, sft_acquisition="awt",
                     alfworld_awt_teacher_stop_policy="first_success",
                     webshop_awt_min_teacher_score=0.9)
    adapter = _Adapter(
        cases=("full", "other"),
        student={"full": 1.0, "other": 0.9 if benchmark == "webshop" else 0.0},
        teacher=({"other": 1.0},),
    )
    result = _acquisition_strategy(args, object())(adapter, model_id="model", data_index=0)
    assert adapter.teacher_calls == [("other",)]
    assert result.receipt["student_rollout_episodes"] == 2
    assert result.receipt["teacher_skipped_student_at_reward_ceiling_cases"] == 1
    assert result.receipt["teacher_eligible_cases"] == 1
    assert result.receipt["selected_trajectories"] == 1
    assert result.receipt["teacher_rollout_episodes_saved_reward_ceiling"] == (
        None if benchmark == "alfworld" else 10
    )


@pytest.mark.parametrize("benchmark", ["alfworld", "webshop"])
def test_awt_all_solved_returns_empty_training_batch(benchmark):
    args = Namespace(benchmark=benchmark, sft_acquisition="awt")
    adapter = _Adapter(cases=("a", "b"), student={"a": 1.0, "b": 1.0}, teacher=())
    result = _acquisition_strategy(args, object())(adapter, model_id="model", data_index=0)
    assert adapter.teacher_calls == []
    assert result.examples == ()
    assert result.receipt["teacher_rollout_episodes"] == 0
    assert result.receipt["teacher_skipped_student_at_reward_ceiling_cases"] == 2
    assert result.receipt["unsolved_or_unusable_cases"] == 0
    assert result.receipt["unselected_cases"] == 2


@pytest.mark.parametrize("student, teacher", [(1.01, 1.0), (0.5, 1.01)])
def test_webshop_awt_rejects_out_of_range_scores(student, teacher):
    args = Namespace(benchmark="webshop", sft_acquisition="awt")
    adapter = _Adapter(cases=("a",), student={"a": student}, teacher=({"a": teacher},))
    with pytest.raises(ValueError, match="exceeds the declared reward ceiling"):
        _acquisition_strategy(args, object())(adapter, model_id="model", data_index=0)


def test_webshop_awt_campaign_strategy_applies_configured_floor() -> None:
    adapter = _Adapter(
        cases=("a",),
        student={"a": 0.0},
        teacher=({"a": 0.5}, {"a": 1.0}),
    )
    args = Namespace(
        benchmark="webshop",
        sft_acquisition="awt",
        webshop_awt_min_teacher_score=1.0,
    )

    result = _acquisition_strategy(args, object())(
        adapter, model_id="model", data_index=0
    )

    assert result.receipt["teacher_rollout_episodes"] == 2
    assert result.receipt["positive_below_minimum_teacher_reward"] == 1
    assert result.receipt["selected_trajectories"] == 1


def test_production_adapters_own_the_benchmark_reward_semantics() -> None:
    outcomes = CaseOutcomes(case_ids=("a", "b"), passed=(False, True))
    binary_batch = RolloutBatch(outcomes=outcomes)
    score_batch = RolloutBatch(
        outcomes=outcomes,
        metrics={"task_scores": (0.25, 0.75)},
    )

    assert AlfworldAdapter.acquisition_rewards(binary_batch) == (0.0, 1.0)
    assert WebshopAdapter.acquisition_rewards(score_batch) == (0.25, 0.75)

    with pytest.raises(ValueError, match="finite per-case task_scores"):
        WebshopAdapter.acquisition_rewards(binary_batch)


@pytest.mark.parametrize("benchmark", ["alfworld", "webshop"])
def test_first_success_keeps_parent_solved_and_never_takes_two(benchmark):
    adapter = _Adapter(
        cases=("a", "b", "c"), student={},
        teacher=({"a": 1., "b": 0., "c": 1.}, {"b": 1., "c": 1.},
                 *({"c": 0.},) * 8),
        memory_removed={"c": False},
    )
    acquire = _acquisition_strategy(
        Namespace(sft_acquisition="first_success", benchmark=benchmark,
                  alfworld_awt_teacher_stop_policy="first_success"), None
    )
    result = acquire(adapter, model_id="model", data_index=0)
    assert result.receipt["student_rollout_episodes"] == 0
    assert result.receipt["selected_trajectories"] == 2
    assert result.receipt["strategy"] == "first_success"
    assert len(result.examples) == 2
    if benchmark == "alfworld":
        assert adapter.teacher_calls == [("a", "b", "c"), ("b",)]
    else:
        assert adapter.teacher_calls == [("a", "b", "c"), ("b", "c")] + [("c",)] * 8
