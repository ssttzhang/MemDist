from __future__ import annotations

import hashlib

from memdist.benchmarks.memrl import MemRLBatchResult
from memdist.core.acquisition import (
    acquire_successful_passk,
    diversity_summary,
    normalized_action_sequence,
    select_diverse_successes,
    select_one_success_per_case,
)
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _trajectory(case_id: str, attempt: int, actions: tuple[str, ...]) -> FullTrajectorySFTRecord:
    messages = tuple(
        message
        for index, action in enumerate(actions)
        for message in (
            ChatMessage(role="user", content=f"state {index}"),
            ChatMessage(role="assistant", content=f"Thought: t\nAction: {action}"),
        )
    )
    return FullTrajectorySFTRecord(
        record_id=_digest(f"record:{case_id}:{attempt}"),
        suite_id="alfworld",
        task_family="pick_and_place_simple",
        case_id=case_id,
        source_run_id=_digest(f"run:{attempt // 5}"),
        source_episode_id=_digest(f"episode:{case_id}:{attempt}"),
        source_epoch_index=attempt % 5,
        outcome="pass",
        source_memory_context_removed=True,
        source_raw_response_sha256=tuple(
            _digest(f"raw:{attempt}:{i}") for i in range(len(actions))
        ),
        messages=messages,
    )


class _Session:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], int, int]] = []

    def execute_attempts(
        self,
        backend,
        model_id,
        case_ids,
        memory_access,
        purpose,
        *,
        attempts,
        attempt_offset,
        successful_only,
    ):
        del backend, model_id
        assert memory_access == "read_only"
        assert purpose == "acquisition"
        assert successful_only is True
        self.calls.append((case_ids, attempts, attempt_offset))
        if attempt_offset == 0:
            records = (
                _trajectory("train:a", 0, ("go to fridge 1", "take apple 1")),
                _trajectory("train:a", 2, ("go to fridge 1", "take apple 1")),
                _trajectory("train:b", 3, ("go to desk 1", "take book 1")),
            )
        else:
            assert case_ids == ("train:a", "train:b", "train:c")
            records = (_trajectory("train:c", 7, ("go to cabinet 1",)),)
        return MemRLBatchResult(run={}, trajectories=records)


class _AdaptiveSession:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def execute_attempts(
        self,
        backend,
        model_id,
        case_ids,
        memory_access,
        purpose,
        *,
        attempts,
        attempt_offset,
        successful_only,
    ):
        del backend, model_id, memory_access, purpose, successful_only
        assert attempts == 1
        self.calls.append((case_ids, attempt_offset))
        records = ()
        if attempt_offset == 0:
            records = (_trajectory("train:a", 0, ("go to fridge 1",)),)
        elif attempt_offset == 1:
            records = (_trajectory("train:b", 6, ("go to desk 1",)),)
        return MemRLBatchResult(run={}, trajectories=records)


class _AdaptiveDiversitySession:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def execute_attempts(
        self,
        backend,
        model_id,
        case_ids,
        memory_access,
        purpose,
        *,
        attempts,
        attempt_offset,
        successful_only,
    ):
        del backend, model_id, memory_access, purpose, successful_only
        assert attempts == 1
        self.calls.append((case_ids, attempt_offset))
        records_by_attempt = {
            0: (_trajectory("train:a", 0, ("go to fridge 1",)),),
            1: (
                _trajectory("train:a", 1, ("go to fridge 2",)),
                _trajectory("train:b", 1, ("go to desk 1",)),
            ),
            2: (_trajectory("train:a", 2, ("go to cabinet 1",)),),
            5: (
                _trajectory("train:b", 5, ("go to desk 2",)),
                _trajectory("train:c", 5, ("go to shelf 1",)),
            ),
            6: (_trajectory("train:b", 6, ("go to bed 1",)),),
            7: (_trajectory("train:c", 7, ("go to drawer 1",)),),
        }
        records = tuple(
            record
            for record in records_by_attempt.get(attempt_offset, ())
            if record.case_id in case_ids
        )
        return MemRLBatchResult(run={}, trajectories=records)


class _NeverDiverseSession:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def execute_attempts(
        self,
        backend,
        model_id,
        case_ids,
        memory_access,
        purpose,
        *,
        attempts,
        attempt_offset,
        successful_only,
    ):
        del backend, model_id, memory_access, purpose, successful_only
        assert attempts == 1
        self.calls.append((case_ids, attempt_offset))
        return MemRLBatchResult(
            run={},
            trajectories=(
                _trajectory("train:a", attempt_offset, ("go to fridge 1",)),
            ),
        )


def test_diagnostic_pass5_then_pass10_resamples_all_cases_for_comparable_diversity() -> None:
    session = _Session()
    result = acquire_successful_passk(
        session,
        model_id="model",
        case_ids=("train:a", "train:b", "train:c"),
        initial_attempts=5,
        max_attempts=10,
        case_batch_size=64,
    )

    assert session.calls == [
        (("train:a", "train:b", "train:c"), 5, 0),
        (("train:a", "train:b", "train:c"), 5, 5),
    ]
    assert result.successful_case_ids == ("train:a", "train:b", "train:c")
    assert result.failed_case_ids == ()
    assert len(result.successful_trajectories) == 4
    assert all(record.outcome == "pass" for record in result.successful_trajectories)


def test_adaptive_passk_stops_each_case_after_its_first_success() -> None:
    session = _AdaptiveSession()
    result = acquire_successful_passk(
        session,
        model_id="model",
        case_ids=("train:a", "train:b", "train:c"),
        initial_attempts=1,
        max_attempts=3,
        collect_all_successes=False,
    )

    assert session.calls == [
        (("train:a", "train:b", "train:c"), 0),
        (("train:b", "train:c"), 1),
        (("train:c",), 2),
    ]
    assert result.successful_case_ids == ("train:a", "train:b")
    assert result.failed_case_ids == ("train:c",)
    assert [record.case_id for record in result.successful_trajectories] == [
        "train:a",
        "train:b",
    ]


def test_adaptive_k5_checkpoint_and_k10_diversity_state_are_per_case() -> None:
    session = _AdaptiveDiversitySession()
    result = acquire_successful_passk(
        session,
        model_id="model",
        case_ids=("train:a", "train:b", "train:c"),
        initial_attempts=5,
        max_attempts=10,
        collect_all_successes=False,
        target_diverse_per_case=2,
        min_diverse_distance=0.1,
    )

    assert session.calls == [
        (("train:a", "train:b", "train:c"), 0),
        (("train:a", "train:b", "train:c"), 1),
        (("train:a", "train:b", "train:c"), 2),
        (("train:b", "train:c"), 3),
        (("train:b", "train:c"), 4),
        # Attempt 6 contains exactly the K5 cases still missing coverage or
        # their second action-diverse success.
        (("train:b", "train:c"), 5),
        (("train:b", "train:c"), 6),
        (("train:c",), 7),
    ]
    checkpoint = result.initial_k_checkpoint
    assert checkpoint.attempt_milestone == 5
    assert checkpoint.attempts_executed == 5
    assert checkpoint.rollout_episodes == 13
    assert checkpoint.successful_case_ids == ("train:a", "train:b")
    assert checkpoint.failed_case_ids == ("train:c",)
    assert checkpoint.needs_more_case_ids == ("train:b", "train:c")
    assert [record.case_id for record in checkpoint.selected_trajectories] == [
        "train:a",
        "train:a",
        "train:b",
    ]
    assert result.successful_case_ids == ("train:a", "train:b", "train:c")
    assert result.failed_case_ids == ()
    assert [record.case_id for record in result.selected_trajectories] == [
        "train:a",
        "train:a",
        "train:b",
        "train:b",
        "train:c",
        "train:c",
    ]
    # The instance-number-only variants are observed successes but do not enter
    # the success-only diverse training set.
    assert len(result.successful_trajectories) == 8
    assert len(result.selected_trajectories) == 6


def test_adaptive_diversity_never_exceeds_the_per_case_attempt_cap() -> None:
    session = _NeverDiverseSession()
    result = acquire_successful_passk(
        session,
        model_id="model",
        case_ids=("train:a",),
        initial_attempts=5,
        max_attempts=10,
        collect_all_successes=False,
        target_diverse_per_case=2,
        min_diverse_distance=0.1,
    )

    assert session.calls == [(('train:a',), offset) for offset in range(10)]
    assert result.initial_k_checkpoint.needs_more_case_ids == ("train:a",)
    assert len(result.successful_trajectories) == 10
    assert len(result.selected_trajectories) == 1


def test_action_diversity_ignores_thought_and_object_instance_numbers() -> None:
    first = _trajectory(
        "train:a",
        0,
        ("go to fridge 1", "open fridge 1", "take apple 1 from fridge 1"),
    )
    duplicate = _trajectory(
        "train:a",
        1,
        ("go to fridge 2", "open fridge 2", "take apple 2 from fridge 2"),
    )
    alternate = _trajectory(
        "train:a",
        2,
        ("go to countertop 1", "take apple 1 from countertop 1"),
    )

    assert normalized_action_sequence(first) != normalized_action_sequence(duplicate)
    assert normalized_action_sequence(first, structural=True) == normalized_action_sequence(
        duplicate, structural=True
    )
    summary = diversity_summary((first, duplicate, alternate))
    assert summary["structural_duplicate_trajectories"] == 1
    assert summary["cases_with_multiple_successes"] == 1

    selected = select_diverse_successes(
        (first, duplicate, alternate), max_per_case=3, min_distance=0.2
    )
    assert tuple(record.source_epoch_index for record in selected) == (0, 2)
    one = select_one_success_per_case((first, duplicate, alternate), seed=42)
    assert len(one) == 1
    assert one[0] in (first, duplicate, alternate)
