"""Benchmark-independent paired advantage acquisition.

The core owns pairing and selection only.  A benchmark adapter supplies the
per-case reward semantics and one seeded acquisition rollout.  Binary
benchmarks therefore expose ``0/1`` rewards, while score benchmarks may expose
any finite scalar whose strict ordering is meaningful.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal, Protocol

from memdist.contracts import BenchmarkAdapter, MemoryAccess, RolloutBatch
from memdist.core.workflow import Acquisition
from memdist.sft.records import FullTrajectorySFTRecord, policy_decision_messages


class PairedAdvantageAdapter(BenchmarkAdapter, Protocol):
    """Additional benchmark surface required by paired AWT acquisition."""

    def acquisition_rollout(
        self,
        *,
        model_id: str,
        case_ids: Sequence[str],
        memory_access: MemoryAccess,
        attempt_offset: int,
    ) -> RolloutBatch:
        """Run exactly one acquisition attempt for each requested case."""

    def acquisition_rewards(self, rollout: RolloutBatch) -> tuple[float, ...]:
        """Return one finite reward in the rollout's exact case order."""


def _validate_rollout(
    adapter: PairedAdvantageAdapter,
    rollout: RolloutBatch,
    cases: tuple[str, ...],
    *,
    arm: str,
) -> tuple[float, ...]:
    if rollout.outcomes.case_ids != cases:
        raise ValueError(f"{arm} AWT rollout returned outcomes in a different case order")
    rewards = adapter.acquisition_rewards(rollout)
    if len(rewards) != len(cases) or any(not math.isfinite(value) for value in rewards):
        raise ValueError(f"{arm} AWT rollout returned malformed per-case rewards")
    return rewards


def _records_by_case(
    trajectories: Sequence[object],
    cases: tuple[str, ...],
    *,
    arm: str,
) -> dict[str, FullTrajectorySFTRecord]:
    allowed = set(cases)
    records: dict[str, FullTrajectorySFTRecord] = {}
    for trajectory in trajectories:
        if not isinstance(trajectory, FullTrajectorySFTRecord):
            raise TypeError(f"{arm} AWT rollout returned a non-normalized trajectory")
        if trajectory.case_id not in allowed:
            raise ValueError(f"{arm} AWT rollout returned an unrequested case")
        if trajectory.case_id in records:
            raise ValueError(f"{arm} AWT rollout returned duplicate case evidence")
        records[trajectory.case_id] = trajectory
    return records


def acquire_first_success(
    adapter: PairedAdvantageAdapter,
    *,
    model_id: str,
    data_index: int,
    stop_on_native_success: bool,
    teacher_max_attempts: int = 10,
) -> Acquisition:
    """Single-success ablation. Use the same teacher and data checks as AWT.

    The teacher may solve tasks the unaided parent can already solve. No
    parent draw is needed. Match the benchmark's original AWT stop order.
    """
    cases = adapter.discovery_cases(data_index)
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("first_success requires nonempty unique train cases")
    if not 1 <= teacher_max_attempts <= 10:
        raise ValueError("first_success allows one to ten attempts per case")
    remaining = tuple(cases)
    selected: list[FullTrajectorySFTRecord] = []
    attempts = no_memory = masked = 0
    for offset in range(teacher_max_attempts):
        if not remaining:
            break
        rollout = adapter.acquisition_rollout(
            model_id=model_id,
            case_ids=remaining,
            memory_access="read_only",
            attempt_offset=offset,
        )
        _validate_rollout(adapter, rollout, remaining, arm="teacher")
        records = _records_by_case(rollout.trajectories, remaining, arm="teacher")
        attempts += len(remaining)
        retry = []
        for case, passed in zip(remaining, rollout.outcomes.passed, strict=True):
            if not passed:
                retry.append(case)
                continue
            record = records.get(case)
            if record is None or not policy_decision_messages(record):
                masked += 1
            elif not record.source_memory_context_removed:
                no_memory += 1
            else:
                if record.outcome != "pass":
                    raise ValueError("teacher success disagrees with SFT record")
                selected.append(record)
                continue
            if not stop_on_native_success:
                retry.append(case)
        remaining = tuple(retry)
    if stop_on_native_success:
        order = {case: i for i, case in enumerate(cases)}
        selected.sort(key=lambda rec: order[rec.case_id])
    examples = adapter.to_sft_examples(selected)
    return Acquisition(
        examples=examples,
        receipt={
            "strategy": "first_success",
            "success_only": True,
            "max_trajectories_per_case": 1,
            "teacher_max_attempts_per_case": teacher_max_attempts,
            "teacher_stop_on_first_success": stop_on_native_success,
            "requested_cases": len(cases),
            "student_rollout_episodes": 0,
            "teacher_rollout_episodes": attempts,
            "rollout_episodes": attempts,
            "excluded_without_memory": no_memory,
            "excluded_all_decisions_masked": masked,
            "selected_trajectories": len(selected),
            "selected_cases": len(selected),
            "unselected_cases": len(cases) - len(selected),
            "selected_policy_decisions": len(examples),
        },
    )


def acquire_paired_advantage(
    adapter: PairedAdvantageAdapter,
    *,
    model_id: str,
    data_index: int,
    teacher_max_attempts: int = 10,
    minimum_teacher_reward: float | None = None,
    teacher_stop_policy: Literal["usable_positive", "first_success"] = "usable_positive",
    student_reward_ceiling: float | None = None,
) -> Acquisition:
    """Train on the first usable Memory-teacher trajectory beating its student.

    Every case receives one frozen no-Memory student draw. A draw at the
    declared reward ceiling needs no teacher attempt. For the remaining
    cases the Memory teacher is sampled adaptively until a strictly
    higher-reward trajectory with clean, executable SFT decisions is found.
    Ties and negative advantages are never trained.
    """

    cases = adapter.discovery_cases(data_index)
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("paired AWT acquisition requires non-empty unique train cases")
    if not 1 <= teacher_max_attempts <= 10:
        raise ValueError("paired AWT teacher attempts must be within 1..10")
    if minimum_teacher_reward is not None and not math.isfinite(minimum_teacher_reward):
        raise ValueError("paired AWT minimum teacher reward must be finite")
    if teacher_stop_policy not in {"usable_positive", "first_success"}:
        raise ValueError("unsupported paired AWT teacher stop policy")

    student_rollout = adapter.acquisition_rollout(
        model_id=model_id,
        case_ids=cases,
        memory_access="none",
        attempt_offset=0,
    )
    student_rewards = _validate_rollout(
        adapter, student_rollout, cases, arm="student"
    )
    if student_reward_ceiling is not None:
        if not math.isfinite(student_reward_ceiling):
            raise ValueError("paired AWT student reward ceiling must be finite")
        if any(reward > student_reward_ceiling for reward in student_rewards):
            raise ValueError("student AWT reward exceeds the declared reward ceiling")
    student_reward = dict(zip(cases, student_rewards, strict=True))

    student_at_ceiling = tuple(case for case in cases
        if student_reward_ceiling is not None and student_reward[case] == student_reward_ceiling)
    remaining = tuple(case for case in cases if case not in student_at_ceiling)
    selected: list[FullTrajectorySFTRecord] = []
    teacher_attempts = 0
    positive_pairs = ties = negative_pairs = 0
    excluded_without_memory = excluded_all_decisions_masked = 0
    positive_below_minimum_teacher_reward = 0
    for attempt_offset in range(teacher_max_attempts):
        if not remaining:
            break
        rollout = adapter.acquisition_rollout(
            model_id=model_id,
            case_ids=remaining,
            memory_access="read_only",
            attempt_offset=attempt_offset,
        )
        rewards = _validate_rollout(adapter, rollout, remaining, arm="teacher")
        if student_reward_ceiling is not None and any(reward > student_reward_ceiling for reward in rewards):
            raise ValueError("teacher AWT reward exceeds the declared reward ceiling")
        records = _records_by_case(rollout.trajectories, remaining, arm="teacher")
        teacher_attempts += len(remaining)
        next_remaining: list[str] = []
        for case_id, reward, teacher_success in zip(
            remaining, rewards, rollout.outcomes.passed, strict=True
        ):
            stop_on_first_success = teacher_stop_policy == "first_success" and teacher_success
            advantage = reward - student_reward[case_id]
            if advantage < 0:
                negative_pairs += 1
                if not stop_on_first_success:
                    next_remaining.append(case_id)
                continue
            if advantage == 0:
                ties += 1
                if not stop_on_first_success:
                    next_remaining.append(case_id)
                continue
            positive_pairs += 1
            if (
                minimum_teacher_reward is not None
                and reward < minimum_teacher_reward
            ):
                # A continuous-score benchmark can use a benchmark-specific
                # quality floor to avoid treating a tiny partial improvement
                # as equivalent to a complete, high-quality trajectory.  The
                # case remains active so a later teacher attempt may qualify.
                positive_below_minimum_teacher_reward += 1
                if not stop_on_first_success:
                    next_remaining.append(case_id)
                continue
            record = records.get(case_id)
            if record is None:
                # A benchmark may finish before its first policy call.  It has
                # a valid reward but cannot become supervised data.
                excluded_all_decisions_masked += 1
                if not stop_on_first_success:
                    next_remaining.append(case_id)
                continue
            if not record.source_memory_context_removed:
                excluded_without_memory += 1
                if not stop_on_first_success:
                    next_remaining.append(case_id)
                continue
            if not policy_decision_messages(record):
                excluded_all_decisions_masked += 1
                if not stop_on_first_success:
                    next_remaining.append(case_id)
                continue
            selected.append(record)
        remaining = tuple(next_remaining)

    if teacher_stop_policy == "first_success":
        # The historical ALF collector selected first successes after sampling,
        # in discovery-case order.  Preserve that order before seeded SFT
        # shuffling; attempt-wave order changes which records share an update.
        case_order = {case_id: index for index, case_id in enumerate(cases)}
        selected.sort(key=lambda record: case_order[record.case_id])

    examples = adapter.to_sft_examples(selected) if selected else ()
    expected_decisions = sum(len(policy_decision_messages(record)) for record in selected)
    if len(examples) != expected_decisions:
        raise ValueError("paired AWT SFT conversion changed the selected decision count")
    return Acquisition(
        examples=examples,
        receipt={
            "schema": "memdist_paired_advantage_acquisition/v1",
            "strategy": "paired_advantage_weighted_teacher",
            "objective": "max(teacher_reward-student_reward,0)",
            "comparison": "strict_teacher_reward_gt_student_reward",
            "weight_implementation": "positive_hard_filter",
            "minimum_teacher_reward": minimum_teacher_reward,
            "student_reward_ceiling": student_reward_ceiling,
            "teacher_eligible_cases": len(cases) - len(student_at_ceiling),
            "teacher_skipped_student_at_reward_ceiling_cases": len(student_at_ceiling),
            # With first-success stopping the skipped teacher may have solved a
            # task before the limit. The actual number of avoided draws is unknown.
            "teacher_rollout_episodes_saved_reward_ceiling": (
                None if student_at_ceiling and teacher_stop_policy == "first_success"
                else len(student_at_ceiling) * teacher_max_attempts
            ),
            "quality_filter": (
                None
                if minimum_teacher_reward is None
                else "teacher_reward_gte_minimum_teacher_reward"
            ),
            "positive_weight": 1,
            "tie_weight": 0,
            "negative_weight": 0,
            "student_attempts_per_case": 1,
            "teacher_max_attempts_per_case": teacher_max_attempts,
            "teacher_stop_policy": teacher_stop_policy,
            "teacher_stop_on_usable_positive": teacher_stop_policy == "usable_positive",
            "teacher_stop_on_first_success": teacher_stop_policy == "first_success",
            "requested_cases": len(cases),
            "student_rollout_episodes": len(cases),
            "teacher_rollout_episodes": teacher_attempts,
            "rollout_episodes": len(cases) + teacher_attempts,
            "positive_pairs_observed": positive_pairs,
            "positive_below_minimum_teacher_reward": (
                positive_below_minimum_teacher_reward
            ),
            "tie_pairs_observed": ties,
            "negative_pairs_observed": negative_pairs,
            "excluded_without_memory": excluded_without_memory,
            "excluded_all_decisions_masked": excluded_all_decisions_masked,
            "selected_trajectories": len(selected),
            "selected_policy_decisions": len(examples),
            "unsolved_or_unusable_cases": len(remaining),
            "unselected_cases": len(cases) - len(selected),
            "pairing_key": "case_id",
            "control_or_test_used_for_training": False,
        },
    )
