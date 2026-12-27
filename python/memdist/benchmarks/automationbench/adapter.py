"""Map native AutomationBench score and success to the unchanged MemDist port."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from memdist.contracts import CaseOutcomes, MemoryAccess, MemoryCarry, RolloutBatch, RolloutPurpose, SFTExample

SUITE_ID = "automationbench"


def native_result(episode: Mapping[str, object]) -> tuple[str, float, bool]:
    """Validate completed native results; infrastructure faults are not task zeros."""
    if episode.get("error") or episode.get("status") in {"infra_error", "infrastructure_error", "error"}:
        raise ValueError("AutomationBench infrastructure failure cannot become a task result")
    case_id, score, success = episode.get("task_id"), episode.get("score"), episode.get("success")
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("AutomationBench result requires a task name")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("AutomationBench native score must be within [0, 1]")
    timed_out = episode.get("budget_stop_reason") in {"wall_clock_timeout", "request_timeout"}
    expected_success = False if timed_out else score == 1
    if not isinstance(success, bool) or success != expected_success:
        raise ValueError("AutomationBench success must match its native strict score")
    return case_id, float(score), success


def rollout_batch(
    episodes: Sequence[Mapping[str, object]],
    case_ids: tuple[str, ...],
    *,
    trajectories: tuple[object, ...] = (),
    memory_entries: int | None = None,
    metrics: Mapping[str, object] | None = None,
) -> RolloutBatch:
    rows = [native_result(episode) for episode in episodes]
    ordered = {case_id: (score, success) for case_id, score, success in rows}
    if not case_ids or len(ordered) != len(rows) or len(set(case_ids)) != len(case_ids) or set(ordered) != set(case_ids):
        raise ValueError("AutomationBench results must match the requested task panel exactly")
    scores = tuple(ordered[case_id][0] for case_id in case_ids)
    report = dict(metrics or {})
    report.update(task_scores=scores, normalized_task_scores=scores,
                  task_score=math.fsum(scores) / len(scores),
                  mean_normalized_task_score=math.fsum(scores) / len(scores))
    report["timeout_case_ids"] = tuple(
        episode["task_id"] for episode in episodes
        if episode.get("budget_stop_reason") in {"wall_clock_timeout", "request_timeout"}
    )
    return RolloutBatch(
        outcomes=CaseOutcomes(case_ids=case_ids, passed=tuple(ordered[c][1] for c in case_ids)),
        trajectories=trajectories, metrics=report, memory_entries=memory_entries,
    )


@dataclass(frozen=True)
class AutomationBenchAdapter:
    discovery_batches: tuple[tuple[str, ...], ...]
    control_panel: tuple[str, ...]
    test_panel: tuple[str, ...]
    execute: Callable[[str, tuple[str, ...], MemoryAccess, RolloutPurpose], RolloutBatch]
    execute_acquisition: Callable[[str, tuple[str, ...], MemoryAccess, int], RolloutBatch]
    convert_to_sft: Callable[[Sequence[object]], tuple[SFTExample, ...]]
    apply_memory_carry: Callable[[MemoryCarry], None]
    teacher_headroom_denominator: int = 20
    student_headroom_denominator: int = 20
    memory_prune_fraction: float = 0.5

    @property
    def suite_id(self) -> str:
        return SUITE_ID

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        return self.discovery_batches[data_index]

    def development_cases(self) -> tuple[str, ...]:
        return self.control_panel

    def test_cases(self) -> tuple[str, ...]:
        return self.test_panel

    def rollout(self, *, model_id: str, case_ids: Sequence[str], memory_access: MemoryAccess, purpose: RolloutPurpose) -> RolloutBatch:
        return self.execute(model_id, tuple(case_ids), memory_access, purpose)

    def acquisition_rollout(self, *, model_id: str, case_ids: Sequence[str], memory_access: MemoryAccess, attempt_offset: int) -> RolloutBatch:
        return self.execute_acquisition(model_id, tuple(case_ids), memory_access, attempt_offset)

    @staticmethod
    def acquisition_rewards(rollout: RolloutBatch) -> tuple[float, ...]:
        scores = rollout.metrics.get("normalized_task_scores")
        if not isinstance(scores, (tuple, list)) or len(scores) != rollout.outcomes.cases:
            raise ValueError("AutomationBench acquisition needs one native score per case")
        if any(isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
            raise ValueError("AutomationBench acquisition score must be within [0, 1]")
        return tuple(float(score) for score in scores)

    def to_sft_examples(self, trajectories: Sequence[object]) -> tuple[SFTExample, ...]:
        return self.convert_to_sft(trajectories)

    def carry_memory(self, carry: MemoryCarry) -> None:
        self.apply_memory_carry(carry)
