"""ScienceWorld implementation of the benchmark-independent MemDist port."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from memdist.contracts import MemoryAccess, MemoryCarry, RolloutBatch, RolloutPurpose, SFTExample

SUITE_ID = "scienceworld-text"
TEACHER_HEADROOM_DENOMINATOR = 20
STUDENT_HEADROOM_DENOMINATOR = 20
MEMORY_PRUNE_FRACTION = 0.5

RolloutExecutor = Callable[[str, tuple[str, ...], MemoryAccess, RolloutPurpose], RolloutBatch]
AcquisitionExecutor = Callable[[str, tuple[str, ...], MemoryAccess, int], RolloutBatch]
SFTConverter = Callable[[Sequence[object]], tuple[SFTExample, ...]]
MemoryCarrier = Callable[[MemoryCarry], None]


@dataclass(frozen=True)
class ScienceWorldAdapter:
    """Bind fixed ScienceWorld data roles and execution to the shared core."""

    discovery_batches: tuple[tuple[str, ...], ...]
    control_panel: tuple[str, ...]
    test_panel: tuple[str, ...]
    execute: RolloutExecutor
    execute_acquisition: AcquisitionExecutor
    convert_to_sft: SFTConverter
    apply_memory_carry: MemoryCarrier

    @property
    def suite_id(self) -> str:
        return SUITE_ID

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        return self.discovery_batches[data_index]

    def development_cases(self) -> tuple[str, ...]:
        return self.control_panel

    def test_cases(self) -> tuple[str, ...]:
        return self.test_panel

    @property
    def teacher_headroom_denominator(self) -> int:
        return TEACHER_HEADROOM_DENOMINATOR

    @property
    def student_headroom_denominator(self) -> int:
        return STUDENT_HEADROOM_DENOMINATOR

    @property
    def memory_prune_fraction(self) -> float:
        return MEMORY_PRUNE_FRACTION

    def rollout(
        self,
        *,
        model_id: str,
        case_ids: Sequence[str],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
    ) -> RolloutBatch:
        return self.execute(model_id, tuple(case_ids), memory_access, purpose)

    def acquisition_rollout(
        self,
        *,
        model_id: str,
        case_ids: Sequence[str],
        memory_access: MemoryAccess,
        attempt_offset: int,
    ) -> RolloutBatch:
        return self.execute_acquisition(model_id, tuple(case_ids), memory_access, attempt_offset)

    @staticmethod
    def acquisition_rewards(rollout: RolloutBatch) -> tuple[float, ...]:
        values = rollout.metrics.get("normalized_task_scores")
        if (
            not isinstance(values, (tuple, list))
            or len(values) != rollout.outcomes.cases
            or any(
                isinstance(value, bool) or not isinstance(value, (int, float)) for value in values
            )
        ):
            raise ValueError("ScienceWorld AWT requires one normalized task score per case")
        rewards = tuple(float(value) for value in values)
        if any(not -1.0 <= value <= 1.0 for value in rewards):
            raise ValueError("ScienceWorld normalized task scores must be within [-1, 1]")
        return rewards

    def to_sft_examples(self, trajectories: Sequence[object]) -> tuple[SFTExample, ...]:
        return self.convert_to_sft(trajectories)

    def carry_memory(self, carry: MemoryCarry) -> None:
        self.apply_memory_carry(carry)


__all__ = [
    "MEMORY_PRUNE_FRACTION",
    "STUDENT_HEADROOM_DENOMINATOR",
    "SUITE_ID",
    "TEACHER_HEADROOM_DENOMINATOR",
    "ScienceWorldAdapter",
]
