"""ALFWorld case roles and rollout adapter."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from memdist.benchmarks.alfworld.families import task_family
from memdist.benchmarks.alfworld.splits import AlfworldCaseSelection
from memdist.contracts import MemoryAccess, MemoryCarry, RolloutBatch, RolloutPurpose, SFTExample

SUITE_ID = "alfworld"

#: Official ALFWorld counts: 3553 train cases, the 140-case valid_seen panel
#: used for paired model selection, and the 134-case valid_unseen panel that is
#: observed once and never gates anything.
TRAIN_CASES = 3553
DEVELOPMENT_CASES = 140
TEST_CASES = 134
# A teacher must recover at least 5% of the remaining validation failures.
# Keep this benchmark-local: WebShop already uses a 5% score-headroom gate,
# while other adapters may intentionally bind a different protocol.
TEACHER_HEADROOM_DENOMINATOR = 20
STUDENT_HEADROOM_DENOMINATOR = 20
MEMORY_PRUNE_FRACTION = 0.5

#: Total catalogue size, equal to the sum of the three roles.
CATALOG_SIZE = TRAIN_CASES + DEVELOPMENT_CASES + TEST_CASES

#: Mapping from the official ALFWorld split to the algorithmic role it fills.
OFFICIAL_SPLIT_ROLES: dict[str, str] = {
    "train": "train",
    "valid_seen": "development_control",
    "valid_unseen": "sealed_unseen",
}


RolloutExecutor = Callable[[str, tuple[str, ...], MemoryAccess, RolloutPurpose], RolloutBatch]
AcquisitionExecutor = Callable[[str, tuple[str, ...], MemoryAccess, int], RolloutBatch]
SFTConverter = Callable[[Sequence[object]], tuple[SFTExample, ...]]
MemoryCarrier = Callable[[MemoryCarry], None]


@dataclass(frozen=True)
class AlfworldAdapter:
    """Connect ALFWorld case selection and execution to the MemDist core."""

    discovery_batches: tuple[tuple[str, ...], ...]
    control_panel: tuple[str, ...]
    execute: RolloutExecutor
    convert_to_sft: SFTConverter
    apply_memory_carry: MemoryCarrier
    test_panel: tuple[str, ...] = ()
    execute_acquisition: AcquisitionExecutor | None = None
    teacher_headroom_denominator_value: int = TEACHER_HEADROOM_DENOMINATOR
    student_headroom_denominator_value: int = STUDENT_HEADROOM_DENOMINATOR

    @classmethod
    def from_selection(
        cls,
        selection: AlfworldCaseSelection,
        *,
        execute: RolloutExecutor,
        convert_to_sft: SFTConverter,
        apply_memory_carry: MemoryCarrier,
        execute_acquisition: AcquisitionExecutor | None = None,
        teacher_headroom_denominator: int = TEACHER_HEADROOM_DENOMINATOR,
        student_headroom_denominator: int = STUDENT_HEADROOM_DENOMINATOR,
    ) -> AlfworldAdapter:
        if teacher_headroom_denominator <= 0:
            raise ValueError("teacher_headroom_denominator must be positive")
        if student_headroom_denominator <= 0:
            raise ValueError("student_headroom_denominator must be positive")
        return cls(
            discovery_batches=selection.discovery_batches,
            control_panel=selection.development_panel,
            execute=execute,
            convert_to_sft=convert_to_sft,
            apply_memory_carry=apply_memory_carry,
            test_panel=selection.test_cases,
            execute_acquisition=execute_acquisition,
            teacher_headroom_denominator_value=teacher_headroom_denominator,
            student_headroom_denominator_value=student_headroom_denominator,
        )

    @property
    def suite_id(self) -> str:
        return SUITE_ID

    @staticmethod
    def case_task_family(case_id: str) -> str:
        return task_family(case_id)

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        return self.discovery_batches[data_index]

    def development_cases(self) -> tuple[str, ...]:
        return self.control_panel

    def test_cases(self) -> tuple[str, ...]:
        return self.test_panel

    @property
    def teacher_headroom_denominator(self) -> int:
        return self.teacher_headroom_denominator_value

    @property
    def student_headroom_denominator(self) -> int:
        return self.student_headroom_denominator_value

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

    def to_sft_examples(self, trajectories: Sequence[object]) -> tuple[SFTExample, ...]:
        return self.convert_to_sft(trajectories)

    def acquisition_rollout(
        self,
        *,
        model_id: str,
        case_ids: Sequence[str],
        memory_access: MemoryAccess,
        attempt_offset: int,
    ) -> RolloutBatch:
        if self.execute_acquisition is None:
            raise RuntimeError("ALFWorld paired AWT acquisition executor is not configured")
        return self.execute_acquisition(
            model_id, tuple(case_ids), memory_access, attempt_offset
        )

    @staticmethod
    def acquisition_rewards(rollout: RolloutBatch) -> tuple[float, ...]:
        return tuple(float(passed) for passed in rollout.outcomes.passed)

    def carry_memory(self, carry: MemoryCarry) -> None:
        self.apply_memory_carry(carry)
