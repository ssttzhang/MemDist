"""WebShop adapter for the MemDist core.

WebShop differs from ALFWorld in what a good episode means, not in how episodes
are sliced into supervised decisions.  Its official adapter calls the model with
one user message that already serialises the recent history, exactly as
ALFWorld's SEED runtime does, so both share
``single_user_serialized_history_v1``.  The strict two-line ``Thought/Action``
protocol is an output format and does not affect that.

WebShop's partial task score is retained in paired case order.  The campaign
may opt into strict train-control score acceptance; binary success then remains
a reported diagnostic and does not veto a positive score decision.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from memdist.benchmarks.webshop.splits import WebshopCaseSelection
from memdist.contracts import MemoryAccess, MemoryCarry, RolloutBatch, RolloutPurpose, SFTExample

SUITE_ID = "webshop"

#: WebShop has no task-family taxonomy comparable to ALFWorld's six; goals are
#: distinguished by product, and the split manifest already isolates products
#: across roles.  One family keeps family-stratified accounting well defined
#: without inventing a taxonomy the benchmark does not have.
TASK_FAMILIES: tuple[str, ...] = (SUITE_ID,)

#: Fixed product-level split, sealed in
#: ``webshop_product_split_seed42_v1.json``: 5,441 train goals over 253 ASINs,
#: a 1,360-goal valid pool the 128-case panel is drawn from, and 109
#: product-unseen test goals.  The panel is fixed at 128 so that periodic
#: evaluation compares like with like across checkpoints.
CONTROL_PANEL_GOALS = 128
TRAIN_GOALS = 5441
VALID_GOALS = 1360
TEST_GOALS = 109
CATALOG_SIZE = TRAIN_GOALS + VALID_GOALS + TEST_GOALS
# WebShop evaluates a continuous official task score.  Both campaign decisions
# must therefore recover at least 5% of the score headroom that remains above
# the paired base mean.  The score evaluator consumes these denominators rather
# than using the core binary-success gate.
TEACHER_HEADROOM_DENOMINATOR = 20
STUDENT_HEADROOM_DENOMINATOR = 20
MEMORY_PRUNE_FRACTION = 0.2

#: The runtime places Memory before the actual policy input and introduces the
#: latter with this delimiter.  SFT must keep the suffix, not the Memory prefix.
CURRENT_STEP_MARKER = "CURRENT WEBSHOP STEP:\n"
MEMORY_MARKERS: tuple[str, ...] = ("Relevant retrieved Memory (historical experience only):\n",)

#: Case identifiers are ``webshop:<split>:<zero-padded goal index>``.
TRAIN_CASE_PREFIX = f"{SUITE_ID}:train:"


RolloutExecutor = Callable[[str, tuple[str, ...], MemoryAccess, RolloutPurpose], RolloutBatch]
AcquisitionExecutor = Callable[[str, tuple[str, ...], MemoryAccess, int], RolloutBatch]
SFTConverter = Callable[[Sequence[object]], tuple[SFTExample, ...]]
MemoryCarrier = Callable[[MemoryCarry], None]


@dataclass(frozen=True)
class WebshopAdapter:
    """Connect WebShop case selection and execution to the MemDist core."""

    discovery_batches: tuple[tuple[str, ...], ...]
    control_panel: tuple[str, ...]
    execute: RolloutExecutor
    convert_to_sft: SFTConverter
    apply_memory_carry: MemoryCarrier
    test_panel: tuple[str, ...] = ()
    external_test_panel: tuple[str, ...] = ()
    terminal_evaluation_split: Literal["valid", "test"] = "test"
    development_product_asins: tuple[str, ...] = ()
    excluded_train_product_asins: tuple[str, ...] = ()
    execute_acquisition: AcquisitionExecutor | None = None

    @classmethod
    def from_selection(
        cls,
        selection: WebshopCaseSelection,
        *,
        execute: RolloutExecutor,
        convert_to_sft: SFTConverter,
        apply_memory_carry: MemoryCarrier,
        terminal_validation: bool = False,
        execute_acquisition: AcquisitionExecutor | None = None,
    ) -> WebshopAdapter:
        return cls(
            discovery_batches=selection.discovery_batches,
            control_panel=selection.development_panel,
            execute=execute,
            convert_to_sft=convert_to_sft,
            apply_memory_carry=apply_memory_carry,
            test_panel=(
                selection.validation_cases if terminal_validation else selection.test_cases
            ),
            external_test_panel=(selection.test_cases if terminal_validation else ()),
            terminal_evaluation_split=("valid" if terminal_validation else "test"),
            development_product_asins=selection.development_product_asins,
            excluded_train_product_asins=selection.excluded_train_product_asins,
            execute_acquisition=execute_acquisition,
        )

    @property
    def suite_id(self) -> str:
        return SUITE_ID

    @staticmethod
    def case_task_family(case_id: str) -> str:
        parts = case_id.split(":")
        if len(parts) != 3 or parts[0] != SUITE_ID or not parts[2].isdigit():
            raise ValueError(f"malformed WebShop case ID: {case_id!r}")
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
            raise RuntimeError("WebShop paired AWT acquisition executor is not configured")
        return self.execute_acquisition(
            model_id, tuple(case_ids), memory_access, attempt_offset
        )

    @staticmethod
    def acquisition_rewards(rollout: RolloutBatch) -> tuple[float, ...]:
        scores = rollout.metrics.get("task_scores")
        if (
            not isinstance(scores, (tuple, list))
            or len(scores) != rollout.outcomes.cases
            or any(
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                for score in scores
            )
        ):
            raise ValueError("WebShop AWT requires finite per-case task_scores")
        return tuple(float(score) for score in scores)

    def carry_memory(self, carry: MemoryCarry) -> None:
        self.apply_memory_carry(carry)


class WebshopSFTContract:
    """Bind WebShop to the benchmark-independent SFT extractor."""

    @property
    def suite_id(self) -> str:
        return SUITE_ID

    @property
    def memory_markers(self) -> Sequence[str]:
        return MEMORY_MARKERS

    def strip_memory(self, content: str) -> tuple[str, bool]:
        if CURRENT_STEP_MARKER not in content:
            return content, False
        return content.split(CURRENT_STEP_MARKER, maxsplit=1)[1].lstrip(), True

    def assert_training_case(self, case_id: str) -> None:
        if not case_id.startswith(TRAIN_CASE_PREFIX):
            raise ValueError(f"{case_id!r} is not a WebShop train case")

    def case_task_family(self, case_id: str) -> str:
        return WebshopAdapter.case_task_family(case_id)

    def masked_assistant_turn_indices(
        self,
        *,
        finish_reason: str,
        assistant_contents: Sequence[str],
    ) -> tuple[int, ...]:
        if finish_reason == "invalid_action_format" and assistant_contents:
            return (len(assistant_contents) - 1,)
        return ()
