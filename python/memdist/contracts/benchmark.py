"""Small boundary between the MemDist algorithm and one environment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from memdist.contracts.acceptance import CaseOutcomes
from memdist.contracts.sft import SFTExample

MemoryAccess = Literal["none", "read_only", "read_write"]
RolloutPurpose = Literal["discovery", "teacher", "acquisition", "student", "test"]


@dataclass(frozen=True)
class MemoryCarry:
    """How an environment must carry its Memory bank into the next outer."""

    source_entries: int
    retained_entries: int
    prune_fraction: float
    reset_utilities: bool
    reset_visit_counts: bool
    reset_retrieval_state: bool


@dataclass(frozen=True)
class RolloutBatch:
    """Normalized result returned by every environment wrapper.

    Binary headroom uses ``outcomes``. The WebShop acceptance callback instead
    consumes the paired per-case task scores in ``metrics``; these never weight SFT.
    """

    outcomes: CaseOutcomes
    trajectories: tuple[object, ...] = ()
    metrics: Mapping[str, object] = field(default_factory=dict)
    memory_entries: int | None = None


@runtime_checkable
class BenchmarkAdapter(Protocol):
    """Operations the algorithm runner asks an environment to perform."""

    @property
    def suite_id(self) -> str:
        """Stable human-readable environment name."""

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        """Return the train cases assigned to one outer iteration."""

    def development_cases(self) -> tuple[str, ...]:
        """Return the fixed panel used by teacher and student gates."""

    def test_cases(self) -> tuple[str, ...]:
        """Return the held-out cases evaluated once after the campaign."""

    @property
    def teacher_headroom_denominator(self) -> int:
        """Benchmark-specific denominator for the paired teacher gate."""

    @property
    def student_headroom_denominator(self) -> int:
        """Benchmark-specific denominator for the paired student gate."""

    @property
    def memory_prune_fraction(self) -> float:
        """Fraction of the lowest-value Memory entries removed between outers."""

    def rollout(
        self,
        *,
        model_id: str,
        case_ids: Sequence[str],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
    ) -> RolloutBatch:
        """Execute a batch and normalize its per-case success flags."""

    def to_sft_examples(self, trajectories: Sequence[object]) -> tuple[SFTExample, ...]:
        """Convert environment trajectories into examples consumed by the trainer."""

    def carry_memory(self, carry: MemoryCarry) -> None:
        """Apply pruning and resets before the next outer starts."""
