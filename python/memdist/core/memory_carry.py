"""What crosses an outer boundary, and what must not.

A Memory bank is the only state that survives an outer iteration, so the rules
for carrying it forward decide whether later outers build on evidence or on
inherited bias.

Two distinct transitions exist:

* Inside one outer, a teacher look freezes the complete current bank.  Nothing is
  pruned or reset because the look measures the same model that earned the values.
* At an outer boundary, a configured fraction of the lowest-value bank is pruned and its
  value estimates are reset for the next discovery batch.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from memdist.contracts.base import StrictModel

#: Fraction of the lowest-value entries dropped at an outer boundary.
#:
#: Pruning is what stops a bank from growing monotonically into noise, and the
#: fraction is fixed rather than tuned so that a campaign cannot quietly become
#: more or less forgetful between outers.
PRUNE_FRACTION: float = 0.2

#: Utility policy of each projection.  ``preserve`` keeps value estimates for a
#: look at the same model; ``reset`` clears them when the model changes.
UtilityPolicy = Literal["preserve", "reset"]


def pruned_entry_count(source_entries: int, *, prune_fraction: float = PRUNE_FRACTION) -> int:
    """Entries removed by one projection.

    Floor, not round: rounding up would let a small bank lose an extra entry.
    """

    if source_entries < 0:
        raise ValueError("a Memory bank cannot hold a negative number of entries")
    if not 0.0 < prune_fraction < 1.0:
        raise ValueError("prune fraction must lie strictly between zero and one")
    return math.floor(prune_fraction * source_entries)


def retained_entry_count(source_entries: int, *, prune_fraction: float = PRUNE_FRACTION) -> int:
    return source_entries - pruned_entry_count(source_entries, prune_fraction=prune_fraction)


class MemoryProjection(StrictModel):
    """One Memory transition, with its value policy made explicit."""

    purpose: Literal["teacher_look", "outer_boundary"]
    source_entries: int = Field(ge=0)
    pruned_entries: int = Field(ge=0)
    retained_entries: int = Field(ge=0)
    prune_fraction: float = Field(default=PRUNE_FRACTION, gt=0.0, lt=1.0)
    utility_policy: UtilityPolicy
    reset_visit_counts: bool
    reset_retrieval_state: bool

    @model_validator(mode="after")
    def _projection_is_consistent(self) -> MemoryProjection:
        expected_pruned = (
            0
            if self.purpose == "teacher_look"
            else pruned_entry_count(
                self.source_entries, prune_fraction=self.prune_fraction
            )
        )
        if self.pruned_entries != expected_pruned:
            raise ValueError("pruned entry count disagrees with the projection purpose")
        if self.retained_entries != self.source_entries - self.pruned_entries:
            raise ValueError("retained and pruned entries do not account for the source bank")

        # The value policy is not a free choice; it follows from the purpose.
        if self.purpose == "teacher_look":
            if self.utility_policy != "preserve":
                raise ValueError("a teacher look measures the model that earned its utilities")
            if self.reset_visit_counts or self.reset_retrieval_state:
                raise ValueError("a teacher look does not reset retrieval bookkeeping")
        else:
            if self.utility_policy != "reset":
                raise ValueError("an outer boundary hands the bank to a different model")
            if not (self.reset_visit_counts and self.reset_retrieval_state):
                raise ValueError("an outer boundary resets all retrieval bookkeeping")
        return self


def project_for_teacher_look(source_entries: int) -> MemoryProjection:
    """Freeze the current bank unchanged for a paired teacher comparison."""

    return MemoryProjection(
        purpose="teacher_look",
        source_entries=source_entries,
        pruned_entries=0,
        retained_entries=source_entries,
        utility_policy="preserve",
        reset_visit_counts=False,
        reset_retrieval_state=False,
    )


def project_for_next_outer(
    source_entries: int, *, prune_fraction: float = PRUNE_FRACTION
) -> MemoryProjection:
    """Carry a bank across an outer boundary, dropping stale value estimates.

    Content survives so that hard-won episodes are not rediscovered, while every
    value estimate, visit count and retrieval state is cleared so the next outer
    earns its own credit.
    """

    pruned = pruned_entry_count(source_entries, prune_fraction=prune_fraction)
    return MemoryProjection(
        purpose="outer_boundary",
        source_entries=source_entries,
        pruned_entries=pruned,
        retained_entries=source_entries - pruned,
        prune_fraction=prune_fraction,
        utility_policy="reset",
        reset_visit_counts=True,
        reset_retrieval_state=True,
    )
