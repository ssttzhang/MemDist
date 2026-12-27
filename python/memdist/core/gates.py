"""Sequential gates for the teacher and the student.

Both gates share a shape: a fixed number of pre-registered looks, each comparing
two arms on the same control panel, stopping at the first acceptance.  What
differs is what a look costs and what it means.

Pre-registering the look epochs is what keeps this a gate rather than a search.
If checkpoints could be chosen after seeing their scores, the best of eight looks
would beat the panel by selection alone.
"""

from __future__ import annotations

from pydantic import Field, model_validator

from memdist.contracts.acceptance import CaseOutcomes, GateDecision
from memdist.contracts.base import StrictModel
from memdist.core import (
    FIRST_TEACHER_AUDIT_EPOCH,
    MAX_DISCOVERY_EPOCHS,
    STUDENT_CHECK_EPOCHS,
)
from memdist.core.acceptance import HeadroomGate, student_gate, teacher_gate

#: Epochs at which the teacher is looked at: from the first audit epoch through
#: the discovery budget, inclusive.
TEACHER_LOOK_EPOCHS: tuple[int, ...] = tuple(
    range(FIRST_TEACHER_AUDIT_EPOCH, MAX_DISCOVERY_EPOCHS + 1)
)


class GateLook(StrictModel):
    """One pre-registered comparison and its verdict."""

    look_index: int = Field(ge=1)
    epoch: int = Field(ge=1)
    decision: GateDecision
    terminal: bool

    @property
    def accepted(self) -> bool:
        return self.decision.accepted


class GateOutcome(StrictModel):
    """Result of running a sequence of looks until one accepts."""

    looks: tuple[GateLook, ...] = Field(min_length=1)
    accepted_at_epoch: int | None = None

    @model_validator(mode="after")
    def _outcome_matches_its_looks(self) -> GateOutcome:
        accepted = [look for look in self.looks if look.accepted]
        if len(accepted) > 1:
            raise ValueError("a sequential gate stops at its first acceptance")
        if accepted:
            if self.accepted_at_epoch != accepted[0].epoch:
                raise ValueError("accepted epoch disagrees with the accepting look")
            if accepted[0] is not self.looks[-1]:
                raise ValueError("no look may follow an acceptance")
        elif self.accepted_at_epoch is not None:
            raise ValueError("no look accepted, so no epoch may be recorded")
        return self

    @property
    def accepted(self) -> bool:
        return self.accepted_at_epoch is not None

    @property
    def looks_used(self) -> int:
        return len(self.looks)


def _run_sequence(
    *,
    gate: HeadroomGate,
    epochs: tuple[int, ...],
    arms: dict[int, tuple[CaseOutcomes, CaseOutcomes]],
) -> GateOutcome:
    if not epochs:
        raise ValueError("a gate needs at least one pre-registered look")
    looks: list[GateLook] = []
    for index, epoch in enumerate(epochs, start=1):
        if epoch not in arms:
            raise ValueError(f"no measured arms for pre-registered epoch {epoch}")
        base, candidate = arms[epoch]
        decision = gate.evaluate(base, candidate)
        looks.append(
            GateLook(
                look_index=index,
                epoch=epoch,
                decision=decision,
                terminal=epoch == epochs[-1],
            )
        )
        if decision.accepted:
            break
    return GateOutcome(
        looks=tuple(looks),
        accepted_at_epoch=looks[-1].epoch if looks[-1].accepted else None,
    )


def run_teacher_gate(
    arms: dict[int, tuple[CaseOutcomes, CaseOutcomes]],
) -> GateOutcome:
    """Look at the teacher from the first audit epoch until the budget runs out.

    Arm A is the model without Memory, arm C the same model with it, so the gate
    asks whether Memory helps rather than whether the model is good.
    """

    return _run_sequence(gate=teacher_gate(), epochs=TEACHER_LOOK_EPOCHS, arms=arms)


def run_student_gate(
    arms: dict[int, tuple[CaseOutcomes, CaseOutcomes]],
) -> GateOutcome:
    """Check the student at its pre-registered epochs.

    The first block trains five epochs before the first check, because a student
    checked earlier has not yet absorbed the trajectories it was given.
    """

    return _run_sequence(gate=student_gate(), epochs=STUDENT_CHECK_EPOCHS, arms=arms)
