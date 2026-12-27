"""Reuse an accepted student's control outcomes as the next teacher's baseline.

The teacher look compares two arms on the same control panel: arm A is the
current model without Memory, arm C is the same model with it.  Arm A is exactly
what an accepted student already measured when it passed its own gate, so
re-running it wastes compute and, worse, introduces drift.

In one run, three evaluations of the same model produced 130, 128 and 127
successes.  Sampling noise on a
140-case panel is large enough to swamp the two-or-three case margins the gate
decides on, so a paired comparison against a freshly re-rolled arm A can flip on
noise alone.

Reusing the outcomes removes that entirely: the baseline is carried algorithm
state rather than a new measurement.  The first outer has no baseline, so it
runs both arms.
"""

from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from memdist.contracts.acceptance import CaseOutcomes
from memdist.contracts.base import StrictModel

#: How a teacher look obtained its arm A.
#:
#: ``reuse_accepted_student`` is preferred wherever available;
#: ``measure_both_arms`` exists for the first outer of a campaign.
BaselineSource = Literal["reuse_accepted_student", "measure_both_arms"]


class TeacherArmPlan(StrictModel):
    """Which arms the next teacher look has to run."""

    baseline_source: BaselineSource
    run_arm_a: bool
    run_arm_c: Literal[True] = True

    @model_validator(mode="after")
    def _plan_is_coherent(self) -> TeacherArmPlan:
        reusing = self.baseline_source == "reuse_accepted_student"
        if reusing == self.run_arm_a:
            raise ValueError("arm A is run exactly when no baseline is reused")
        return self


def plan_teacher_arms(baseline: CaseOutcomes | None) -> TeacherArmPlan:
    """Decide whether the next teacher look must measure arm A itself."""

    if baseline is None:
        return TeacherArmPlan(baseline_source="measure_both_arms", run_arm_a=True)
    return TeacherArmPlan(baseline_source="reuse_accepted_student", run_arm_a=False)


def paired_baseline(baseline: CaseOutcomes, arm_c: CaseOutcomes) -> CaseOutcomes:
    """Return the reusable arm A aligned with a freshly measured arm C.

    Alignment is checked rather than assumed.  A baseline drawn from a different
    panel, or from the same panel in a different order, would silently turn a
    paired comparison into an unpaired one.
    """

    if baseline.case_ids != arm_c.case_ids:
        raise ValueError("reused baseline and arm C cover different or reordered panels")
    return baseline
