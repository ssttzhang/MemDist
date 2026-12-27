"""The outer-loop state machine.

One campaign is at most :data:`MAX_OUTERS` outer iterations.  Each iteration
tries to turn a batch of discovery data into an improved student, and its outcome
decides what the next iteration starts from.

The machine is written as a pure transition function over an explicit state,
rather than as a driver that runs things.  Execution belongs to the benchmark
adapter and the surrounding runners; what belongs here is the decision about what
happens next, because that is the part whose correctness is argued in the paper
and audited afterwards.

Three outcomes end an outer iteration:

* the teacher never certifies, so no data is acquired and no model changes;
* a student is accepted, and the campaign advances onto it;
* every student check fails, and the campaign continues from the same model with
  the Memory bank carried forward.

The second and third both consume their data batch.  That is deliberate: reusing
a batch after a failure would let the campaign keep drawing on the same evidence
until it got the answer it wanted.

A campaign terminates early after two consecutive outers without an accepted
student.  The streak is part of :class:`OuterState`, rather than driver-local
state, so resuming from a persisted state preserves the stopping decision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from memdist.contracts.acceptance import CaseOutcomes
from memdist.contracts.base import StrictModel
from memdist.core import MAX_OUTERS
from memdist.core.memory_carry import PRUNE_FRACTION, project_for_next_outer

#: Why an outer iteration stopped.
#:
#: ``STOP_NO_TEACHER`` is not a failure of the algorithm.  It says the Memory
#: bank did not measurably help the teacher on this data, so distilling from it
#: would teach the student nothing the base model lacks.
OuterOutcome = Literal[
    "STUDENT_ACCEPTED",
    "STOP_NO_TEACHER",
    "STOP_NO_STUDENT",
]

#: Why a campaign stopped.
CampaignOutcome = Literal[
    "HORIZON_EXHAUSTED",
    "DATA_EXHAUSTED",
    "NO_IMPROVEMENT",
]

#: Number of consecutive outers without an accepted student before terminal test.
NO_IMPROVEMENT_PATIENCE = 2


class OuterState(StrictModel):
    """Everything the next outer iteration needs from its predecessors."""

    outer_iteration: int = Field(ge=0)
    campaign_max_outers: int = Field(default=MAX_OUTERS, ge=1, le=MAX_OUTERS)
    discovery_data_index: int = Field(ge=0)
    model_id: str = Field(min_length=1)
    memory_entries: int = Field(ge=0)
    accepted_updates: int = Field(default=0, ge=0)
    consecutive_no_improvement_outers: int = Field(default=0, ge=0)
    #: Per-case control outcomes of the current model, when they were produced by
    #: an accepted student.  Their presence is what lets the next teacher look
    #: skip re-running arm A.
    control_outcomes: CaseOutcomes | None = None

    @model_validator(mode="after")
    def _state_is_within_the_horizon(self) -> OuterState:
        if self.outer_iteration >= self.campaign_max_outers:
            raise ValueError("outer iteration is outside the pre-registered campaign horizon")
        if self.accepted_updates > self.outer_iteration:
            raise ValueError("a campaign cannot have accepted more students than outers run")
        if self.consecutive_no_improvement_outers > self.outer_iteration:
            raise ValueError("a no-improvement streak cannot exceed the outers already run")
        if self.consecutive_no_improvement_outers >= NO_IMPROVEMENT_PATIENCE:
            raise ValueError("a terminal no-improvement streak cannot be resumed")
        return self

    @property
    def is_final_outer(self) -> bool:
        return self.outer_iteration == self.campaign_max_outers - 1


class OuterResult(StrictModel):
    """What one outer iteration concluded."""

    outcome: OuterOutcome
    #: Checkpoint the outer promoted.  Equal to the incoming model unless a
    #: student was accepted.
    promoted_model_id: str = Field(min_length=1)
    #: Entries in the Memory bank when the outer ended, before any projection.
    memory_entries: int = Field(ge=0)
    #: Per-case control outcomes of an accepted student, if one was accepted.
    control_outcomes: CaseOutcomes | None = None

    @model_validator(mode="after")
    def _result_matches_its_outcome(self) -> OuterResult:
        accepted = self.outcome == "STUDENT_ACCEPTED"
        if accepted and self.control_outcomes is None:
            raise ValueError("an accepted student must publish its per-case control outcomes")
        if not accepted and self.control_outcomes is not None:
            raise ValueError("only an accepted student publishes control outcomes")
        return self


class CampaignStop(StrictModel):
    """Why no further outer iteration will run."""

    outcome: CampaignOutcome
    outers_run: int = Field(ge=1)
    accepted_updates: int = Field(ge=0)
    consecutive_no_improvement_outers: int = Field(ge=0)
    final_model_id: str = Field(min_length=1)
    final_memory_entries: int = Field(ge=0)


def initial_state(
    *,
    base_model_id: str,
    campaign_max_outers: int = MAX_OUTERS,
    discovery_data_index: int = 0,
) -> OuterState:
    """State of a campaign's first outer iteration.

    The first outer has no accepted parent, so it carries no control outcomes and
    must run both arms of its teacher look itself.
    """

    return OuterState(
        outer_iteration=0,
        campaign_max_outers=campaign_max_outers,
        discovery_data_index=discovery_data_index,
        model_id=base_model_id,
        memory_entries=0,
        accepted_updates=0,
        consecutive_no_improvement_outers=0,
        control_outcomes=None,
    )


def consumes_data_batch(outcome: OuterOutcome) -> bool:
    """Whether an outcome uses up its discovery data batch.

    Every outcome does.  Discovery ran either way, so the batch has been seen;
    letting an uncertified teacher re-draw the same batch would let the campaign
    mine one slice of data until it happened to certify.
    """

    return True


def carries_memory_forward(outcome: OuterOutcome) -> bool:
    """Whether the Memory bank survives into the next outer.

    It always does, including when the teacher never certified, because discovery
    still accumulated episodes that should remain available to later data batches.

    Certification decides whether Memory is good enough to distil *from*.  It does
    not decide whether the episodes are worth keeping.
    """

    return True


def advance(
    state: OuterState,
    result: OuterResult,
    *,
    prune_fraction: float = PRUNE_FRACTION,
) -> OuterState | CampaignStop:
    """Decide what follows one outer iteration.

    Returns the next state, or a stop when the campaign has run out of horizon.
    """

    if result.outcome == "STUDENT_ACCEPTED":
        if result.promoted_model_id == state.model_id:
            raise ValueError("an accepted student must differ from the model it replaces")
    elif result.promoted_model_id != state.model_id:
        raise ValueError("an outer that accepted no student cannot change the model")

    accepted = result.outcome == "STUDENT_ACCEPTED"
    accepted_updates = state.accepted_updates + (1 if accepted else 0)
    no_improvement_streak = (
        0 if accepted else state.consecutive_no_improvement_outers + 1
    )
    outers_run = state.outer_iteration + 1

    if no_improvement_streak >= NO_IMPROVEMENT_PATIENCE:
        return CampaignStop(
            outcome="NO_IMPROVEMENT",
            outers_run=outers_run,
            accepted_updates=accepted_updates,
            consecutive_no_improvement_outers=no_improvement_streak,
            final_model_id=result.promoted_model_id,
            final_memory_entries=result.memory_entries,
        )

    if state.is_final_outer:
        return CampaignStop(
            outcome="HORIZON_EXHAUSTED",
            outers_run=outers_run,
            accepted_updates=accepted_updates,
            consecutive_no_improvement_outers=no_improvement_streak,
            final_model_id=result.promoted_model_id,
            final_memory_entries=result.memory_entries,
        )

    if carries_memory_forward(result.outcome):
        memory_entries = project_for_next_outer(
            result.memory_entries, prune_fraction=prune_fraction
        ).retained_entries
    else:  # pragma: no cover - every outcome currently carries its bank
        memory_entries = state.memory_entries

    next_data_index = state.discovery_data_index + (1 if consumes_data_batch(result.outcome) else 0)

    return OuterState(
        outer_iteration=outers_run,
        campaign_max_outers=state.campaign_max_outers,
        discovery_data_index=next_data_index,
        model_id=result.promoted_model_id,
        memory_entries=memory_entries,
        accepted_updates=accepted_updates,
        consecutive_no_improvement_outers=no_improvement_streak,
        control_outcomes=(
            result.control_outcomes
            if result.outcome == "STUDENT_ACCEPTED"
            else state.control_outcomes
        ),
    )
