"""The shared integer-headroom acceptance rule.

The rule is deliberately not a population-level statistical claim.  It asks a
finite question about a fixed panel: of the cases
the base model still fails, did the candidate convert enough of them?  Requiring
a fraction of the *remaining* failures rather than a fixed count means the bar
rises automatically as a model improves, which is what stops a saturating panel
from waving through noise.
"""

from __future__ import annotations

from pydantic import Field

from memdist.contracts.acceptance import CaseOutcomes, GateDecision, tally
from memdist.contracts.base import StrictModel


class ReplicatedGateDecision(StrictModel):
    """Binary headroom decision over all case-by-seed validation observations."""

    accepted: bool
    validation_replicates: int = Field(gt=1)
    cases_per_replicate: int = Field(gt=0)
    base_replicate_successes: tuple[int, ...]
    candidate_replicate_successes: tuple[int, ...]
    base_mean_successes: float
    candidate_mean_successes: float
    observed_mean_success_gain: float
    required_mean_success_gain: float
    observed_total_success_gain: int
    required_total_success_gain: int = Field(ge=0)


def replicated_headroom_decision(
    base: object, candidate: object, *, denominator: int
) -> ReplicatedGateDecision | None:
    """Return a three-seed decision when both batches carry aggregate evidence."""

    from memdist.contracts import RolloutBatch

    if not isinstance(base, RolloutBatch) or not isinstance(candidate, RolloutBatch):
        return None
    base_rows = base.metrics.get("replicate_successes")
    candidate_rows = candidate.metrics.get("replicate_successes")
    replicates = base.metrics.get("validation_replicates")
    if base_rows is None and candidate_rows is None and replicates is None:
        return None
    if (
        not isinstance(replicates, int)
        or replicates <= 1
        or candidate.metrics.get("validation_replicates") != replicates
        or not isinstance(base_rows, (tuple, list))
        or not isinstance(candidate_rows, (tuple, list))
        or len(base_rows) != replicates
        or len(candidate_rows) != replicates
        or not all(isinstance(value, int) for value in (*base_rows, *candidate_rows))
    ):
        raise ValueError("rep-seed validation metrics are malformed")
    cases = base.outcomes.cases
    if candidate.outcomes.case_ids != base.outcomes.case_ids:
        raise ValueError("validation seed runs use different panels")
    base_total = sum(base_rows)
    candidate_total = sum(candidate_rows)
    failures = replicates * cases - base_total
    required = required_net_success_gain(parent_failures=failures, denominator=denominator)
    observed = candidate_total - base_total
    return ReplicatedGateDecision(
        accepted=failures > 0 and observed >= required,
        validation_replicates=replicates,
        cases_per_replicate=cases,
        base_replicate_successes=tuple(base_rows),
        candidate_replicate_successes=tuple(candidate_rows),
        base_mean_successes=base_total / replicates,
        candidate_mean_successes=candidate_total / replicates,
        observed_mean_success_gain=observed / replicates,
        required_mean_success_gain=required / replicates,
        observed_total_success_gain=observed,
        required_total_success_gain=required,
    )

#: Teacher looks must convert one in ten remaining failures, students one in
#: twenty.  The teacher bar is stricter because a certified teacher only has to
#: prove that Memory helps at all, while a student must clear a bar it can reach
#: by distillation alone.
TEACHER_HEADROOM_DENOMINATOR = 10
STUDENT_HEADROOM_DENOMINATOR = 20


def required_net_success_gain(*, parent_failures: int, denominator: int) -> int:
    """Exact integer ``ceil(parent_failures / denominator)``.

    Integer arithmetic rather than ``math.ceil`` on a float, so the bar can never
    drift by one case through rounding.
    """

    if parent_failures < 0 or denominator <= 0:
        raise ValueError("invalid integer headroom requirement")
    return (parent_failures + denominator - 1) // denominator


class HeadroomGate(StrictModel):
    """Accept when a candidate contracts enough of the base model's headroom.

    Success is counted per case and compared pairwise, so the decision rests on
    which cases changed hands rather than on a difference of two rates.
    """

    denominator: int = Field(gt=0)

    def evaluate(self, base: CaseOutcomes, candidate: CaseOutcomes) -> GateDecision:
        paired = tally(base, candidate)
        parent_failures = paired.cases - paired.base_successes
        required = required_net_success_gain(
            parent_failures=parent_failures, denominator=self.denominator
        )
        # A saturated panel leaves no headroom: the requirement collapses to zero
        # and any candidate would clear it without improving anything.
        accepted = parent_failures > 0 and paired.net_success_gain >= required
        return GateDecision(
            accepted=accepted,
            observed_net_success_gain=paired.net_success_gain,
            required_net_success_gain=required,
            tally=paired,
        )


def teacher_gate() -> HeadroomGate:
    return HeadroomGate(denominator=TEACHER_HEADROOM_DENOMINATOR)


def student_gate() -> HeadroomGate:
    return HeadroomGate(denominator=STUDENT_HEADROOM_DENOMINATOR)
