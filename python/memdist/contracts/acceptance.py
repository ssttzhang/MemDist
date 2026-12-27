"""Shared per-case success contract for the teacher and student gates.

Panel size and environment-specific metrics do not enter this contract.  Every
wrapper maps its official terminal result to one boolean success per case; the
core applies the same paired integer-headroom rule to those booleans.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import Field, model_validator

from memdist.contracts.base import StrictModel


class CaseOutcomes(StrictModel):
    """Per-case results of one arm on a fixed, ordered control panel.

    Outcomes are case-paired: two arms are only comparable when their
    ``case_ids`` match element-wise, which is what makes the integer net gain
    a meaningful quantity rather than a difference of two noisy rates.
    """

    case_ids: tuple[str, ...] = Field(min_length=1)
    passed: tuple[bool, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _outcomes_are_aligned(self) -> CaseOutcomes:
        if len(self.case_ids) != len(self.passed):
            raise ValueError("case identifiers and pass flags differ in length")
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("case outcomes repeat a case identifier")
        return self

    @property
    def cases(self) -> int:
        return len(self.case_ids)

    @property
    def successes(self) -> int:
        return sum(self.passed)


class PairedTally(StrictModel):
    """Contingency table of two arms over the same ordered panel."""

    cases: int = Field(ge=1)
    base_successes: int = Field(ge=0)
    candidate_successes: int = Field(ge=0)
    both_success: int = Field(ge=0)
    both_fail: int = Field(ge=0)
    base_only: int = Field(ge=0)
    candidate_only: int = Field(ge=0)

    @model_validator(mode="after")
    def _tally_is_consistent(self) -> PairedTally:
        if self.both_success + self.both_fail + self.base_only + self.candidate_only != self.cases:
            raise ValueError("paired tally cells do not sum to the panel size")
        if self.both_success + self.base_only != self.base_successes:
            raise ValueError("paired tally disagrees with the base successes")
        if self.both_success + self.candidate_only != self.candidate_successes:
            raise ValueError("paired tally disagrees with the candidate successes")
        return self

    @property
    def net_success_gain(self) -> int:
        return self.candidate_only - self.base_only


def tally(base: CaseOutcomes, candidate: CaseOutcomes) -> PairedTally:
    """Build the paired contingency table, refusing unpaired panels."""

    if base.case_ids != candidate.case_ids:
        raise ValueError("acceptance gates require identical, identically ordered panels")
    both_success = both_fail = base_only = candidate_only = 0
    for base_passed, candidate_passed in zip(base.passed, candidate.passed, strict=True):
        if base_passed and candidate_passed:
            both_success += 1
        elif base_passed:
            base_only += 1
        elif candidate_passed:
            candidate_only += 1
        else:
            both_fail += 1
    return PairedTally(
        cases=base.cases,
        base_successes=base.successes,
        candidate_successes=candidate.successes,
        both_success=both_success,
        both_fail=both_fail,
        base_only=base_only,
        candidate_only=candidate_only,
    )


class GateDecision(StrictModel):
    """Outcome of one acceptance evaluation."""

    accepted: bool
    observed_net_success_gain: int
    required_net_success_gain: int = Field(ge=0)
    tally: PairedTally

    @model_validator(mode="after")
    def _decision_matches_its_evidence(self) -> GateDecision:
        if self.observed_net_success_gain != self.tally.net_success_gain:
            raise ValueError("gate decision disagrees with its own paired tally")
        return self


@runtime_checkable
class AcceptanceGate(Protocol):
    """Decide whether a candidate replaces its base on the control panel."""

    def evaluate(self, base: CaseOutcomes, candidate: CaseOutcomes) -> GateDecision:
        """Compare two arms over one fixed, case-paired control panel."""
