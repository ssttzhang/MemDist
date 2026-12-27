"""Paired WebShop checkpoint acceptance on the train-control task score."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from memdist.contracts import CaseOutcomes, PairedTally, RolloutBatch, tally
from memdist.contracts.base import StrictModel


class PairedTaskScoreDecision(StrictModel):
    """Decision and binary-success diagnostics for one paired score comparison."""

    accepted: bool
    acceptance_metric: Literal["paired_mean_task_score"] = "paired_mean_task_score"
    rule: Literal["candidate_recovers_at_least_score_headroom_fraction"] = (
        "candidate_recovers_at_least_score_headroom_fraction"
    )
    base_mean_task_score: float = Field(ge=0.0, le=1.0)
    candidate_mean_task_score: float = Field(ge=0.0, le=1.0)
    paired_mean_task_score_gain: float = Field(ge=-1.0, le=1.0)
    required_mean_task_score_gain: float = Field(ge=0.0, le=1.0)
    binary_success_veto: Literal[False] = False
    observed_net_success_gain: int
    tally: PairedTally


def _task_scores(batch: RolloutBatch) -> tuple[float, ...]:
    raw = batch.metrics.get("task_scores")
    if (
        not isinstance(raw, Sequence)
        or isinstance(raw, (str, bytes))
        or len(raw) != batch.outcomes.cases
    ):
        raise ValueError("score acceptance requires one task_score per paired case")
    scores: list[float] = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("WebShop task scores must be numeric")
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("WebShop task scores must be finite and bounded in [0, 1]")
        scores.append(score)
    return tuple(scores)


def paired_task_score_acceptance(
    base: CaseOutcomes | RolloutBatch,
    candidate: RolloutBatch,
    denominator: int,
) -> PairedTaskScoreDecision:
    """Accept score recovery of at least ``1 / denominator`` of base headroom.

    The score denominator is explicit: for a paired base mean ``b``, the
    required mean-score gain is ``(1 - b) / denominator``.  At the WebShop
    adapter's denominator of 20 this is a 5% recovery of remaining score
    headroom.  Binary success remains a paired diagnostic only because WebShop
    awards meaningful partial credit.  The comparison uses the unrounded
    ``math.fsum`` values; rounding is presentation-only.
    """

    if denominator <= 0:
        raise ValueError("WebShop score headroom denominator must be positive")
    if not isinstance(base, RolloutBatch):
        raise ValueError("WebShop score acceptance requires the paired base rollout metrics")
    paired = tally(base.outcomes, candidate.outcomes)
    base_scores = _task_scores(base)
    candidate_scores = _task_scores(candidate)
    deltas = tuple(
        candidate_score - base_score
        for base_score, candidate_score in zip(base_scores, candidate_scores, strict=True)
    )
    base_mean = math.fsum(base_scores) / len(base_scores)
    candidate_mean = math.fsum(candidate_scores) / len(candidate_scores)
    paired_mean_gain = math.fsum(deltas) / len(deltas)
    required_gain = (1.0 - base_mean) / denominator
    return PairedTaskScoreDecision(
        accepted=base_mean < 1.0
        and (
            paired_mean_gain >= required_gain
            or math.isclose(paired_mean_gain, required_gain, rel_tol=1e-12, abs_tol=1e-12)
        ),
        base_mean_task_score=base_mean,
        candidate_mean_task_score=candidate_mean,
        paired_mean_task_score_gain=paired_mean_gain,
        required_mean_task_score_gain=required_gain,
        observed_net_success_gain=paired.net_success_gain,
        tally=paired,
    )
