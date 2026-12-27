"""Shared three-seed validation aggregation for every benchmark."""

from __future__ import annotations

import math
from collections.abc import Sequence

from memdist.contracts import CaseOutcomes, RolloutBatch

EVALUATION_REPLICATES = 3


def aggregate_evaluation_batches(batches: Sequence[RolloutBatch]) -> RolloutBatch:
    """Average three identically ordered validation runs without hiding each run."""

    if len(batches) != EVALUATION_REPLICATES:
        raise ValueError(f"validation requires exactly {EVALUATION_REPLICATES} seed runs")
    case_ids = batches[0].outcomes.case_ids
    if any(batch.outcomes.case_ids != case_ids for batch in batches):
        raise ValueError("validation seed runs use different case order")
    pass_matrix = tuple(tuple(batch.outcomes.passed) for batch in batches)
    per_case_rates = tuple(
        math.fsum(float(row[index]) for row in pass_matrix) / len(pass_matrix)
        for index in range(len(case_ids))
    )
    replicate_successes = tuple(sum(row) for row in pass_matrix)
    metrics: dict[str, object] = {
        "validation_replicates": len(batches),
        "replicate_successes": replicate_successes,
        "replicate_success_rates": tuple(value / len(case_ids) for value in replicate_successes),
        "mean_successes": math.fsum(replicate_successes) / len(batches),
        "mean_success_rate": math.fsum(replicate_successes) / len(batches) / len(case_ids),
        "per_case_success_rates": per_case_rates,
    }
    task_score_rows = [batch.metrics.get("task_scores") for batch in batches]
    if all(
        isinstance(row, Sequence) and not isinstance(row, (str, bytes))
        and len(row) == len(case_ids)
        for row in task_score_rows
    ):
        score_matrix = tuple(tuple(float(value) for value in row) for row in task_score_rows)
        per_case_scores = tuple(
            math.fsum(row[index] for row in score_matrix) / len(score_matrix)
            for index in range(len(case_ids))
        )
        metrics.update({
            "task_scores": per_case_scores,
            "task_score": math.fsum(per_case_scores) / len(per_case_scores),
            "replicate_task_scores": tuple(
                math.fsum(row) / len(row) for row in score_matrix
            ),
        })
    return RolloutBatch(
        # Majority is retained only for the legacy per-case display. Acceptance
        # consumes the replicate means recorded above.
        outcomes=CaseOutcomes(
            case_ids=case_ids,
            passed=tuple(rate >= 0.5 for rate in per_case_rates),
        ),
        metrics=metrics,
        memory_entries=batches[0].memory_entries,
    )
