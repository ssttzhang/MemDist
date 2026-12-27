import pytest

from memdist.benchmarks.evaluation import aggregate_evaluation_batches
from memdist.contracts import CaseOutcomes, RolloutBatch
from memdist.core.workflow import binary_headroom_acceptance


def _batch(passed: tuple[bool, ...], scores: tuple[float, ...] = ()) -> RolloutBatch:
    metrics = {"task_scores": scores} if scores else {}
    return RolloutBatch(
        outcomes=CaseOutcomes(case_ids=("a", "b", "c"), passed=passed),
        metrics=metrics,
    )


def test_three_seed_aggregation_reports_mean_and_each_seed() -> None:
    result = aggregate_evaluation_batches(
        (
            _batch((True, False, True), (1.0, 0.0, 0.6)),
            _batch((True, True, False), (0.8, 0.5, 0.0)),
            _batch((False, True, True), (0.0, 1.0, 0.9)),
        )
    )

    assert result.outcomes.passed == (True, True, True)
    assert result.metrics["replicate_successes"] == (2, 2, 2)
    assert result.metrics["mean_successes"] == 2.0
    assert result.metrics["mean_success_rate"] == 2 / 3
    assert result.metrics["replicate_task_scores"] == pytest.approx(
        (1.6 / 3, 1.3 / 3, 1.9 / 3)
    )
    assert result.metrics["task_score"] == pytest.approx(4.8 / 9)


def test_binary_acceptance_uses_all_case_seed_observations() -> None:
    base = aggregate_evaluation_batches(
        (
            _batch((False, False, False)),
            _batch((False, False, False)),
            _batch((False, False, False)),
        )
    )
    candidate = aggregate_evaluation_batches(
        (
            _batch((True, False, False)),
            _batch((False, False, False)),
            _batch((False, False, False)),
        )
    )

    decision = binary_headroom_acceptance(base, candidate, denominator=10)

    assert decision.accepted
    assert decision.observed_total_success_gain == 1
    assert decision.observed_mean_success_gain == 1 / 3
