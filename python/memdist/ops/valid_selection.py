"""Operational Valid-peak selection around the unchanged campaign iterator.

This helper does not alter outer execution, acceptance, stopping, or the model
recorded by :class:`~memdist.core.outer_loop.CampaignStop`.  It records the
fixed Valid result already produced for each accepted student, keeps the first
model at the maximum score, and performs exactly one held-out evaluation on
that selected model after training has stopped.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from memdist.contracts import BenchmarkAdapter, ModelTrainer, RolloutBatch
from memdist.core.campaign import (
    AcquisitionStrategy,
    CampaignExecution,
    OuterExecution,
    run_campaign,
)
from memdist.core.outer_loop import CampaignStop, OuterResult, OuterState
from memdist.core.workflow import (
    AcceptanceEvaluator,
    acquire,
    binary_headroom_acceptance,
    final_test,
)


def _valid_score(adapter: BenchmarkAdapter, batch: RolloutBatch) -> tuple[str, float]:
    metrics = batch.metrics
    if adapter.suite_id == "alfworld":
        metric = "mean_success_rate"
        value = metrics.get(metric)
    elif adapter.suite_id == "webshop":
        metric = "mean_task_score"
        value = metrics.get(metric)
        if value is None:
            replicates = metrics.get("replicate_task_scores")
            if isinstance(replicates, Sequence) and not isinstance(replicates, (str, bytes)):
                if not replicates:
                    raise ValueError("WebShop Valid replicate_task_scores is empty")
                value = math.fsum(float(item) for item in replicates) / len(replicates)
            else:
                # Current three-replicate aggregation names this mean ``task_score``.
                value = metrics.get("task_score")
    else:
        raise ValueError(f"Valid-peak selection is unsupported for {adapter.suite_id!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"accepted student has no numeric Valid {metric}")
    score = float(value)
    if not math.isfinite(score):
        raise ValueError(f"accepted student Valid {metric} is not finite")
    return metric, score


def execute_valid_peak_campaign(
    state: OuterState,
    *,
    adapter: BenchmarkAdapter,
    trainer: ModelTrainer,
    on_outer: Callable[[OuterExecution], None] | None = None,
    on_selection: Callable[[dict[str, object]], None] | None = None,
    reuse_teacher_baseline: bool = True,
    acquisition_strategy: AcquisitionStrategy = acquire,
    acceptance_evaluator: AcceptanceEvaluator = binary_headroom_acceptance,
) -> tuple[CampaignExecution, dict[str, object]]:
    """Run every outer unchanged, then test the first highest-Valid student once."""

    initial_model_id = state.model_id
    selected_model_id = initial_model_id
    selected_valid: float | None = None
    selected_metric: str | None = None
    candidates: list[dict[str, object]] = []
    results: list[OuterResult] = []
    stop: CampaignStop | None = None

    for outer_index, execution in enumerate(
        run_campaign(
            state,
            adapter=adapter,
            trainer=trainer,
            reuse_teacher_baseline=reuse_teacher_baseline,
            acquisition_strategy=acquisition_strategy,
            acceptance_evaluator=acceptance_evaluator,
        ),
        start=1,
    ):
        if execution.result.outcome == "STUDENT_ACCEPTED":
            if not execution.student or not execution.student[-1].decision.accepted:
                raise ValueError("accepted outer has no accepted student Valid result")
            candidate_model_id = execution.result.promoted_model_id
            metric, score = _valid_score(adapter, execution.student[-1].candidate)
            is_selected = selected_valid is None or score > selected_valid
            candidates.append(
                {
                    "outer": outer_index,
                    "model_id": candidate_model_id,
                    "metric": metric,
                    "valid": score,
                    "selected_at_observation": is_selected,
                }
            )
            if is_selected:
                selected_model_id = candidate_model_id
                selected_valid = score
                selected_metric = metric
        if on_outer is not None:
            on_outer(execution)
        results.append(execution.result)
        if isinstance(execution.next_state, CampaignStop):
            stop = execution.next_state

    assert stop is not None
    selection: dict[str, object] = {
        "schema": "valid_peak_selection/v1",
        "policy": "valid_peak_first_on_tie",
        "initial_model_id": initial_model_id,
        "training_final_model_id": stop.final_model_id,
        "selected_model_id": selected_model_id,
        "selected_metric": selected_metric,
        "selected_valid": selected_valid,
        "accepted_candidates": candidates,
    }
    # Persisting selection before opening the sealed Test boundary preserves
    # the Valid-only decision even if terminal evaluation later fails.
    if on_selection is not None:
        on_selection(selection)
    terminal_test = final_test(adapter, model_id=selected_model_id)
    campaign = CampaignExecution(
        outer_results=tuple(results),
        stop=stop,
        final_test=terminal_test,
    )
    return campaign, selection
