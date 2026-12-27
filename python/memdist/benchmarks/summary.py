"""Summarize a rollout or outer iteration for all four benchmarks."""

from __future__ import annotations

from memdist.contracts import RolloutBatch
from memdist.core.campaign import OuterExecution


def outer_summary(execution: OuterExecution) -> dict[str, object]:
    return {
        "outer": execution.next_state.outers_run
        if hasattr(execution.next_state, "outers_run")
        else execution.next_state.outer_iteration,
        "result": execution.result.model_dump(mode="json"),
        "discovery_successes": [run.outcomes.successes for run in execution.discovery],
        "acquisition": (
            None if execution.acquisition is None else dict(execution.acquisition.receipt)
        ),
        "teacher": [
            {
                **look.decision.model_dump(mode="json"),
                "base_metrics": (
                    None if look.measured_base is None else dict(look.measured_base.metrics)
                ),
                "memory_metrics": dict(look.memory.metrics),
            }
            for look in execution.teacher
        ],
        "student": [
            {
                **look.decision.model_dump(mode="json"),
                "candidate_metrics": dict(look.candidate.metrics),
            }
            for look in execution.student
        ],
    }


def rollout_summary(batch: RolloutBatch | None) -> dict[str, object] | None:
    if batch is None:
        return None
    outcomes = batch.outcomes
    return {
        "cases": outcomes.cases,
        "successes": outcomes.successes,
        "mean_successes": batch.metrics.get("mean_successes", outcomes.successes),
        "mean_success_rate": batch.metrics.get(
            "mean_success_rate", outcomes.successes / outcomes.cases
        ),
        "metrics": dict(batch.metrics),
    }
