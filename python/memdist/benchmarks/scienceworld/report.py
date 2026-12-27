"""Normalize a ScienceWorld MemRL run at the benchmark boundary."""

from __future__ import annotations

import math
from collections.abc import Mapping

from memdist.contracts import CaseOutcomes, RolloutBatch


def _native_rollout_batch(
    run: Mapping[str, object],
    case_ids: tuple[str, ...],
    *,
    trajectories: tuple[object, ...] = (),
    memory_entries: int | None = None,
    metrics: Mapping[str, object] | None = None,
) -> RolloutBatch:
    """Preserve native signed scores and expose an affine score for the stock gate."""

    episodes = run.get("episode_results")
    if not isinstance(episodes, list) or len(episodes) != len(case_ids):
        raise ValueError("ScienceWorld report size differs from the requested cases")

    passed: dict[str, bool] = {}
    native_scores: dict[str, float] = {}
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError("malformed ScienceWorld episode result")
        if episode.get("status") == "infra_error":
            raise ValueError("ScienceWorld report contains an infrastructure outcome")
        outcome = episode.get("outcome")
        if not isinstance(outcome, dict) or outcome.get("failure_class") == "infrastructure_error":
            raise ValueError("ScienceWorld report contains an infrastructure or missing outcome")
        per_case = outcome.get("per_case_results")
        if (
            not isinstance(per_case, list)
            or len(per_case) != 1
            or not isinstance(per_case[0], dict)
        ):
            raise ValueError("ScienceWorld episode must contain one case result")
        row = per_case[0]
        case_id, status = row.get("case_id"), row.get("status")
        if not isinstance(case_id, str) or status not in {"pass", "fail"}:
            raise ValueError("ScienceWorld report has a malformed case result")
        if case_id in passed:
            raise ValueError(f"duplicate ScienceWorld case: {case_id}")
        task_metrics = outcome.get("task_metrics")
        score = task_metrics.get("task_score") if isinstance(task_metrics, dict) else None
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("ScienceWorld outcome has no numeric native task score")
        native = float(score)
        if not math.isfinite(native) or not -100.0 <= native <= 100.0:
            raise ValueError("ScienceWorld native task score must be within [-100, 100]")
        passed[case_id] = status == "pass"
        native_scores[case_id] = native

    if set(passed) != set(case_ids):
        raise ValueError("ScienceWorld report cases differ from the requested panel")
    ordered_native = tuple(native_scores[case_id] for case_id in case_ids)
    ordered_normalized = tuple(value / 100.0 for value in ordered_native)
    ordered_affine = tuple((value + 100.0) / 200.0 for value in ordered_native)
    report_metrics: dict[str, object] = dict(metrics or {})
    report_metrics.update(
        {
            # Existing paired_task_score_acceptance consumes this [0, 1] view.
            "task_scores": ordered_affine,
            "task_score": math.fsum(ordered_affine) / len(ordered_affine),
            "native_task_scores": ordered_native,
            "mean_native_task_score": math.fsum(ordered_native) / len(ordered_native),
            # AWT keeps the pilot's signed reward semantics rather than the gate view.
            "normalized_task_scores": ordered_normalized,
            "mean_normalized_task_score": (math.fsum(ordered_normalized) / len(ordered_normalized)),
        }
    )
    return RolloutBatch(
        outcomes=CaseOutcomes(
            case_ids=case_ids,
            passed=tuple(passed[case_id] for case_id in case_ids),
        ),
        trajectories=trajectories,
        metrics=report_metrics,
        memory_entries=memory_entries,
    )


__all__ = ["rollout_batch"]


from .paper_alignment import add_report_training_metrics
def rollout_batch(run, case_ids, **kwargs):
    batch = _native_rollout_batch(run, case_ids, **kwargs)
    return add_report_training_metrics(run, case_ids, batch)
