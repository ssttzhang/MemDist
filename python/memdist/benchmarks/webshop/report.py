"""Normalize one WebShop MemRL run for the benchmark-independent workflow."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from pathlib import Path

from memdist.contracts import CaseOutcomes, RolloutBatch


def rollout_batch(
    run: Mapping[str, object],
    case_ids: tuple[str, ...],
    *,
    trajectories: tuple[object, ...] = (),
    memory_entries: int | None = None,
    metrics: Mapping[str, object] | None = None,
) -> RolloutBatch:
    episodes = run.get("episode_results")
    if not isinstance(episodes, list) or len(episodes) != len(case_ids):
        raise ValueError("WebShop report size differs from the requested cases")

    episode_indices = _episode_indices(run)
    passed: dict[str, bool] = {}
    scores: dict[str, float] = {}
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError("malformed WebShop episode result")
        outcome = episode.get("outcome")
        if not isinstance(outcome, dict):
            if episode.get("status") != "invalid_log":
                raise ValueError("WebShop report contains an infrastructure failure")
            episode_id = episode.get("episode_id")
            episode_index = (
                episode_indices.get(episode_id) if isinstance(episode_id, str) else None
            )
            if episode_index is None or not 0 <= episode_index < len(case_ids):
                raise ValueError("WebShop invalid response is not bound to one requested case")
            case_id = case_ids[episode_index]
            if case_id in passed:
                raise ValueError("WebShop invalid response duplicates a requested case")
            passed[case_id] = False
            scores[case_id] = 0.0
            continue
        if outcome.get("failure_class") == "infrastructure_error":
            raise ValueError("WebShop report contains an infrastructure failure")
        per_case = outcome.get("per_case_results")
        if (
            not isinstance(per_case, list)
            or len(per_case) != 1
            or not isinstance(per_case[0], dict)
        ):
            raise ValueError("WebShop episode must contain one case result")
        row = per_case[0]
        case_id = row.get("case_id")
        status = row.get("status")
        if not isinstance(case_id, str) or status not in {"pass", "fail"}:
            raise ValueError("WebShop report has a malformed case result")
        if case_id in passed:
            raise ValueError(f"duplicate WebShop case: {case_id}")
        passed[case_id] = status == "pass"
        task_metrics = outcome.get("task_metrics")
        if isinstance(task_metrics, dict):
            scores[case_id] = float(task_metrics.get("task_score", float(status == "pass")))

    if set(passed) != set(case_ids):
        raise ValueError(
            "WebShop report cases differ from the requested panel: "
            f"expected={case_ids!r}, actual={tuple(passed)!r}"
        )
    ordered_scores = tuple(scores.get(case_id, float(passed[case_id])) for case_id in case_ids)
    report_metrics: dict[str, object] = dict(metrics or {})
    report_metrics.update(
        {
            "task_score": sum(ordered_scores) / len(ordered_scores),
            "task_scores": ordered_scores,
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


def _episode_indices(run: Mapping[str, object]) -> dict[str, int]:
    store_path = run.get("store_path")
    if not isinstance(store_path, str):
        return {}
    database = Path(store_path)
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro&immutable=1", uri=True)
    try:
        return {
            str(episode_id): int(episode_index)
            for episode_id, episode_index in connection.execute(
                "SELECT episode_id, episode_index FROM episodes"
            )
        }
    finally:
        connection.close()
