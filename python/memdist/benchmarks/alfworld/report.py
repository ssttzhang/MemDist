"""Normalize one ALFWorld MemRL report arm into per-case outcomes."""

from __future__ import annotations

from collections.abc import Mapping

from memdist.contracts import CaseOutcomes, RolloutBatch


def case_results(run: dict[str, object], *, expected_cases: int) -> tuple[dict[str, int], int]:
    episodes = run.get("episode_results")
    if not isinstance(episodes, list) or len(episodes) != expected_cases:
        raise ValueError(f"ALFWorld report does not contain exactly {expected_cases} episodes")
    rows: dict[str, int] = {}
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError("malformed ALFWorld episode result")
        outcome = episode.get("outcome")
        if not isinstance(outcome, dict) or outcome.get("failure_class") == "infrastructure_error":
            raise ValueError("ALFWorld report contains an invalid infrastructure outcome")
        per_case = outcome.get("per_case_results")
        if not isinstance(per_case, list) or len(per_case) != 1:
            raise ValueError("ALFWorld episode must contain one case result")
        row = per_case[0]
        if not isinstance(row, dict) or row.get("status") not in {"pass", "fail"}:
            raise ValueError("ALFWorld report has a malformed case status")
        case_id = str(row.get("case_id"))
        if case_id in rows:
            raise ValueError(f"duplicate ALFWorld case: {case_id}")
        rows[case_id] = int(row["status"] == "pass")
    return rows, sum(rows.values())


def ordered_outcomes(run: dict[str, object], case_ids: tuple[str, ...]) -> CaseOutcomes:
    rows, _ = case_results(run, expected_cases=len(case_ids))
    if set(rows) != set(case_ids):
        raise ValueError("ALFWorld report cases differ from the requested panel")
    return CaseOutcomes(
        case_ids=case_ids,
        passed=tuple(bool(rows[case_id]) for case_id in case_ids),
    )


def rollout_batch(
    run: Mapping[str, object],
    case_ids: tuple[str, ...],
    *,
    trajectories: tuple[object, ...] = (),
    metrics: Mapping[str, object] | None = None,
    memory_entries: int | None = None,
) -> RolloutBatch:
    """Interpret an ALFWorld MemRL run at the environment boundary."""

    return RolloutBatch(
        outcomes=ordered_outcomes(dict(run), case_ids),
        trajectories=trajectories,
        metrics={} if metrics is None else metrics,
        memory_entries=memory_entries,
    )
