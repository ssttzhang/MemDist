from __future__ import annotations

import sqlite3
from pathlib import Path

from memdist.benchmarks.webshop.report import rollout_batch


def _episode(case_id: str, *, success: bool, score: float) -> dict[str, object]:
    return {
        "outcome": {
            "failure_class": "success" if success else "effective_failure",
            "task_status": "pass" if success else "fail",
            "per_case_results": [{"case_id": case_id, "status": "pass" if success else "fail"}],
            "task_metrics": {"success": float(success), "task_score": score},
        }
    }


def test_webshop_report_uses_binary_success_and_reports_partial_score_only() -> None:
    cases = ("webshop:valid:0001", "webshop:valid:0002")
    batch = rollout_batch(
        {
            "episode_results": [
                _episode(cases[1], success=False, score=0.8),
                _episode(cases[0], success=True, score=1.0),
            ]
        },
        cases,
    )

    assert batch.outcomes.passed == (True, False)
    assert batch.outcomes.successes == 1
    assert batch.metrics["task_score"] == 0.9
    assert batch.metrics["task_scores"] == (1.0, 0.8)


def test_webshop_invalid_policy_response_is_a_binary_failure(tmp_path: Path) -> None:
    database = tmp_path / "events.sqlite"
    connection = sqlite3.connect(database)
    try:
        connection.execute("CREATE TABLE episodes(episode_id TEXT, episode_index INTEGER)")
        connection.execute(
            "INSERT INTO episodes VALUES (?, ?)",
            ("episode-1", 0),
        )
        connection.commit()
    finally:
        connection.close()

    batch = rollout_batch(
        {
            "store_path": str(database),
            "episode_results": [
                {"episode_id": "episode-1", "status": "invalid_log", "outcome": None}
            ],
        },
        ("webshop:valid:0001",),
    )

    assert batch.outcomes.passed == (False,)
    assert batch.metrics["task_score"] == 0.0
