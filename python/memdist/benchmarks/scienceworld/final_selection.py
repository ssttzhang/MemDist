"""Select the first highest Control success rate without changing training."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from memdist.contracts import BenchmarkAdapter, ModelTrainer, RolloutBatch
from memdist.contracts.base import atomic_write_json
from memdist.core.campaign import CampaignExecution, OuterExecution, run_campaign
from memdist.core.outer_loop import CampaignStop, OuterState
from memdist.core.workflow import final_test


class ControlSuccessSelection:
    def __init__(self, path: Path, base_model_id: str, control_cases: int):
        self.path = path
        self.base_model_id = str(Path(base_model_id).resolve())
        self.selected_model_id = self.base_model_id
        self.control_cases = control_cases
        self.candidates: list[dict[str, object]] = [{
            "candidate_order": 0,
            "model_id": self.base_model_id,
            "control_successes": None,
            "control_episodes": None,
            "source": "base",
        }]
        self._publish()

    def _publish(self, training_final_model_id: str | None = None) -> None:
        selected = next(
            row for row in self.candidates if row["model_id"] == self.selected_model_id
        )
        atomic_write_json(self.path, {
            "selection_metric": "control_sr",
            "tie_break": "earlier_candidate",
            "selected_model_id": self.selected_model_id,
            "control_successes": selected["control_successes"],
            "control_episodes": selected["control_episodes"],
            "candidate_order": selected["candidate_order"],
            "candidates": self.candidates,
            "training_final_model_id": training_final_model_id,
        })

    def observe(self, model_id: str, batch: RolloutBatch, *, source: str) -> None:
        if source not in {"base", "student"}:
            raise ValueError(f"unknown Control candidate source: {source}")
        counts = batch.metrics.get("replicate_successes")
        if (
            batch.outcomes.cases != self.control_cases
            or not isinstance(counts, (tuple, list))
            or len(counts) != 3
            or any(type(value) is not int or not 0 <= value <= self.control_cases for value in counts)
        ):
            raise ValueError("ScienceWorld Control SR requires three complete native pass counts")
        successes = sum(counts)
        episodes = 3 * self.control_cases
        resolved_model_id = str(Path(model_id).resolve())
        if source == "base":
            if resolved_model_id != self.base_model_id:
                raise ValueError("Control base model differs from initial model")
            row = self.candidates[0]
            if row["control_successes"] is not None:
                return
            row["control_successes"] = successes
            row["control_episodes"] = episodes
        else:
            row = {
                "candidate_order": len(self.candidates),
                "model_id": resolved_model_id,
                "control_successes": successes,
                "control_episodes": episodes,
                "source": "student",
            }
            self.candidates.append(row)
        selected = next(
            candidate for candidate in self.candidates
            if candidate["model_id"] == self.selected_model_id
        )
        if selected["control_successes"] is None or successes > selected["control_successes"]:
            self.selected_model_id = resolved_model_id
        self._publish()

    def finish(self, training_final_model_id: str) -> None:
        self._publish(training_final_model_id)


def execute_success_peak_campaign(
    state: OuterState,
    *,
    tracker: ControlSuccessSelection,
    adapter: BenchmarkAdapter,
    trainer: ModelTrainer,
    on_outer: Callable[[OuterExecution], None],
    reuse_teacher_baseline: bool,
    acquisition_strategy: object,
    acceptance_evaluator: object,
) -> CampaignExecution:
    """Run the stock training iterator, then open Test for one SR-selected model."""
    results = []
    stop: CampaignStop | None = None
    for execution in run_campaign(
        state, adapter=adapter, trainer=trainer,
        reuse_teacher_baseline=reuse_teacher_baseline,
        acquisition_strategy=acquisition_strategy,
        acceptance_evaluator=acceptance_evaluator,
    ):
        on_outer(execution)
        results.append(execution.result)
        if isinstance(execution.next_state, CampaignStop):
            stop = execution.next_state
    assert stop is not None
    tracker.finish(stop.final_model_id)
    terminal = final_test(adapter, model_id=tracker.selected_model_id)
    return CampaignExecution(tuple(results), stop, terminal)
