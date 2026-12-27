"""ScienceWorld's signed native score at the stock Memory-credit boundary."""

from __future__ import annotations

from collections.abc import Sequence

from memrl.contracts.memory import MemoryCredit, MemorySelection, PipelineContext
from memrl.contracts.runtime import RuntimeEvent
from memrl.domain.outcome import FailureClass, OutcomeObservation
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.learner import UniformCreditConfig, UniformInjectedCreditPolicy


class ScienceWorldScoreCreditPolicy(UniformInjectedCreditPolicy):
    """Adapt native [-100, 100] to the existing linear-credit input [0, 1].

    Only a private outcome copy is normalized. Evaluation, reports and AWT
    retain the native score and status. With the stock -1/+1 endpoints the
    delegated credit is native_score / 100, including partial progress.
    Selection, uniform weights, infra handling and Monte Carlo Q stay stock.
    """

    component_id = "scienceworld_task_score_credit_v1"

    def __init__(self, config: UniformCreditConfig | None = None) -> None:
        super().__init__(
            config if config is not None else UniformCreditConfig(reward_source="task_score_linear")
        )
        if self.config.reward_source != "task_score_linear":
            raise MemoryPipelineError("ScienceWorld score credit requires task_score_linear")

    def assign(
        self,
        selection: MemorySelection,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryCredit]:
        if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            return super().assign(selection, trajectory, outcome, context)
        score = outcome.task_metrics.get("task_score")
        if score is None or not -100.0 <= score <= 100.0:
            raise MemoryPipelineError("ScienceWorld task_score must be in [-100, 100]")
        credit_outcome = outcome.model_copy(
            update={"task_metrics": {**outcome.task_metrics, "task_score": (score + 100.0) / 200.0}}
        )
        return super().assign(selection, trajectory, credit_outcome, context)
