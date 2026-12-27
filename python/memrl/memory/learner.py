"""Built-in Learners: credit assignment and utility updates (architecture 9.5).

Credit and utility learning are two explicit stages. Invariants enforced
here:

- only memories in the (post-injection) selection receive credit;
- ``infrastructure_error`` outcomes produce no credit and no utility
  update — infrastructure faults never punish or reward memory;
- the Monte Carlo updater implements the paper terminal update
  ``Q <- Q + alpha * (reward - Q)`` (Equation 8) with the initial Q of new
  memories declared in config.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import fmean
from typing import Literal

from pydantic import Field

from memrl.contracts.memory import (
    MemoryCredit,
    MemorySelection,
    PipelineContext,
    UtilityCommand,
)
from memrl.contracts.runtime import RuntimeEvent
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.memory import MemoryId, UtilityEstimate
from memrl.domain.outcome import FailureClass, OutcomeObservation
from memrl.memory.defaults import DEFAULT_Q_INIT
from memrl.memory.errors import MemoryPipelineError


class NoOpCreditPolicy:
    """Assign no credit (profiles A and B)."""

    component_id = "noop_credit_v1"

    def assign(
        self,
        selection: MemorySelection,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryCredit]:
        return []


class UniformCreditConfig(StrictModel):
    """Reward mapping for valid outcomes; infra errors yield no credit."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    success_reward: float = 1.0
    failure_reward: float = -1.0
    reward_source: Literal["binary_success", "task_score_linear"] = "binary_success"


class UniformInjectedCreditPolicy:
    """Uniform credit over all actually injected memories (profile C v1).

    The engine must pass the *effective* selection (the memories that
    actually entered the prompt); every selected memory receives
    ``credit_weight = 1.0`` and the mapped episode reward.
    """

    component_id = "uniform_injected_credit_v1"

    def __init__(self, config: UniformCreditConfig | None = None) -> None:
        self._config = config if config is not None else UniformCreditConfig()

    @property
    def config(self) -> UniformCreditConfig:
        return self._config

    def assign(
        self,
        selection: MemorySelection,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryCredit]:
        if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            return []
        if self._config.reward_source == "task_score_linear":
            if "task_score" not in outcome.task_metrics:
                raise MemoryPipelineError("task_score_linear credit requires task_score")
            task_score = outcome.task_metrics["task_score"]
            if not 0.0 <= task_score <= 1.0:
                raise MemoryPipelineError("task_score must be in [0, 1]")
            reward = self._config.failure_reward + task_score * (
                self._config.success_reward - self._config.failure_reward
            )
        else:
            reward = (
                self._config.success_reward
                if outcome.failure_class is FailureClass.SUCCESS
                else self._config.failure_reward
            )
        return [
            MemoryCredit(
                memory_id=memory_id,
                credit_weight=1.0,
                reward_component=reward,
                reason="injected_uniform",
            )
            for memory_id in selection.selected
        ]


class NoOpUtilityUpdater:
    """Emit no utility commands (profiles A and B)."""

    component_id = "noop_utility_v1"

    def update(
        self,
        credits: Sequence[MemoryCredit],
        utility_view: Sequence[UtilityEstimate],
        context: PipelineContext,
    ) -> list[UtilityCommand]:
        return []


class MonteCarloUtilityConfig(StrictModel):
    """Terminal Monte Carlo utility update (paper Equation 8).

    ``initial_value`` is the declared initial Q for memories with no prior
    estimate. ``alpha`` in [0, 1]: 0 freezes Q, 1 makes Q the last reward.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    alpha: float = Field(default=0.1, ge=0.0, le=1.0)
    learner_id: str = Field(default="monte_carlo", min_length=1)
    learner_version: str = Field(default="v1", min_length=1)
    context_key: str = Field(default="global", min_length=1)
    initial_value: float = DEFAULT_Q_INIT
    new_memory_initialization: Literal["lazy_fixed", "bank_mean"] = "lazy_fixed"


class MonteCarloUtilityUpdater:
    """Terminal Monte Carlo update: ``Q <- Q + alpha * (reward - Q)``.

    The effective reward of a credit is ``credit_weight * reward_component``.
    Empty credit lists (including infra-error episodes) produce no commands.
    Duplicate credits for the same memory in one batch raise (fail-closed):
    one episode must not update one memory twice.
    """

    component_id = "monte_carlo_utility_v1"

    def __init__(self, config: MonteCarloUtilityConfig | None = None) -> None:
        self._config = config if config is not None else MonteCarloUtilityConfig()

    @property
    def config(self) -> MonteCarloUtilityConfig:
        return self._config

    def _current(
        self, utility_view: Sequence[UtilityEstimate], memory_id: str
    ) -> UtilityEstimate | None:
        cfg = self._config
        for estimate in utility_view:
            if (
                estimate.memory_id == memory_id
                and estimate.learner_id == cfg.learner_id
                and estimate.learner_version == cfg.learner_version
                and estimate.context_key == cfg.context_key
            ):
                return estimate
        return None

    def update(
        self,
        credits: Sequence[MemoryCredit],
        utility_view: Sequence[UtilityEstimate],
        context: PipelineContext,
    ) -> list[UtilityCommand]:
        cfg = self._config
        seen: set[str] = set()
        commands: list[UtilityCommand] = []
        for credit in credits:
            memory_id = str(credit.memory_id)
            if memory_id in seen:
                raise MemoryPipelineError(f"duplicate credit for memory {memory_id} in one batch")
            seen.add(memory_id)
            current = self._current(utility_view, memory_id)
            old_value = current.value if current is not None else cfg.initial_value
            reward = credit.credit_weight * credit.reward_component
            new_value = old_value + cfg.alpha * (reward - old_value)
            commands.append(
                UtilityCommand(
                    memory_id=MemoryId(memory_id),
                    learner_id=cfg.learner_id,
                    learner_version=cfg.learner_version,
                    context_key=cfg.context_key,
                    new_value=new_value,
                    increment_visits=1,
                )
            )
        return commands

    def initialize_new(
        self,
        memory_ids: Sequence[MemoryId],
        utility_view: Sequence[UtilityEstimate],
        context: PipelineContext,
    ) -> list[UtilityCommand]:
        """Persist visits=0 Q rows for new Memory under ``bank_mean``.

        The mean is computed from the immutable batch-start view for the same
        learner/version/context. This keeps synchronous batches independent of
        ordered commit position. An empty bank falls back to ``initial_value``.
        """
        del context
        cfg = self._config
        if cfg.new_memory_initialization != "bank_mean":
            return []
        values = [
            estimate.value
            for estimate in utility_view
            if estimate.learner_id == cfg.learner_id
            and estimate.learner_version == cfg.learner_version
            and estimate.context_key == cfg.context_key
        ]
        initial = fmean(values) if values else cfg.initial_value
        return [
            UtilityCommand(
                memory_id=memory_id,
                learner_id=cfg.learner_id,
                learner_version=cfg.learner_version,
                context_key=cfg.context_key,
                new_value=initial,
                increment_visits=0,
                state_json='{"initialization":"bank_mean"}',
            )
            for memory_id in memory_ids
        ]
