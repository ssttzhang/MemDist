"""Terminal reward mapping (architecture section 12).

The reward mapper is a deterministic pure function of the classified
``OutcomeObservation``. Default semantics map success to ``+1``, effective
failure to ``-1``, and infrastructure errors to ``None`` — they must never
produce reward, credit, utility or memory mutations by construction.
"""

from __future__ import annotations

from typing import Literal

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.outcome import FailureClass, OutcomeObservation
from memrl.engine.errors import EngineError


class TerminalRewardConfig(StrictModel):
    """Scalar rewards for the two reward-bearing terminal classes."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    success_reward: float = 1.0
    effective_failure_reward: float = -1.0


class TerminalRewardMapper:
    """Map a classified outcome to a scalar reward (or None for infra)."""

    component_id = "terminal_reward_v1"

    def __init__(self, config: TerminalRewardConfig | None = None) -> None:
        self._config = config if config is not None else TerminalRewardConfig()

    @property
    def config(self) -> TerminalRewardConfig:
        return self._config

    def reward(self, outcome: OutcomeObservation) -> float | None:
        """Return the terminal reward; ``None`` means "no learning signal".

        ``INFRASTRUCTURE_ERROR`` returns ``None`` regardless of task status:
        an environment/NPU/API fault is not evidence about the agent and can
        never flow into credit or utility updates.
        """
        failure_class = outcome.failure_class
        if failure_class is FailureClass.SUCCESS:
            return self._config.success_reward
        if failure_class is FailureClass.EFFECTIVE_FAILURE:
            return self._config.effective_failure_reward
        if failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            return None
        raise EngineError(f"unknown failure class: {failure_class!r}")
