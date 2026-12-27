"""The small set of parameters used by the MemDist algorithm itself."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from memdist.contracts.base import StrictModel
from memdist.core import MAX_DISCOVERY_EPOCHS, MAX_OUTERS, STUDENT_CHECK_EPOCHS
from memdist.core.acceptance import (
    STUDENT_HEADROOM_DENOMINATOR,
    TEACHER_HEADROOM_DENOMINATOR,
)


class DiscoveryConfig(StrictModel):
    epochs: Literal[8] = MAX_DISCOVERY_EPOCHS
    cases_per_epoch: int = Field(default=512, gt=0)
    episode_batch_size: int = Field(default=64, gt=0)
    task_description_groups: int = Field(default=5, gt=0)
    selected_memories: int = Field(
        default=5,
        gt=0,
        description="Maximum number of dynamically selected memories per decision",
    )
    q_init: float = 0.0
    alpha: float = 0.3
    lambda_weight: float = 0.5


class AcquisitionConfig(StrictModel):
    cases: int = Field(default=512, gt=0)
    strategy: Literal["target2"] = "target2"
    success_only: Literal[True] = True
    initial_attempts: Literal[5] = 5
    max_attempts: Literal[10] = 10
    target_diverse_per_case: Literal[2] = 2
    min_diverse_distance: Literal[0.1] = 0.1


class MemDistConfig(StrictModel):
    """Environment-independent dynamic-Memory pass@k configuration.

    Model serving, prompts, paths, checkpoints, dataset manifests and
    benchmark-specific Memory carry/pruning belong to their adapters or run
    configuration, not to the algorithm.
    """

    max_outers: Literal[10] = MAX_OUTERS
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    acquisition: AcquisitionConfig = Field(default_factory=AcquisitionConfig)

    @property
    def teacher_look_epochs(self) -> tuple[int, ...]:
        return tuple(range(5, MAX_DISCOVERY_EPOCHS + 1))

    @property
    def teacher_headroom_denominator(self) -> int:
        return TEACHER_HEADROOM_DENOMINATOR

    @property
    def student_check_epochs(self) -> tuple[int, ...]:
        return STUDENT_CHECK_EPOCHS

    @property
    def student_headroom_denominator(self) -> int:
        return STUDENT_HEADROOM_DENOMINATOR
