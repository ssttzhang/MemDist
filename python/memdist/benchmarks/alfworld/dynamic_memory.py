"""Experimental variable-count ALFWorld Memory selection.

The production ALFWorld profile remains fixed top-3.  This module is loaded only
when the campaign explicitly requests the dynamic-Memory experiment.
"""

from __future__ import annotations

from types import ModuleType

from memdist.benchmarks.dynamic_memory import (
    dynamic_selection_policy,
    enable_group_aware_dynamic_memory,
    within_best_margin,
)

__all__ = ["dynamic_selection_policy", "enable_dynamic_memory", "within_best_margin"]


def enable_dynamic_memory(runner: ModuleType, *, score_margin: float) -> None:
    """Patch one loaded ALFWorld runner to select 0--5 confident memories.

    The existing selector still owns relevance filtering and fused similarity/Q
    ranking.  No candidate means zero.  Otherwise the best candidate is always
    retained, together with up to four candidates whose fused score is within
    ``score_margin`` of the best.
    """

    enable_group_aware_dynamic_memory(
        runner,
        experiment_yaml_type="ALFWorldHybridExperimentYaml",
        score_margin=score_margin,
    )
