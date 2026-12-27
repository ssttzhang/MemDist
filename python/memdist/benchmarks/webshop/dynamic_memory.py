"""Opt-in variable-count WebShop Memory selection."""

from __future__ import annotations

from types import ModuleType

from memdist.benchmarks.dynamic_memory import enable_group_aware_dynamic_memory


def enable_dynamic_memory(
    runner: ModuleType,
    *,
    score_margin: float,
    min_selected_count: int = 1,
) -> None:
    """Patch one loaded WebShop runner to select 0--5 confident memories."""

    # The historical GroupAware selector already selects at least one item
    # whenever its candidate pool is non-empty (top_k2 >= 1 and no final
    # combined-score floor).  Keep the WebShop-facing knob explicit, but do
    # not pass it to older MemRL/controller snapshots whose shared helper did
    # not yet expose this redundant argument.
    if min_selected_count != 1:
        raise ValueError("this compatibility wrapper supports min_selected_count=1 only")

    enable_group_aware_dynamic_memory(
        runner,
        experiment_yaml_type="WebShopExperimentYaml",
        score_margin=score_margin,
    )
