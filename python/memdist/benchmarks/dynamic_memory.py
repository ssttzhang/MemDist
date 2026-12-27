"""Shared variable-count Memory selection for benchmark experiments."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import Any


def within_best_margin(
    selected: Sequence[Any], scores: Mapping[str, float], *, margin: float
) -> tuple[Any, ...]:
    """Keep ranked items no farther than ``margin`` below the best score."""

    if margin < 0.0:
        raise ValueError("margin must be non-negative")
    if not selected:
        return ()
    best = max(scores[str(memory_id)] for memory_id in selected)
    return tuple(
        memory_id
        for memory_id in selected
        if best - scores[str(memory_id)] <= margin
    )


def dynamic_selection_policy(selection: Any, *, score_margin: float) -> Any:
    """Wrap the real group-aware MemRL selector with the relative-score rule."""

    from memrl.contracts.memory import MemorySelection
    from memrl.memory.selection import GroupAwareMemRLValueSelectionPolicy

    class DynamicSelection(GroupAwareMemRLValueSelectionPolicy):
        def select(self, candidates: Any, context: Any) -> MemorySelection:
            ranked = super().select(candidates, context)
            if ranked.null_action:
                return ranked
            selected = within_best_margin(
                ranked.selected,
                ranked.scores,
                margin=score_margin,
            )
            scores = {
                str(memory_id): ranked.scores[str(memory_id)] for memory_id in selected
            }
            return MemorySelection(
                selected=list(selected),
                scores=scores,
                tie_breaks=ranked.tie_breaks,
                null_action=False,
            )

    return DynamicSelection(selection.config)


def enable_group_aware_dynamic_memory(
    runner: ModuleType,
    *,
    experiment_yaml_type: str,
    score_margin: float,
) -> None:
    """Patch one loaded runner to accept and apply variable 0--5 selection."""

    if score_margin < 0.0:
        raise ValueError("score_margin must be non-negative")

    from pydantic import Field

    from memrl.memory.selection import GroupAwareMemRLValueSelectionPolicy

    original_yaml_type = getattr(runner, experiment_yaml_type)
    original_memory_type = original_yaml_type.model_fields["memory"].annotation

    class DynamicMemorySpec(original_memory_type):  # type: ignore[misc, valid-type]
        top_k2: int = Field(default=5, ge=1, le=5)

    class DynamicExperimentYaml(original_yaml_type):  # type: ignore[misc, valid-type]
        memory: DynamicMemorySpec

    setattr(runner, experiment_yaml_type, DynamicExperimentYaml)
    original_profile_factory = runner.abc_profile_factory

    def dynamic_profile_factory(*positional: Any, **keywords: Any) -> Any:
        profile = original_profile_factory(*positional, **keywords)
        selection = profile.retriever.selection
        if not isinstance(selection, GroupAwareMemRLValueSelectionPolicy):
            return profile
        dynamic = dynamic_selection_policy(selection, score_margin=score_margin)
        profile = dataclasses.replace(
            profile,
            retriever=dataclasses.replace(profile.retriever, selection=dynamic),
        )
        profile.validate()
        return profile

    runner.abc_profile_factory = dynamic_profile_factory
