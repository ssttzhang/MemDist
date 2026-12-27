"""Shared score-margin selection on the existing group-aware MemRL ranking."""

import math

from memrl.contracts.memory import GroupedCandidateSet, MemorySelection, PipelineContext
from memrl.memory.selection import GroupAwareMemRLValueSelectionPolicy


class DynamicMemorySelectionPolicy(GroupAwareMemRLValueSelectionPolicy):
    component_id = "dynamic_memory_score_margin_selection_v1"

    def __init__(self, config, *, score_margin: float, min_selected_count: int = 0):
        super().__init__(config)
        if not math.isfinite(score_margin) or score_margin < 0:
            raise ValueError("score_margin must be finite and non-negative")
        if not 0 <= min_selected_count <= config.top_k2:
            raise ValueError("min_selected_count must be between zero and top_k2")
        self.score_margin = score_margin
        self.min_selected_count = min_selected_count

    def select(self, candidates: GroupedCandidateSet, context: PipelineContext) -> MemorySelection:
        ranked = super().select(candidates, context)
        if ranked.null_action:
            return ranked
        ordered = list(ranked.selected)
        best = max(ranked.scores[str(item)] for item in ordered)
        retained = [
            item for item in ordered if best - ranked.scores[str(item)] <= self.score_margin
        ]
        required = min(self.min_selected_count, len(ordered))
        if len(retained) < required:
            retained = ordered[:required]
        return MemorySelection(
            selected=retained,
            scores={str(item): ranked.scores[str(item)] for item in retained},
            tie_breaks=ranked.tie_breaks,
            rng_draws=ranked.rng_draws,
            null_action=not retained,
        )
