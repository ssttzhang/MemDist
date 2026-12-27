"""Optional ALFWorld final-selection Memory deduplication.

The paper ALFWorld-27B recipe applied this benchmark-local rule after the
native selector had ranked its final Memory IDs and immediately before the
fixed-template injector rendered them.  The first selected item for each
``(suite_id, instance_id)`` provenance and each exact renderable text is kept.
Later duplicates are dropped in selection order and are not backfilled.

Recall, selection scores, Q learning, Memory formation and rendering remain
owned by their existing components.  Call :func:`deduplicate_profile` only for
an explicitly configured ALFWorld recipe; the default runner is unchanged.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from memrl.contracts.memory import MemorySelection
from memrl.memory.injector import FixedTemplateInjector

_VALUE_PROFILE_IDS = {"memrl_value_v1", "group_aware_memrl_value_v2"}


class FinalSelectionDedupInjector:
    """Remove source/renderable duplicates before delegating to the injector."""

    def __init__(self, inner: FixedTemplateInjector) -> None:
        self._inner = inner

    @property
    def config(self) -> Any:
        return self._inner.config

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def render(
        self,
        selection: MemorySelection,
        memory_view: Any,
        budget: Any,
        context: Any,
    ) -> Any:
        entries = {str(entry.memory_id): entry for entry in memory_view.entries}
        seen_sources: set[tuple[str, str]] = set()
        seen_renderables: set[str] = set()
        kept: list[Any] = []
        dropped: list[dict[str, Any]] = []

        for memory_id in selection.selected:
            key = str(memory_id)
            try:
                entry = entries[key]
            except KeyError as exc:
                raise ValueError(
                    f"selected ALFWorld Memory is absent from its view: {key}"
                ) from exc
            renderable = self._inner._text_source.get(entry.renderable_view_ref).decode("utf-8")
            source = (str(entry.provenance.suite_id), str(entry.provenance.instance_id))
            duplicate_source = source in seen_sources
            duplicate_renderable = renderable in seen_renderables
            if duplicate_source or duplicate_renderable:
                dropped.append(
                    {
                        "memory_id": key,
                        "duplicate_source": duplicate_source,
                        "duplicate_renderable": duplicate_renderable,
                    }
                )
            else:
                kept.append(memory_id)
            seen_sources.add(source)
            seen_renderables.add(renderable)

        effective = selection.model_copy(
            update={
                "selected": kept,
                "scores": {
                    str(memory_id): selection.scores[str(memory_id)]
                    for memory_id in kept
                    if str(memory_id) in selection.scores
                },
                "null_action": not kept,
            }
        )
        rendered = self._inner.render(effective, memory_view, budget, context)
        return rendered.model_copy(
            update={
                "injection_audit": {
                    **rendered.injection_audit,
                    "alfworld_final_selection_dedup": {
                        "schema": "alfworld_final_selection_dedup/v1",
                        "original_selected_ids": [str(item) for item in selection.selected],
                        "effective_selected_ids": [str(item) for item in kept],
                        "injector_memory_ids": list(rendered.memory_ids),
                        "dropped": dropped,
                    },
                }
            }
        )


def deduplicate_profile(profile: Any) -> Any:
    """Wrap one ALFWorld value profile without altering its other components."""

    if profile.profile_id not in _VALUE_PROFILE_IDS:
        return profile
    if not isinstance(profile.injector, FixedTemplateInjector):
        raise TypeError("ALFWorld final-selection dedup requires FixedTemplateInjector")
    profile = dataclasses.replace(
        profile,
        injector=FinalSelectionDedupInjector(profile.injector),
    )
    profile.validate()
    return profile
