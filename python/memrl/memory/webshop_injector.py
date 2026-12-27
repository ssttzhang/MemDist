"""WebShop-only display projection over immutable historical Memory payloads."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace

from memrl.contracts.memory import MemorySelection
from memrl.domain.memory import MemoryEntry
from memrl.memory.injector import FixedTemplateInjector
from memrl.memory.webshop_former import WEBSHOP_MEMORY_SCHEMA, render_failed_memory_facts


class WebShopFailureFactsInjector(FixedTemplateInjector):
    """Change failed-entry text only; retain selection, IDs, Q and token budgeting."""

    component_id = "webshop_failure_facts_injector_v1"

    def _entry_text(self, entries: Mapping[str, MemoryEntry], memory_id: str) -> str:
        original = super()._entry_text(entries, memory_id)
        entry = entries[memory_id]
        payload = json.loads(self._text_source.get(entry.payload_ref))
        if payload.get("schema") != WEBSHOP_MEMORY_SCHEMA:
            raise ValueError("WebShop failure projection requires a WebShop episode payload")
        if payload.get("success") is True:
            return original
        if payload.get("success") is not False:
            raise ValueError("WebShop failure projection requires explicit outcome")
        return render_failed_memory_facts(payload)


class WebShopSuccessOnlyInjector(FixedTemplateInjector):
    """Hide unsuccessful selected memories without changing the Memory bank.

    Filtering happens after selection, so an unsuccessful selected item is not
    replaced by a lower-ranked successful item.  Recall, selection scores, Q,
    stored payloads and stored renderable views remain unchanged.
    """

    component_id = "webshop_success_only_injector_v1"

    def render(self, selection, memory_view, budget, context):
        entries = self._entry_lookup(memory_view.entries)
        retained = []
        for memory_id in selection.selected:
            entry = entries[str(memory_id)]
            payload = json.loads(self._text_source.get(entry.payload_ref))
            if payload.get("schema") != WEBSHOP_MEMORY_SCHEMA:
                raise ValueError("WebShop success filter requires a WebShop episode payload")
            if not isinstance(payload.get("success"), bool):
                raise ValueError("WebShop success filter requires explicit outcome")
            if payload["success"]:
                retained.append(memory_id)
        filtered = MemorySelection(
            selected=retained,
            scores={
                str(memory_id): selection.scores[str(memory_id)]
                for memory_id in retained
                if str(memory_id) in selection.scores
            },
            null_action=not retained,
        )
        result = super().render(filtered, memory_view, budget, context)
        return result.model_copy(
            update={
                "injection_audit": {
                    "policy": self.component_id,
                    "selected_count": len(selection.selected),
                    "suppressed_unsuccessful_ids": [
                        str(memory_id)
                        for memory_id in selection.selected
                        if memory_id not in retained
                    ],
                    "backfilled": False,
                }
            }
        )


def project_successful_memories(profile):
    """Bind the historical WebShop success-only display projection."""
    injector = profile.injector
    if not isinstance(injector, FixedTemplateInjector):
        return profile  # no-Memory arm
    return replace(
        profile,
        injector=WebShopSuccessOnlyInjector(
            text_source=injector._text_source,
            entry_source=injector._entry_source,
            tokenizer=injector._tokenizer,
            config=injector.config,
        ),
    )


def project_failed_memories(profile):
    """Bind to an existing WebShop profile without changing generic factories."""
    injector = profile.injector
    if not isinstance(injector, FixedTemplateInjector):
        return profile  # no-Memory arm
    return replace(
        profile,
        injector=WebShopFailureFactsInjector(
            text_source=injector._text_source,
            entry_source=injector._entry_source,
            tokenizer=injector._tokenizer,
            config=injector.config,
        ),
    )
