from __future__ import annotations

from dataclasses import dataclass

import pytest

from memdist.benchmarks.alfworld.injection_dedup import FinalSelectionDedupInjector
from memrl.contracts.memory import MemorySelection
from memrl.domain.memory import MemoryId
from memrl.memory.injector import FixedTemplateInjector, FixedTemplateInjectorConfig
from memrl.runners import alfworld as alfworld_runner
from tests.conftest import (
    DictTextSource,
    fake_hash,
    make_context,
    make_memory_entry,
    make_memory_view,
)


def _entry(memory_id: str, *, instance_id: str, text: str):
    entry = make_memory_entry(memory_id=memory_id, content=text)
    return entry.model_copy(
        update={
            "provenance": entry.provenance.model_copy(
                update={"suite_id": "alfworld", "instance_id": instance_id}
            )
        }
    )


def test_final_selection_dedup_preserves_order_and_does_not_backfill() -> None:
    entries = (
        _entry("m1", instance_id="case-a", text="first"),
        _entry("m2", instance_id="case-a", text="different text"),
        _entry("m3", instance_id="case-b", text="first"),
        _entry("m4", instance_id="case-c", text="last"),
    )
    source = DictTextSource(
        {
            fake_hash("renderable:first"): "same renderable",
            fake_hash("renderable:different text"): "unique but duplicate source",
            fake_hash("renderable:last"): "last renderable",
        }
    )
    inner = FixedTemplateInjector(
        text_source=source,
        config=FixedTemplateInjectorConfig(header="H", footer="F"),
    )
    selection = MemorySelection(
        selected=[MemoryId(f"m{index}") for index in range(1, 5)],
        scores={f"m{index}": float(5 - index) for index in range(1, 5)},
        tie_breaks=["original ranking"],
    )

    rendered = FinalSelectionDedupInjector(inner).render(
        selection,
        make_memory_view(entries=entries),
        None,
        make_context(),
    )

    assert rendered.memory_ids == ["m1", "m4"]
    assert rendered.injected_text == (
        "H\n\n[memory 1]\nsame renderable\n\n"
        "[memory 2]\nlast renderable\n\nF"
    )
    audit = rendered.injection_audit["alfworld_final_selection_dedup"]
    assert audit["original_selected_ids"] == ["m1", "m2", "m3", "m4"]
    assert audit["effective_selected_ids"] == ["m1", "m4"]
    assert audit["dropped"] == [
        {
            "memory_id": "m2",
            "duplicate_source": True,
            "duplicate_renderable": False,
        },
        {
            "memory_id": "m3",
            "duplicate_source": False,
            "duplicate_renderable": True,
        },
    ]


def test_plain_injector_keeps_duplicates_when_hook_is_not_enabled() -> None:
    entries = (
        _entry("m1", instance_id="same-case", text="same"),
        _entry("m2", instance_id="same-case", text="same"),
    )
    source = DictTextSource({fake_hash("renderable:same"): "same renderable"})
    injector = FixedTemplateInjector(text_source=source)

    rendered = injector.render(
        MemorySelection(selected=[MemoryId("m1"), MemoryId("m2")]),
        make_memory_view(entries=entries),
        None,
        make_context(),
    )

    assert rendered.memory_ids == ["m1", "m2"]
    assert "alfworld_final_selection_dedup" not in rendered.injection_audit


@dataclass(frozen=True)
class _Profile:
    profile_id: str
    injector: object

    def validate(self) -> None:
        pass


def test_runner_profile_factory_is_default_off_and_explicitly_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = DictTextSource({})
    profile = _Profile(
        profile_id="group_aware_memrl_value_v2",
        injector=FixedTemplateInjector(text_source=source),
    )
    monkeypatch.setattr(alfworld_runner, "abc_profile_factory", lambda *args, **kwargs: profile)
    monkeypatch.delenv("MEMDIST_ALFWORLD_MEMORY_DEDUPLICATE", raising=False)

    assert alfworld_runner.alfworld_profile_factory() is profile

    monkeypatch.setenv("MEMDIST_ALFWORLD_MEMORY_DEDUPLICATE", "1")
    enabled = alfworld_runner.alfworld_profile_factory()
    assert isinstance(enabled.injector, FinalSelectionDedupInjector)
    assert enabled.profile_id == profile.profile_id


def test_runner_profile_factory_rejects_ambiguous_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _Profile(profile_id="no_memory_v1", injector=object())
    monkeypatch.setattr(alfworld_runner, "abc_profile_factory", lambda *args, **kwargs: profile)
    monkeypatch.setenv("MEMDIST_ALFWORLD_MEMORY_DEDUPLICATE", "true")

    with pytest.raises(ValueError, match="must be 0 or 1"):
        alfworld_runner.alfworld_profile_factory()
