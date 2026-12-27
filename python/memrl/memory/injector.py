"""Built-in Injectors: what the agent actually sees (architecture 9.4).

The injector renders the final memory context with a fixed template and a
real token budget: a deterministic ``Tokenizer`` abstraction counts tokens,
and entries are included in selection order only while the fully rendered
text fits the configured budget. The complete injected text (not just
memory IDs) is returned for persistence, and ``memory_ids`` records exactly
which memories actually entered the prompt — only those may receive credit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import Field

from memrl.contracts.memory import (
    InjectionBudget,
    MemorySelection,
    MemoryView,
    PipelineContext,
)
from memrl.contracts.runtime import MemoryContext, MemoryPromptLayout
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel
from memrl.domain.memory import MemoryEntry
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.index import BatchProjectionProvider

_REQUIRED_ENTRY_MIN_CHARS = 512
_TRUNCATION_MARKER = "\n[entry truncated to fit the exact Memory token budget]"


@runtime_checkable
class Tokenizer(Protocol):
    """Deterministic token counting for the memory injection budget."""

    def count_tokens(self, text: str) -> int: ...


class WhitespaceTokenizer:
    """Simple deterministic tokenizer: one whitespace-separated word = 1 token."""

    component_id = "whitespace_tokenizer_v1"

    def count_tokens(self, text: str) -> int:
        return len(text.split())


@runtime_checkable
class ArtifactTextSource(Protocol):
    """Read access to content-addressed artifacts (satisfied by the CAS)."""

    def get(self, sha256: str) -> bytes: ...


class FixedTemplateInjectorConfig(StrictModel):
    """Fixed template + token budget.

    ``max_tokens`` is a real tokenizer budget (None = unbounded). Normally,
    entries are included in selection order until one no longer fits.  With
    ``require_all_selected``, every selected ID remains present and entries
    receive the same deterministic character cap before exact token recount;
    the injector fails closed only when even the bounded mandatory prefixes
    cannot fit.
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    header: str = "Relevant past experience:"
    footer: str = "End of past experience."
    max_tokens: int | None = Field(default=None, gt=0)
    require_all_selected: bool = False


class NullInjector:
    """Inject nothing (profile A)."""

    component_id = "null_injector_v1"

    def render(
        self,
        selection: MemorySelection,
        memory_view: MemoryView,
        budget: InjectionBudget | None,
        context: PipelineContext,
    ) -> MemoryContext:
        return MemoryContext(injected_text="", memory_ids=[], token_count=0)


class FixedTemplateInjector:
    """Fixed-template renderer with a deterministic token budget."""

    component_id = "fixed_template_injector_v1"

    def __init__(
        self,
        *,
        text_source: ArtifactTextSource,
        entry_source: BatchProjectionProvider | None = None,
        tokenizer: Tokenizer | None = None,
        config: FixedTemplateInjectorConfig | None = None,
    ) -> None:
        self._text_source = text_source
        self._entry_source = entry_source
        self._tokenizer = tokenizer if tokenizer is not None else WhitespaceTokenizer()
        self._config = config if config is not None else FixedTemplateInjectorConfig()

    @property
    def config(self) -> FixedTemplateInjectorConfig:
        return self._config

    def _entry_text(
        self,
        entries: Mapping[str, MemoryEntry],
        memory_id: str,
    ) -> str:
        entry = entries.get(memory_id)
        if entry is not None:
            raw = self._text_source.get(entry.renderable_view_ref)
            return raw.decode("utf-8")
        raise MemoryPipelineError(f"selected memory not in view: {memory_id}")

    def _entry_lookup(self, entries: Sequence[MemoryEntry]) -> Mapping[str, MemoryEntry]:
        if self._entry_source is not None:
            return self._entry_source.memory_entry_lookup(entries)
        return {str(entry.memory_id): entry for entry in entries}

    def _render(self, header: str, blocks: list[str], footer: str) -> str:
        parts = [header, *blocks, footer]
        return "\n\n".join(parts)

    @staticmethod
    def _bounded_entry(text: str, cap: int) -> str:
        if len(text) <= cap:
            return text
        if cap <= len(_TRUNCATION_MARKER):
            return text[:cap]
        return text[: cap - len(_TRUNCATION_MARKER)].rstrip() + _TRUNCATION_MARKER

    def _render_all_selected(
        self,
        *,
        cfg: FixedTemplateInjectorConfig,
        texts: Sequence[str],
        max_tokens: int | None,
    ) -> tuple[str, int, list[str]]:
        def render_at(cap: int) -> tuple[str, int, list[str]]:
            bounded = [self._bounded_entry(text, cap) for text in texts]
            layout = MemoryPromptLayout(
                header=cfg.header,
                entry_texts=bounded,
                footer=cfg.footer,
            )
            rendered = layout.render()
            return rendered, self._tokenizer.count_tokens(rendered), bounded

        cap = max(len(text) for text in texts)
        rendered, token_count, bounded = render_at(cap)
        if max_tokens is None or token_count <= max_tokens:
            return rendered, token_count, bounded

        minimum_cap = min(_REQUIRED_ENTRY_MIN_CHARS, cap)
        minimum_rendered, minimum_count, minimum_bounded = render_at(minimum_cap)
        if minimum_count > max_tokens:
            raise MemoryPipelineError(
                "selected Memory mandatory prefixes exceed the exact injection token budget"
            )

        # Shrink every selected entry by the same character cap.  The served
        # tokenizer remains the authority: the final text is always recounted,
        # and the loop cannot return an over-budget context.
        while token_count > max_tokens:
            ratio = max_tokens / token_count
            next_cap = max(minimum_cap, int(cap * ratio * 0.95))
            if next_cap >= cap:
                next_cap = cap - 1
            cap = max(minimum_cap, next_cap)
            rendered, token_count, bounded = render_at(cap)
            if cap == minimum_cap and token_count > max_tokens:
                return minimum_rendered, minimum_count, minimum_bounded
        return rendered, token_count, bounded

    def render(
        self,
        selection: MemorySelection,
        memory_view: MemoryView,
        budget: InjectionBudget | None,
        context: PipelineContext,
    ) -> MemoryContext:
        if not selection.selected:
            return MemoryContext(injected_text="", memory_ids=[], token_count=0)
        cfg = self._config
        limits = [
            limit
            for limit in (cfg.max_tokens, budget.max_tokens if budget else None)
            if limit is not None
        ]
        effective_max_tokens = min(limits) if limits else None
        entry_lookup = self._entry_lookup(memory_view.entries)
        if cfg.require_all_selected:
            texts = [
                self._entry_text(entry_lookup, str(memory_id))
                for memory_id in selection.selected
            ]
            final_text, token_count, bounded_texts = self._render_all_selected(
                cfg=cfg,
                texts=texts,
                max_tokens=effective_max_tokens,
            )
            return MemoryContext(
                injected_text=final_text,
                memory_ids=[str(memory_id) for memory_id in selection.selected],
                token_count=token_count,
                prompt_layout=MemoryPromptLayout(
                    header=cfg.header,
                    entry_texts=bounded_texts,
                    footer=cfg.footer,
                ),
            )
        blocks: list[str] = []
        included: list[str] = []
        for memory_id in selection.selected:
            text = self._entry_text(entry_lookup, str(memory_id))
            candidate_blocks = [*blocks, f"[memory {len(blocks) + 1}]\n{text}"]
            rendered = self._render(cfg.header, candidate_blocks, cfg.footer)
            if (
                effective_max_tokens is not None
                and self._tokenizer.count_tokens(rendered) > effective_max_tokens
            ):
                break
            blocks = candidate_blocks
            included.append(str(memory_id))
        if not blocks:
            # Nothing fit the budget: inject nothing rather than a hollow
            # header/footer wrapper with zero memories inside.
            return MemoryContext(injected_text="", memory_ids=[], token_count=0)
        final_text = self._render(cfg.header, blocks, cfg.footer)
        return MemoryContext(
            injected_text=final_text,
            memory_ids=included,
            token_count=self._tokenizer.count_tokens(final_text),
            prompt_layout=MemoryPromptLayout(
                header=cfg.header,
                entry_texts=[
                    self._entry_text(entry_lookup, memory_id) for memory_id in included
                ],
                footer=cfg.footer,
            ),
        )
