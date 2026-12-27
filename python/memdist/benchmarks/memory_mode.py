"""Control memory writes during discovery and evaluation."""

from __future__ import annotations

from typing import Any, Literal

from memrl.contracts.task import RetrievalContextMetadataProvider, RetrievalQueryProvider

MemoryMode = Literal["mutable", "read_only", "disabled"]


class MemoryModeEnvironment:
    """Transparent EpisodeEnvironment proxy with an explicit mutation policy."""

    def __init__(self, environment: Any, mode: MemoryMode) -> None:
        self._environment = environment
        self.mode = mode

    def memory_mutable(self) -> bool:
        return self.mode == "mutable"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._environment, name)


class _RetrievalQueryMemoryModeEnvironment(MemoryModeEnvironment):
    """Memory-mode proxy that retains an underlying semantic query interface."""

    def retrieval_query_text(self) -> str:
        return self._environment.retrieval_query_text()


class _RetrievalMetadataMemoryModeEnvironment(MemoryModeEnvironment):
    """Memory-mode proxy that retains Task-owned Former metadata."""

    def retrieval_context_metadata(self) -> dict[str, Any]:
        return self._environment.retrieval_context_metadata()


class _RetrievalQueryMetadataMemoryModeEnvironment(
    _RetrievalQueryMemoryModeEnvironment,
    _RetrievalMetadataMemoryModeEnvironment,
):
    """Proxy retaining both optional retrieval interfaces."""


def memory_mode_environment(environment: Any, mode: MemoryMode) -> MemoryModeEnvironment:
    """Wrap one environment without inventing optional Task interfaces."""
    has_query = isinstance(environment, RetrievalQueryProvider)
    has_metadata = isinstance(environment, RetrievalContextMetadataProvider)
    if has_query and has_metadata:
        wrapper = _RetrievalQueryMetadataMemoryModeEnvironment
    elif has_query:
        wrapper = _RetrievalQueryMemoryModeEnvironment
    elif has_metadata:
        wrapper = _RetrievalMetadataMemoryModeEnvironment
    else:
        wrapper = MemoryModeEnvironment
    return wrapper(environment, mode)
