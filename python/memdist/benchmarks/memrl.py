"""Raw result returned by the shared MemRL execution layer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MemRLBatchResult:
    """Infrastructure output before a benchmark interprets task success."""

    run: Mapping[str, object]
    runs: tuple[Mapping[str, object], ...] = ()
    trajectories: tuple[object, ...] = ()
    metrics: Mapping[str, object] = field(default_factory=dict)
    memory_entries: int | None = None

    @property
    def all_runs(self) -> tuple[Mapping[str, object], ...]:
        return self.runs or (self.run,)
