"""Minimal boundary between benchmark trajectories and model training."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from memdist.sft.native import NativeDecision


@dataclass(frozen=True)
class SFTMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class SFTExample:
    """One policy call after the benchmark wrapper has removed Memory."""

    context: tuple[SFTMessage, ...]
    target: str
    trajectory_id: str | None = None
    decision_index: int = 0
    native_messages: bool = False
    target_tool_calls: tuple[dict[str, Any], ...] = ()
    tools: tuple[dict[str, Any], ...] = ()
    source_memory_context_removed: bool = True


@dataclass(frozen=True)
class NativeSFTExample(SFTExample):
    """A native decision at the existing trainer port; no history flattening."""

    decision: NativeDecision | None = None

    def __post_init__(self) -> None:
        if self.decision is None:
            raise ValueError("native SFT example requires its policy decision")
        if self.context or self.target != (self.decision.target.content or ""):
            raise ValueError("native examples use their structured decision, not text context")
        if self.decision_index != self.decision.decision_index:
            raise ValueError("native example decision indices disagree")


@dataclass(frozen=True)
class TrainingCheckpoint:
    epoch: int
    model_id: str


@runtime_checkable
class ModelTrainer(Protocol):
    """Train one model and expose the pre-registered student checkpoints."""

    def train(
        self,
        *,
        base_model_id: str,
        examples: Sequence[SFTExample],
        checkpoint_epochs: Sequence[int],
    ) -> Iterator[TrainingCheckpoint]: ...
