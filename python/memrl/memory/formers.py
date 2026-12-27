"""Deterministic built-in raw and generic episode Memory formers."""

from __future__ import annotations

from collections.abc import Sequence

from memrl.contracts.memory import (
    MemoryDraft,
    PipelineContext,
)
from memrl.contracts.runtime import RuntimeEvent
from memrl.domain.base import canonical_json
from memrl.domain.memory import MemoryKind
from memrl.domain.outcome import OutcomeObservation, TaskStatus


class RawTrajectoryFormer:
    """Archive the full trajectory verbatim as one memory.

    ``payload_text`` / ``renderable_text`` are canonical JSON lines of the
    runtime events (kind + payload, sorted keys); ``searchable_text`` is the
    decision-point query text (the intent). Fail-closed: non-JSON-safe
    event payloads raise instead of being silently dropped.
    """

    component_id = "raw_trajectory_v1"

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        lines = [
            canonical_json({"kind": event.kind.value, "payload": event.payload})
            for event in trajectory
        ]
        payload_text = "\n".join(lines)
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=payload_text,
                searchable_text=context.query_text,
                renderable_text=payload_text,
            )
        ]

class EpisodeCapsuleFormer:
    """Deterministic rule-based episode capsule (no LLM).

    Fixed-format summary of the episode outcome and trajectory shape. The
    same inputs always produce byte-identical text.
    """

    component_id = "episode_capsule_v1"

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        total = len(outcome.per_case_results)
        passed = sum(1 for c in outcome.per_case_results if c.status is TaskStatus.PASS)
        capsule = (
            f"episode: {context.episode_id}\n"
            f"query: {context.query_text}\n"
            f"task_status: {outcome.task_status.value}\n"
            f"failure_class: {outcome.failure_class.value}\n"
            f"cases_passed: {passed}/{total}\n"
            f"runtime_events: {len(trajectory)}"
        )
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=capsule,
                searchable_text=context.query_text,
                renderable_text=capsule,
            )
        ]
