"""AutomationBench public-trajectory formation over the existing MemRL pipeline.

This module binds benchmark observations to stock storage, recall, selection,
credit, materialization and carryover; it implements no alternative Q algorithm.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from memdist.contracts import MemoryCarry
from memrl.contracts.memory import (
    MemoryDraft,
    MemoryReflectionPrompt,
    MemoryReflectionResult,
    MemorySelection,
    MemoryView,
    PipelineContext,
)
from memrl.contracts.runtime import MemoryContext
from memrl.domain.base import canonical_json
from memrl.domain.episode import Run
from memrl.domain.events import Event, EventType
from memrl.domain.memory import MemoryId, MemoryKind, MemoryProvenance
from memrl.domain.outcome import FailureClass, OutcomeObservation, TaskStatus
from memrl.engine.materialize import CommandMaterializer
from memrl.engine.runner import utility_commands_to_estimates
from memrl.experiment.memory_seed import (
    PrunedMemorySeedConfig,
    materialize_memory_projection_checkpoint,
)
from memrl.memory.dynamic_selection import DynamicMemorySelectionPolicy
from memrl.memory.embeddings import QueryEmbedder
from memrl.memory.errors import FormingError
from memrl.memory.index import ExactIndexConfig
from memrl.memory.injector import FixedTemplateInjectorConfig, Tokenizer
from memrl.memory.learner import MonteCarloUtilityConfig, UniformCreditConfig
from memrl.memory.profiles import group_aware_memrl_value_profile
from memrl.memory.recall import GroupAwareRecallConfig
from memrl.memory.selection import GroupAwareMemRLValueSelectionConfig
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.export import export_checkpoint
from memrl.storage.sqlite_store import SQLiteEventStore


class ReflectionBudgetExhausted(ValueError):
    """A measured reflection input/output budget prevents forming new Memory."""

    def __init__(self, reason: str, message: str = "Reflection budget exhausted") -> None:
        super().__init__(message)
        self.reason = reason


class ReflectionTransportTimeout(TimeoutError):
    """Reflection transport expired; keep native-score credit without new Memory."""

    reason = "transport_timeout"


@dataclasses.dataclass
class PreparedReflection:
    """Provider result awaiting the coordinator's ordered Memory transaction."""

    namespace: str
    episode_id: str
    prompt: MemoryReflectionPrompt
    reflected: str | None
    budget_error: ReflectionBudgetExhausted | None = None
    transport_error: ReflectionTransportTimeout | None = None


def observable_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy only model-visible OpenAI message fields, never native result fields."""
    result = []
    for message in messages:
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise FormingError(f"unsupported public message role: {role!r}")
        row = {
            key: message[key]
            for key in ("role", "content", "tool_calls", "tool_call_id", "name")
            if key in message
        }
        # Deep-copy and reject non-JSON objects, including hidden native state objects.
        result.append(json.loads(canonical_json(row)))
    if not any(m["role"] == "user" for m in result):
        raise FormingError("AutomationBench reflection requires an observed user request")
    return result


class AutomationBenchGroundedReflectiveFormer:
    component_id = "automationbench_grounded_reflective_former_v1"
    reflection_model_source = "experiment_model"
    reflection_failure_policy = "skip_memory"

    @staticmethod
    def _evidence(outcome: OutcomeObservation, context: PipelineContext) -> dict[str, Any]:
        score = float(outcome.task_metrics["task_score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise FormingError("AutomationBench aggregate score must be in [0, 1]")
        return {
            "task_name": str(context.metadata["task_name"]),
            "messages": observable_messages(context.metadata["messages"]),
            "aggregate_score": score,
        }

    def reflection_prompt(self, trajectory, outcome, context) -> MemoryReflectionPrompt:
        return MemoryReflectionPrompt(
            system_prompt=(
                "Write reusable workflow experience grounded only in the supplied "
                "observed user/system/assistant/tool messages and aggregate task score. "
                "Explain what was actually tried and observed, useful procedures, and "
                "uncertainties. A failed score does not identify which action caused failure. "
                "Do not invent hidden assertions, world state, correct identifiers, unseen "
                "policy, or successful actions. Historical records are not current task facts. "
                "Return a concise reflection; do not call tools."
            ),
            user_prompt="Observed AutomationBench episode:\n"
            + canonical_json(self._evidence(outcome, context)),
        )

    def form(self, trajectory, outcome, context) -> list[MemoryDraft]:
        return self._form(outcome, context, None)

    def form_reflected(self, trajectory, outcome, context, reflection) -> list[MemoryDraft]:
        if not reflection.final_text.strip():
            raise FormingError("empty AutomationBench reflection")
        return self._form(outcome, context, reflection.final_text.strip())

    def _form(self, outcome, context, reflection) -> list[MemoryDraft]:
        evidence = self._evidence(outcome, context)
        payload = {
            "episode_id": context.episode_id,
            "observed_episode": evidence,
            "reflection": reflection,
        }
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=canonical_json(payload),
                searchable_text=context.query_text,
                renderable_text=(
                    f"Historical AutomationBench experience; aggregate score "
                    f"{evidence['aggregate_score']}.\nRequest: {context.query_text}\n"
                    f"Grounded reflection: {reflection or 'not available'}"
                ),
            )
        ]


class AutomationBenchMemorySession:
    """Single-writer durable Memory bank; read-only recall never changes Q or visits.

    ``reflector(system_prompt, user_prompt)`` must use the current experiment's
    policy model with thinking disabled. ``embedder`` is the stock QueryEmbedder
    interface, e.g. OpenAiEmbeddingProvider. Pass the exact MemoryContext returned
    by recall to learn, after its text has actually entered the native request.
    """

    def __init__(
        self,
        root: Path | str,
        embedder: QueryEmbedder,
        reflector: Callable[[str, str], str],
        *,
        tokenizer: Tokenizer | None = None,
        namespace: str = "automationbench",
        alpha: float = 0.3,
        q_init: float = 0.0,
        top_k1: int = 5,
        top_k2: int = 3,
        min_similarity: float | None = None,
        score_margin: float = 1.0,
        min_selected_count: int = 0,
        lambda_weight: float = 0.5,
        injection_max_tokens: int | None = 6000,
        read_only: bool = False,
        suite_id: str = "automationbench",
        former: object | None = None,
        learn_utility: bool = True,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder, self.reflector, self.tokenizer = embedder, reflector, tokenizer
        self.read_only, self.namespace_prefix = read_only, namespace
        if not suite_id:
            raise ValueError("Memory suite_id must be nonempty")
        self.suite_id, self._supplied_former = suite_id, former
        self.learn_utility = learn_utility
        self.settings = {
            "alpha": alpha,
            "q_init": q_init,
            "top_k1": top_k1,
            "top_k2": top_k2,
            "min_similarity": min_similarity,
            "score_margin": score_margin,
            "min_selected_count": min_selected_count,
            "lambda_weight": lambda_weight,
            "injection_max_tokens": injection_max_tokens,
            "embedding": {
                "model_id": embedder.model_id,
                "model_version": embedder.model_version,
                "dimension": embedder.dimension,
                "dtype": embedder.dtype,
            },
        }
        if not learn_utility:
            self.settings["learn_utility"] = False
        self._lock = threading.RLock()
        pointer = self.root / "current.json"
        if pointer.exists():
            state = json.loads(pointer.read_text())
            if state["settings"] != self.settings or state["namespace"] != namespace:
                raise ValueError("Memory session settings differ from its durable bank")
            self.generation = int(state["generation"])
        else:
            if read_only:
                raise ValueError("read-only Memory session requires an existing bank")
            self.generation = 0
        self._open()
        if not pointer.exists():
            self._write_pointer()

    def _write_pointer(self) -> None:
        path = self.root / "current.json"
        temporary = self.root / "current.json.tmp"
        with temporary.open("w") as stream:
            json.dump(
                {
                    "generation": self.generation,
                    "settings": self.settings,
                    "namespace": self.namespace_prefix,
                },
                stream,
                indent=2,
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fd = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _open(self) -> None:
        self.namespace = f"{self.namespace_prefix}-{self.generation}"
        self.run_id = self.namespace
        self.bank_root = self.root / f"generation-{self.generation:04d}"
        self.bank_root.mkdir(exist_ok=True)
        self.store = SQLiteEventStore(self.bank_root / "events.sqlite")
        self.artifacts = FilesystemArtifactStore(self.bank_root / "artifacts")
        self.index_config = ExactIndexConfig(
            namespace=self.namespace,
            index_version="v1",
            model_id=self.embedder.model_id,
            model_version=self.embedder.model_version,
            dimension=self.embedder.dimension,
            dtype=self.embedder.dtype,
        )
        if not self.store.has_operation(f"run:{self.run_id}:start"):
            if self.read_only:
                raise ValueError("read-only Memory bank has no initialized run")
            # Existing stock Run contract uses the CAS configuration identity.
            config = self.artifacts.put_text(
                canonical_json(self.settings),
                mime="text/plain",
                producer=f"{self.suite_id}.memory",
                schema="memory_session_settings/v1",
            )
            with self.store.transaction(f"start-{self.suite_id}-memory") as txn:
                txn.register_artifact(config)
                txn.start_run(
                    Run(
                        run_id=self.run_id,
                        experiment_id=f"{self.suite_id}-memdist",
                        arm_id="C",
                        replicate_index=0,
                        config_resolved_hash=config.sha256,
                    ),
                    operation_id=f"run:{self.run_id}:start",
                    wall_time=datetime.now(UTC),
                )
        self.former = self._supplied_former or AutomationBenchGroundedReflectiveFormer()
        settings = self.settings
        profile = group_aware_memrl_value_profile(
            embedder=self.embedder,
            vector_source=self.store,
            index_config=self.index_config,
            text_source=self.artifacts,
            tokenizer=self.tokenizer,
            former=self.former,
            recall=GroupAwareRecallConfig(
                min_similarity=settings["min_similarity"], top_k_groups=settings["top_k1"]
            ),
            value=GroupAwareMemRLValueSelectionConfig(
                top_k1=settings["top_k1"],
                top_k2=settings["top_k2"],
                default_utility=settings["q_init"],
                lambda_=settings["lambda_weight"],
            ),
            injector=FixedTemplateInjectorConfig(max_tokens=settings["injection_max_tokens"]),
            credit=UniformCreditConfig(reward_source="task_score_linear"),
            utility=MonteCarloUtilityConfig(
                alpha=settings["alpha"], initial_value=settings["q_init"]
            ),
        )
        selection = DynamicMemorySelectionPolicy(
            profile.retriever.selection.config,
            score_margin=settings["score_margin"],
            min_selected_count=settings["min_selected_count"],
        )
        self.profile = dataclasses.replace(
            profile, retriever=dataclasses.replace(profile.retriever, selection=selection)
        )
        self.profile.validate()

    def _view(self) -> MemoryView:
        return MemoryView(
            entries=tuple(self.store.list_memory_entries(self.namespace)),
            retrieval_keys=tuple(self.store.list_retrieval_keys_for_namespace(self.namespace)),
            utilities=tuple(self.store.list_utilities_for_namespace(self.namespace)),
            active_ids=tuple(
                MemoryId(mid) for mid in self.store.list_active_memory_ids(self.namespace)
            ),
        )

    @property
    def count(self) -> int:
        return len(self.store.list_active_memory_ids(self.namespace))

    def recall(
        self, query: str, read_only: bool = False, episode_id: str | None = None
    ) -> MemoryContext:
        # Both modes are pure reads. Only learn may update the durable bank.
        with self._lock:
            context = PipelineContext(
                run_id=self.run_id,
                episode_id=episode_id or "recall",
                namespace=self.namespace,
                query_text=query,
            )
            view = self._view()
            candidates = self.profile.retriever.recall.recall(query, view, context)
            selected = self.profile.retriever.selection.select(candidates, context)
            return self.profile.injector.render(selected, view, None, context)

    def learning_completed(self, episode_id: str) -> bool:
        """Coordinator-only idempotency check; SQLite stays on its owning thread."""
        with self._lock:
            return self.store.has_operation(f"episode:{episode_id}:memory")

    def prepare_reflection(
        self,
        *,
        episode_id: str,
        task_name: str,
        messages: Sequence[Mapping[str, Any]],
        score: float,
        selection: MemoryContext | None = None,
        read_only: bool = False,
        infrastructure_error: bool = False,
        reflector: Callable[[str, str], str] | None = None,
    ) -> PreparedReflection | None:
        """Prepare only public evidence and provider output, without bank access.

        Safe to run concurrently. The coordinator checks learning_completed before
        submitting, then calls learn in episode order. No artifacts, Q or SQLite
        state are read or written here; learn revalidates against the live bank.
        """
        if self.read_only or read_only or infrastructure_error:
            return None
        public = observable_messages(messages)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("aggregate AutomationBench score must be in [0, 1]")
        effective = selection or MemoryContext(injected_text="")
        if effective.memory_ids and not any(
            effective.injected_text in str(m.get("content", "")) for m in public
        ):
            raise ValueError("credited Memory text was not in the observed request")
        query = next(str(m.get("content", "")) for m in public if m["role"] == "user")
        context = PipelineContext(
            run_id=self.run_id, episode_id=episode_id, namespace=self.namespace,
            query_text=query, metadata={"task_name": task_name, "messages": public},
        )
        outcome = OutcomeObservation(
            outcome_ref=episode_id, episode_id=episode_id,
            task_status=TaskStatus.PASS if score == 1 else TaskStatus.FAIL,
            failure_class=FailureClass.SUCCESS if score == 1 else FailureClass.EFFECTIVE_FAILURE,
            task_metrics={"task_score": score},
        )
        prompt = self.former.reflection_prompt((), outcome, context)
        budget_error = None
        transport_error = None
        try:
            reflected = (reflector or self.reflector)(prompt.system_prompt, prompt.user_prompt)
        except ReflectionBudgetExhausted as error:
            budget_error, reflected = error, None
        except ReflectionTransportTimeout as error:
            transport_error, reflected = error, None
        if budget_error is None and transport_error is None and (
            not isinstance(reflected, str) or not reflected.strip()
        ):
            raise FormingError("reflector returned no usable text")
        return PreparedReflection(
            self.namespace, episode_id, prompt, reflected, budget_error, transport_error
        )

    def learn(
        self,
        *,
        episode_id: str,
        task_name: str,
        messages: Sequence[Mapping[str, Any]],
        score: float,
        selection: MemoryContext | None = None,
        read_only: bool = False,
        infrastructure_error: bool = False,
        prepared_reflection: PreparedReflection | None = None,
    ) -> tuple[str, ...]:
        if self.read_only or read_only or infrastructure_error:
            return ()
        # Keep the old direct-call interface, but never hold the writer lock
        # while waiting for a provider. Completed operations need no reflection.
        if prepared_reflection is None:
            with self._lock:
                if self.learning_completed(episode_id):
                    return tuple(
                        str(e.memory_id)
                        for e in self.store.list_memory_entries(self.namespace)
                        if e.provenance.episode_id == episode_id
                    )
                effective = selection or MemoryContext(injected_text="")
                if not set(effective.memory_ids) <= set(self._view().active_ids):
                    raise ValueError("injected Memory IDs do not belong to the active bank")
            prepared_reflection = self.prepare_reflection(
                episode_id=episode_id, task_name=task_name, messages=messages,
                score=score, selection=selection,
            )
        with self._lock:
            operation = f"episode:{episode_id}:memory"
            if self.store.has_operation(operation):
                return tuple(
                    str(e.memory_id)
                    for e in self.store.list_memory_entries(self.namespace)
                    if e.provenance.episode_id == episode_id
                )
            public = observable_messages(messages)
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("aggregate AutomationBench score must be in [0, 1]")
            effective = selection or MemoryContext(injected_text="")
            view = self._view()
            if not set(effective.memory_ids) <= set(view.active_ids):
                raise ValueError("injected Memory IDs do not belong to the active bank")
            if effective.memory_ids and not any(
                effective.injected_text in str(m.get("content", "")) for m in public
            ):
                raise ValueError("credited Memory text was not in the observed request")
            query = next(str(m.get("content", "")) for m in public if m["role"] == "user")
            context = PipelineContext(
                run_id=self.run_id,
                episode_id=episode_id,
                namespace=self.namespace,
                query_text=query,
                metadata={"task_name": task_name, "messages": public},
            )
            outcome = OutcomeObservation(
                outcome_ref=episode_id,
                episode_id=episode_id,
                task_status=TaskStatus.PASS if score == 1 else TaskStatus.FAIL,
                failure_class=FailureClass.SUCCESS
                if score == 1
                else FailureClass.EFFECTIVE_FAILURE,
                task_metrics={"task_score": score},
            )
            prompt = self.former.reflection_prompt((), outcome, context)
            if (prepared_reflection is None
                    or prepared_reflection.namespace != self.namespace
                    or prepared_reflection.episode_id != episode_id
                    or prepared_reflection.prompt != prompt):
                raise ValueError("prepared reflection differs from the episode being committed")
            reflected = prepared_reflection.reflected
            budget_error = prepared_reflection.budget_error
            transport_error = prepared_reflection.transport_error
            request_ref = self.artifacts.put_text(
                prompt.model_dump_json(),
                mime="text/plain",
                producer=f"{self.suite_id}.memory",
                schema="reflection_request/v1",
            )
            reflection_refs = [request_ref]
            if budget_error is None and transport_error is None:
                response_ref = self.artifacts.put_text(
                    reflected,
                    mime="text/plain",
                    producer=f"{self.suite_id}.memory",
                    schema="reflection_response/v1",
                )
                reflection_refs.append(response_ref)
                reflection = MemoryReflectionResult(
                    final_text=reflected,
                    runtime_plugin_id=f"{self.suite_id}-reflector",
                    runtime_plugin_version="1",
                    assembled_request_artifact=request_ref.sha256,
                    raw_request_artifacts=[request_ref.sha256],
                    raw_response_artifacts=[response_ref.sha256],
                    result_artifact=response_ref.sha256,
                )
                drafts = self.former.form_reflected((), outcome, context, reflection)
                reflection_payload = {
                    "reflection": reflection.model_dump(mode="json"),
                    "transport_capture": "reflection callback owns provider transport",
                }
            else:
                drafts = []
                skip_error = transport_error or budget_error
                reflection_payload = {
                    "status": "skipped_transport_timeout" if transport_error else "skipped_budget",
                    "skip_reason": skip_error.reason,
                    "message": str(skip_error), "native_task_score": score,
                    "request_artifact": request_ref.sha256,
                    "transport_capture": "reflection callback owns provider transport",
                }
            commands = self.profile.organizer.plan(drafts, view, context)
            materialized = CommandMaterializer(
                embedder=self.embedder,
                index_version="v1",
                artifact_store=self.artifacts,
                existing_memory_ids=set(view.active_ids),
                provenance=MemoryProvenance(
                    suite_id=self.suite_id,
                    instance_id=task_name,
                    episode_id=episode_id,
                    event_range=(0, 0),  # Filled from the committed public-evidence event below.
                ),
            ).materialize(commands)
            selected = MemorySelection(selected=[MemoryId(mid) for mid in effective.memory_ids])
            if self.learn_utility:
                credits = self.profile.credit.assign(selected, (), outcome, context)
                utilities = utility_commands_to_estimates(
                    self.profile.utility.update(credits, view.utilities, context), view
                )
            with self.store.transaction(f"{self.suite_id}-episode-learning") as txn:
                for ref in [*reflection_refs, *materialized.artifacts]:
                    txn.register_artifact(ref)
                reflection_event = txn.append_event(
                    Event(
                        event_id=f"reflection:{episode_id}",
                        operation_id=f"episode:{episode_id}:reflection",
                        event_type=EventType.MEMORY_REFLECTION_FINISHED,
                        run_id=self.run_id,
                        episode_id=episode_id,
                        wall_time=datetime.now(UTC),
                        payload=reflection_payload,
                    )
                )
                txn.commit_memories(
                    run_id=self.run_id,
                    episode_id=episode_id,
                    operation_id=operation,
                    wall_time=datetime.now(UTC),
                    entries=[
                        entry.model_copy(
                            update={
                                "provenance": entry.provenance.model_copy(
                                    update={
                                        "event_range": (reflection_event.seq, reflection_event.seq)
                                    }
                                )
                            }
                        )
                        for entry in materialized.entries
                    ],
                    retrieval_keys=materialized.retrieval_keys,
                    embeddings=materialized.embeddings,
                    relations=materialized.relations,
                    status_changes=materialized.status_changes,
                )
                if self.learn_utility:
                    txn.commit_utilities(
                        run_id=self.run_id,
                        episode_id=episode_id,
                        operation_id=f"episode:{episode_id}:utility",
                        wall_time=datetime.now(UTC),
                        estimates=utilities,
                    )
            return tuple(materialized.memory_ids)

    def carry(self, carry: MemoryCarry) -> None:
        if self.read_only:
            raise ValueError("cannot carry a read-only Memory bank")
        with self._lock:
            if carry.source_entries != self.count:
                raise ValueError("Memory carry source count differs from active bank")
            expected = self.count - math.floor(carry.prune_fraction * self.count)
            if carry.retained_entries != expected:
                raise ValueError("Memory carry retained count differs from stock prune semantics")
            if carry.reset_utilities != carry.reset_visit_counts:
                raise ValueError("stock Memory carry resets Q and visits together")
            if self.count == 0:
                return
            next_generation = self.generation + 1
            checkpoint = export_checkpoint(
                self.store,
                run_id=self.run_id,
                export_dir=self.bank_root / f"carry-{next_generation:04d}",
                wall_time=datetime.now(UTC),
            )
            destination = self.root / f"generation-{next_generation:04d}"
            materialize_memory_projection_checkpoint(
                source_checkpoint_dir=checkpoint.export_dir,
                source_artifact_root=self.bank_root / "artifacts",
                expected_manifest_hash=checkpoint.manifest_hash,
                output_root=destination,
                target_run_id=f"{self.namespace_prefix}-{next_generation}",
                index_config=self.index_config,
                config=PrunedMemorySeedConfig(
                    prune_fraction=carry.prune_fraction,
                    utility_mode="reset" if carry.reset_utilities else "preserve",
                    reset_value=self.settings["q_init"],
                    missing_value=self.settings["q_init"],
                ),
                wall_time=datetime.now(UTC),
                checkpoint_id=f"carry-{next_generation}",
            )
            self.store.close()
            self.generation = next_generation
            self._open()
            self._write_pointer()

    def close(self) -> None:
        self.store.close()
