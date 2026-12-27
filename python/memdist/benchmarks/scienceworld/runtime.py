"""Executed ScienceWorld ReAct/Memory binding, promoted from the 2026-10-17 pilot.

MemRL selection and Q are stock; score credit is adapted at the benchmark boundary.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal, cast

from pydantic import Field

from memrl.contracts.memory import (
    MemoryDraft,
    MemoryReflectionPrompt,
    MemoryReflectionResult,
    PipelineContext,
)
from memrl.contracts.model_runtime import ModelMessage, ModelRuntime, ModelTurnRequest
from memrl.contracts.runtime import (
    AgentInput,
    AgentMessage,
    AgentResult,
    AgentRunRequest,
    RuntimeEvent,
    RuntimeEventKind,
    ToolBinding,
    ToolGateway,
    ToolSpec,
)
from memrl.contracts.task import (
    EpisodeEnvironment,
    EpisodeResources,
    LeakagePolicy,
    MetricSet,
    OutcomeDraft,
    RawFailure,
    TaskEvaluation,
    TaskRawArtifact,
    ToolExecutionResult,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, JsonValue, StrictModel, canonical_json
from memrl.domain.episode import EpisodeSpec
from memrl.domain.memory import MemoryKind
from memrl.domain.outcome import CaseResult, FailureClass, OutcomeObservation, TaskStatus
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.domain.task import InstanceId, SuiteId, TaskInstance, TaskSnapshot, TaskSuiteRef
from memrl.experiment.runner import abc_profile_factory
from memrl.experiment.scheduler import stable_id
from memrl.memory.errors import FormingError
from memrl.memory.learner import UniformInjectedCreditPolicy
from memrl.memory.profiles import MemoryProfile

from .actions import parse_scienceworld_action
from .credit import ScienceWorldScoreCreditPolicy
from .paper_alignment import (action_valid, invalid_action_count, training_reward,
    split_initial_instruction, build_aligned_prompt)
from .environment import ScienceWorldTextAdapter
from .presentation import project_scienceworld_memories

SUITE_ID = "scienceworld-text"

STEP_TOOL = "scienceworld_step"

STEP_EXECUTOR = "scienceworld.step"

MEMORY_SCHEMA = "scienceworld_grounded_episode_memory/v1"

_ACTION_PROTOCOL = (
    "Choose exactly one ScienceWorld command using the public command templates and objects "
    "you have actually observed. Templates describe syntax, not a recommended plan. "
    "Use the current episode history to track completed subgoals; historical experience is "
    "not evidence of the current room, inventory, or completed steps. "
    "Write at most one brief Thought line, followed by exactly one line `Action: command`. "
    "Stop immediately after that Action line. Do not copy a long historical explanation, "
    "invent an Observation, or narrate multiple actions."
)


def _action_from_model_text(content: str) -> str | None:
    """Keep runtime and SFT eligibility on the same benchmark parser."""
    return parse_scienceworld_action(content)


def _public_observation_text(state, *, initial=False):
    return ("Initial observation:\n" if initial else "") + str(state["observation"])


class ScienceWorldTaskCase(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    case_id: str = Field(pattern=r"^sciworld_[0-9]+$")
    task_type: str
    task_name: str
    variation_id: int = Field(ge=0)
    category: str
    split: Literal["train", "control", "test"]


def _suite_ref() -> TaskSuiteRef:
    return TaskSuiteRef(suite_id=SuiteId(SUITE_ID), plugin_version="0.1.0", interface_version="1")


EnvironmentFactory = Callable[[ScienceWorldTaskCase], ScienceWorldTextAdapter]

ModelRuntimeFactory = Callable[[Any, TaskInstance], ModelRuntime]


class ScienceWorldEpisodeEnvironment:
    def __init__(
        self, case: ScienceWorldTaskCase, episode: EpisodeSpec, factory: EnvironmentFactory
    ) -> None:
        self.case = case
        self.episode = episode
        self.backend = factory(case)
        self.initial: dict[str, Any] | None = None
        self.current: dict[str, Any] | None = None
        self.transitions: list[dict[str, Any]] = []
        self._tool_cache: dict[str, tuple[str, ToolExecutionResult]] = {}

    @property
    def episode_id(self) -> str:
        return stable_id(
            "episode",
            self.episode.run_id,
            self.episode.epoch_index,
            self.case.case_id,
            self.episode.episode_index,
        )

    def prepare(self) -> EpisodeResources:
        if self.initial is None:
            self.initial = self.backend.reset(self.case.case_id)
            self.current = self.initial
        return EpisodeResources(
            workspace_ref=f"scienceworld://{self.case.split}/{self.case.case_id}",
            extra={"case_id": self.case.case_id, "task_type": self.case.task_type},
        )

    def _prepared(self) -> dict[str, Any]:
        if self.initial is None:
            raise RuntimeError("ScienceWorld environment was not prepared")
        return self.initial

    def initial_agent_input(self) -> AgentInput:
        state = self._prepared()
        return AgentInput(
            messages=[
                AgentMessage(
                    role="user",
                    content=(
                        f"Goal: {state['goal']}\n{_public_observation_text(state, initial=True)}\n"
                        "Return at most one brief Thought: then exactly one Action: command."
                    ),
                )
            ]
        )

    def retrieval_query_text(self) -> str:
        state = self._prepared()
        return canonical_json(
            {
                "benchmark": SUITE_ID,
                "goal": state["goal"],
                "initial_observation": state["observation"],
            }
        )

    def retrieval_context_metadata(self) -> dict[str, Any]:
        state = self._prepared()
        return {
            "benchmark": SUITE_ID,
            "goal": state["goal"],
            "initial_observation": state["observation"],
            "case_id": self.case.case_id,
        }

    def tool_bindings(self) -> Sequence[ToolBinding]:
        return [
            ToolBinding(
                spec=ToolSpec(
                    name=STEP_TOOL,
                    description=(
                        "Execute one free-text command in the current ScienceWorld environment."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {"action": {"type": "string", "minLength": 0}},
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                ),
                executor=STEP_EXECUTOR,
            )
        ]

    def execute_tool(
        self, executor: str, arguments: dict[str, Any], *, operation_id: str
    ) -> ToolExecutionResult:
        if executor != STEP_EXECUTOR or set(arguments) != {"action"}:
            raise ValueError("unknown ScienceWorld tool invocation")
        action = arguments["action"]
        if not isinstance(action, str):
            raise ValueError("ScienceWorld action must be non-empty text")
        key = canonical_json(arguments)
        cached = self._tool_cache.get(operation_id)
        if cached is not None:
            if cached[0] != key:
                raise ValueError("ScienceWorld operation replayed with different arguments")
            return cached[1]
        state = self.backend.step(action)
        self.current = state
        transition = {
            key: state[key]
            for key in ("step_count", "observation", "reward", "task_score", "done", "success")
        }
        transition["action"] = action
        transition["is_action_valid"] = action_valid(action, state["observation"])
        transition["native_raw_observation"] = state.get("native_raw_observation", state["observation"])
        # Tool output, not just raw evidence, must carry the new observations
        # into the next model request.
        transition["public_context"] = state.get("public_context", {})
        self.transitions.append(transition)
        result = ToolExecutionResult(
            output_text=canonical_json(transition),
            raw_output=canonical_json(state),
            metadata={"case_id": self.case.case_id, "step": state["step_count"]},
        )
        self._tool_cache[operation_id] = (key, result)
        return result

    def evaluate(self, result: AgentResult, *, operation_id: str) -> TaskEvaluation:
        del operation_id
        if result.episode_id != self.episode_id:
            raise ValueError("ScienceWorld result belongs to another episode")
        terminal = self.current or self._prepared()
        score = float(terminal["task_score"])
        normalized = score / 100.0
        invalid_count = invalid_action_count(self.transitions)
        shaped = training_reward(score, invalid_count)
        success = bool(terminal["success"])
        status = TaskStatus.PASS if success else TaskStatus.FAIL
        failure = FailureClass.SUCCESS if success else FailureClass.EFFECTIVE_FAILURE
        evidence = canonical_json(
            {
                "case": self.case.model_dump(mode="json"),
                "initial": self._prepared(),
                "transitions": self.transitions,
                "terminal": terminal,
                "agent_result": result.model_dump(mode="json"),
            }
        )
        return TaskEvaluation(
            draft=OutcomeDraft(
                episode_id=result.episode_id,
                task_status=status,
                failure_class=failure,
                per_case_results=[
                    CaseResult(
                        case_id=self.case.case_id,
                        status=status,
                        metrics={"task_score": score, "normalized_score": normalized},
                    )
                ],
                task_metrics={
                    "task_score": score,
                    "normalized_score": normalized,
                    "success": float(success),
                    "invalid_action_count": invalid_count,
                    "training_reward": shaped,
                    "native_normalized_score": normalized,
                },
            ),
            raw_artifacts=[
                TaskRawArtifact(
                    body_base64=base64.b64encode(evidence.encode()).decode(),
                    mime="application/json",
                    artifact_schema="scienceworld_text_episode/v1",
                    producer="scienceworld-text.evaluator",
                    case_id=self.case.case_id,
                )
            ],
        )

    def classify_infrastructure_error(self, failure: RawFailure) -> FailureClass:
        if failure.stage == "policy_format":
            return FailureClass.EFFECTIVE_FAILURE
        return FailureClass.INFRASTRUCTURE_ERROR

    def leakage_policy(self) -> LeakagePolicy:
        return LeakagePolicy(allow_static_knowledge=False)

    def close(self) -> None:
        self.backend.close()


class ScienceWorldTextSuite:
    def __init__(self, cases: Sequence[ScienceWorldTaskCase], factory: EnvironmentFactory) -> None:
        self.cases = tuple(cases)
        self.factory = factory
        if len({case.case_id for case in cases}) != len(cases):
            raise ValueError("duplicate ScienceWorld case id")

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=SUITE_ID,
            version="0.1.0",
            interface_version="1",
            source=PluginSource(distribution="memdist-delivery", source_hash="in-tree"),
            config_schema="scienceworld_text_pilot/v1",
            capabilities=["text_react", "stateful_environment", "train_control_split"],
            deterministic=False,
            replayable=True,
        )

    def snapshot(self, config: JsonValue) -> TaskSnapshot:
        document = [case.model_dump(mode="json") for case in self.cases]
        if config is not None and canonical_json(config) != canonical_json(document):
            raise ValueError("ScienceWorld snapshot config mismatch")
        return TaskSnapshot(
            suite=_suite_ref(),
            snapshot_hash=stable_id("scienceworld-text-snapshot", canonical_json(document)),
            config=cast(JsonValue, document),
        )

    def list_instances(self, snapshot: TaskSnapshot) -> Sequence[TaskInstance]:
        if (
            snapshot.suite != _suite_ref()
            or snapshot.snapshot_hash != self.snapshot(None).snapshot_hash
        ):
            raise ValueError("ScienceWorld snapshot mismatch")
        return [
            TaskInstance(
                suite=_suite_ref(),
                instance_id=InstanceId(case.case_id),
                ordinal=index,
                config=case.model_dump(mode="json"),
            )
            for index, case in enumerate(self.cases)
        ]

    def create_environment(
        self, instance: TaskInstance, episode: EpisodeSpec
    ) -> EpisodeEnvironment:
        case = next((row for row in self.cases if row.case_id == str(instance.instance_id)), None)
        if case is None:
            raise ValueError(f"unknown ScienceWorld case {instance.instance_id!r}")
        return ScienceWorldEpisodeEnvironment(case, episode, self.factory)

    def aggregate(self, outcomes: Sequence[OutcomeObservation]) -> MetricSet:
        valid = [
            row for row in outcomes if row.failure_class is not FailureClass.INFRASTRUCTURE_ERROR
        ]
        scores = [float(row.task_metrics["normalized_score"]) for row in valid]
        return {
            "episodes": float(len(outcomes)),
            "valid_episodes": float(len(valid)),
            "mean_normalized_score": sum(scores) / len(scores) if scores else 0.0,
        }


def _execution_events(execution: Any, turn: int) -> Iterator[RuntimeEvent]:
    for raw in [*execution.prior_raw_requests, execution.raw_request]:
        yield RuntimeEvent(
            kind=RuntimeEventKind.PROVIDER_RAW_REQUEST, payload=raw.model_dump(mode="json")
        )
    yield RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": turn})
    for raw in execution.raw_responses:
        yield RuntimeEvent(
            kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE, payload=raw.model_dump(mode="json")
        )
    yield RuntimeEvent(
        kind=RuntimeEventKind.USAGE, payload=execution.result.usage.model_dump(mode="json")
    )


class ScienceWorldReActAgentRuntime:
    component_id = "scienceworld_text_react_runtime_v2"

    def __init__(
        self,
        model: ModelRuntime,
        *,
        max_steps: int = 20,
        history_turns: int | None = 2,
        action_max_output_tokens: int = 512,
    ) -> None:
        if history_turns is not None and history_turns < 0:
            raise ValueError("ScienceWorld history_turns must be non-negative or None")
        self.model = model
        self.max_steps = max_steps
        self.history_turns = history_turns
        self.action_max_output_tokens = action_max_output_tokens

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=self.component_id,
            version="0.2.0",
            interface_version="1",
            source=PluginSource(distribution="memdist-delivery", source_hash="in-tree"),
            config_schema="scienceworld_text_react_runtime/v2",
            capabilities=["text_react", "raw_transport_logging", "usage"],
            deterministic=self.model.manifest.deterministic,
            replayable=self.model.manifest.replayable,
        )

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[RuntimeEvent]:
        if [tool.name for tool in request.tools] != [STEP_TOOL]:
            raise ValueError("ScienceWorld runtime requires only scienceworld_step")
        instruction, observation = split_initial_instruction(request.messages[-1].content)
        history: list[tuple[str, str]] = []
        terminal_score: float | None = None
        started = time.monotonic()
        turns = 0
        for turn in range(1, self.max_steps + 1):
            turns = turn
            memory_text = request.memory_context.injected_text if request.memory_context else ""
            prompt = build_aligned_prompt(instruction, observation, history, memory_text, _ACTION_PROTOCOL, history_turns=self.history_turns)
            remaining = None
            if request.budget.max_wall_time_seconds is not None:
                remaining = request.budget.max_wall_time_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    break
            execution = self.model.complete(
                ModelTurnRequest(
                    request_id=stable_id("scienceworld-model-turn", request.episode_id, turn),
                    episode_id=request.episode_id,
                    messages=[ModelMessage(role="user", content=prompt)],
                    seed=request.seed,
                    max_output_tokens=self.action_max_output_tokens,
                    timeout_seconds=remaining,
                    temperature=1.0,
                    top_p=1.0,
                    tool_choice="none",
                )
            )
            yield from _execution_events(execution, turn)
            assistant = execution.result.message
            if assistant.tool_calls:
                raise ValueError("ScienceWorld text runtime received native tool calls")
            yield RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE,
                payload={
                    "message": AgentMessage(role="assistant", content=assistant.content).model_dump(
                        mode="json"
                    )
                },
            )
            action = _action_from_model_text(assistant.content)
            action = action if action is not None else ""
            previous_observation = observation
            call_id = stable_id("scienceworld-step", request.episode_id, turn)
            arguments = {"action": action}
            yield RuntimeEvent(
                kind=RuntimeEventKind.TOOL_REQUEST,
                payload={"call_id": call_id, "tool_name": STEP_TOOL, "arguments": arguments},
            )
            output = tool_gateway.call(STEP_TOOL, arguments, call_id=call_id)
            yield RuntimeEvent(
                kind=RuntimeEventKind.TOOL_RESULT,
                payload={"call_id": call_id, "output_text": output},
            )
            step = json.loads(output)
            observation = str(step["observation"])
            # Retain actual action feedback without duplicating free room and
            # template boilerplate at every history step.
            history.append((previous_observation, assistant.content))
            terminal_score = float(step["task_score"])
            if bool(step["done"]):
                break
        yield RuntimeEvent(
            kind=RuntimeEventKind.FINISHED,
            payload={
                "result": AgentResult(
                    episode_id=request.episode_id,
                    final_text=canonical_json({"task_score": terminal_score, "turns": turns}),
                    num_turns=turns,
                    finish_reason="terminal",
                ).model_dump(mode="json")
            },
        )


class ScienceWorldGroundedReflectiveFormer:
    component_id = "scienceworld_grounded_reflective_former_v1"
    reflection_prompt_id = "scienceworld_grounded_post_episode_reflection_v1"
    reflection_model_source = "experiment_model"
    reflection_failure_policy = "skip_memory"

    @staticmethod
    def _evidence(
        trajectory: Sequence[RuntimeEvent], outcome: OutcomeObservation, context: PipelineContext
    ) -> dict[str, Any]:
        transitions = []
        actions: dict[str, str] = {}
        for event in trajectory:
            if (
                event.kind is RuntimeEventKind.TOOL_REQUEST
                and event.payload.get("tool_name") == STEP_TOOL
            ):
                action = event.payload.get("arguments", {}).get("action")
                if isinstance(action, str):
                    actions[str(event.payload.get("call_id"))] = action
            elif event.kind is RuntimeEventKind.TOOL_RESULT:
                call_id = str(event.payload.get("call_id"))
                if call_id in actions:
                    try:
                        row = json.loads(str(event.payload["output_text"]))
                    except (KeyError, json.JSONDecodeError) as error:
                        raise FormingError("malformed ScienceWorld tool result") from error
                    transitions.append({"action": actions[call_id], "result": row})
        required = ("goal", "initial_observation", "case_id")
        if any(
            not isinstance(context.metadata.get(key), str) or not context.metadata[key]
            for key in required
        ):
            raise FormingError("ScienceWorld former lacks grounded environment metadata")
        return {
            "goal": context.metadata["goal"],
            "initial_observation": context.metadata["initial_observation"],
            "case_id": context.metadata["case_id"],
            "transitions": transitions,
            "task_score": float(outcome.task_metrics["task_score"]),
            "normalized_score": float(outcome.task_metrics["normalized_score"]),
            "task_status": outcome.task_status.value,
            "failure_class": outcome.failure_class.value,
        }

    def reflection_prompt(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> MemoryReflectionPrompt:
        return MemoryReflectionPrompt(
            system_prompt=(
                "Summarize reusable ScienceWorld experience using only the supplied goal, actions, "
                "observations, scores, and authoritative outcome. Do not invent hidden state, an "
                "oracle action, or an unobserved causal claim."
            ),
            user_prompt="Grounded completed episode:\n"
            + canonical_json(self._evidence(trajectory, outcome, context)),
        )

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        return self._form(trajectory, outcome, context, None)

    def form_reflected(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: MemoryReflectionResult,
    ) -> list[MemoryDraft]:
        if not reflection.final_text.strip():
            raise FormingError("empty ScienceWorld reflection")
        return self._form(trajectory, outcome, context, reflection.final_text.strip())

    def _form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: str | None,
    ) -> list[MemoryDraft]:
        evidence = self._evidence(trajectory, outcome, context)
        document = {
            "schema": MEMORY_SCHEMA,
            "episode_id": context.episode_id,
            "grounded_episode": evidence,
            "reflection": {"status": "complete", "text": reflection}
            if reflection is not None
            else {"status": "not_run"},
            "evidence_refs": sorted(outcome.raw_artifact_hashes),
        }
        trace = "\n".join(
            f"{i}. {row['action']} -> {row['result']['observation']}"
            for i, row in enumerate(evidence["transitions"], 1)
        )
        renderable = (
            f"Historical ScienceWorld episode; score={evidence['task_score']}.\n"
            f"Goal: {evidence['goal']}\nInitial observation: {evidence['initial_observation']}\n"
            f"Observed action/result trace:\n{trace or 'No completed actions.'}\n"
            f"Model reflection (grounded summary, not an oracle): {reflection or 'not available'}"
        )
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=canonical_json(document),
                searchable_text=context.query_text,
                renderable_text=renderable,
            )
        ]


class ScienceWorldScoreRewardMapper:
    component_id = "scienceworld_task_score_reward_v1"

    def reward(self, outcome: OutcomeObservation) -> float | None:
        if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR:
            return None
        return float(outcome.task_metrics["normalized_score"])


def _profile_factory(
    *args: Any,
    memory_presentation: Literal["full", "compact", "evidence_full", "outcome_evidence"] = "full",
    **kwargs: Any,
) -> MemoryProfile:
    profile = abc_profile_factory(*args, **kwargs)
    profile = dataclasses.replace(profile, former=ScienceWorldGroundedReflectiveFormer())
    if (
        isinstance(profile.credit, UniformInjectedCreditPolicy)
        and profile.credit.config.reward_source == "task_score_linear"
    ):
        profile = dataclasses.replace(
            profile, credit=ScienceWorldScoreCreditPolicy(profile.credit.config)
        )
    profile = project_scienceworld_memories(profile, memory_presentation)
    profile.validate()
    return profile
