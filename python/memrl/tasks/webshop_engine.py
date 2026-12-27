"""WebShop TaskSuite and stateful episode environment."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from memrl.contracts.model_runtime import (
    ModelMessage,
    ModelRuntime,
    ModelTurnExecution,
    ModelTurnRequest,
    ModelTurnTimeoutError,
)
from memrl.contracts.runtime import (
    AgentInput,
    AgentMessage,
    AgentResult,
    AgentRunRequest,
    MemoryContext,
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
from memrl.domain.outcome import CaseResult, FailureClass, OutcomeObservation, TaskStatus
from memrl.domain.plugin import PluginManifest, PluginSource
from memrl.domain.task import InstanceId, SuiteId, TaskInstance, TaskSnapshot, TaskSuiteRef
from memrl.experiment.scheduler import stable_id
from memrl.tasks.webshop import (
    WebShopActionError,
    WebShopAdapterError,
    WebShopAvailableActions,
    WebShopBackend,
    WebShopCase,
    WebShopPromptContract,
    WebShopReset,
    WebShopSession,
    WebShopSplit,
    WebShopStep,
    decode_webshop_action,
    normalize_action,
    retrieval_query,
)

WEBSHOP_SUITE_ID = "webshop"
WEBSHOP_SUITE_VERSION = "0.1.0"
WEBSHOP_RUNTIME_ID = "webshop-react-agent-runtime-v1"
WEBSHOP_STEP_RESULT_SCHEMA = "webshop_step_result/v1"
WEBSHOP_RUNTIME_RESULT_SCHEMA = "webshop_runtime_result/v1"
WEBSHOP_SYSTEM_MEMORY_PREFIX = (
    "Prior WebShop whole-episode experiences follow. Use them only as guidance; "
    "the current shopping goal, page observation, and admissible actions are authoritative. "
    "Successful entries are conditional examples and failed entries are warnings."
)
_INTERFACE_VERSION = "1"


class WebShopInstanceConfig(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    case_id: str = Field(min_length=1)
    split: WebShopSplit
    goal_index: int = Field(ge=0)


class WebShopSuiteSnapshotConfig(StrictModel):
    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    dataset_digest: str = Field(min_length=64, max_length=64)
    max_steps: int = Field(gt=0)
    history_turns: int = Field(ge=0)
    prompt_contract: WebShopPromptContract
    memory_access: Literal["split", "none", "read_only", "read_write"] = "split"
    instances: list[WebShopInstanceConfig] = Field(min_length=1)


class _JournalTransition(StrictModel):
    operation_id: str = Field(min_length=1)
    action: str
    step: WebShopStep


class _Journal(StrictModel):
    episode_key: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    transitions: list[_JournalTransition] = Field(default_factory=list)


def _suite_ref() -> TaskSuiteRef:
    return TaskSuiteRef(
        suite_id=SuiteId(WEBSHOP_SUITE_ID),
        plugin_version=WEBSHOP_SUITE_VERSION,
        interface_version=_INTERFACE_VERSION,
    )


def _available_lines(actions: WebShopAvailableActions) -> list[str]:
    values: list[str] = []
    if actions.has_search_bar:
        values.append("search[<keywords>]")
    values.extend(f"click[{item}]" for item in actions.clickables)
    return values


def format_webshop_user_message(
    observation: str,
    available_actions: WebShopAvailableActions,
    *,
    goal: str,
    history: Sequence[tuple[str, str]] = (),
    step_count: int | None = None,
    prompt_contract: WebShopPromptContract = "plain_thought_action_v1",
) -> str:
    """Render the baseline WebShop prompt with the strict Thought/Action protocol."""
    completed = len(history) if step_count is None else step_count
    first_history_step = completed - len(history) + 1
    history_text = "\n".join(
        f"[Observation {index}: '{item_observation}', Action {index}: '{action}']"
        for index, (item_observation, action) in enumerate(
            history,
            start=first_history_step,
        )
    )
    actions = [
        "search[<your query>]" if item == "search[<keywords>]" else item
        for item in _available_lines(available_actions)
    ]
    available_text = "\n".join(f"'{action}'," for action in actions)
    if prompt_contract == "seed_xml_action_v1":
        instruction = (
            "Now it's your turn to take one action for the current step.\n"
            "You should first reason step-by-step about the current situation, then think "
            "carefully which admissible action best advances the shopping goal. This reasoning "
            "process MUST be enclosed within <think> </think> tags.\n"
            "Once you've finished your reasoning, you should choose an admissible action for "
            "current step and present it within <action> </action> tags."
        )
        if not history:
            no_history_instruction = instruction.replace(
                "tags.\nOnce you've finished", "tags. \nOnce you've finished", 1
            )
            prompt = (
                "\nYou are an expert autonomous agent operating in the WebShop e-commerce "
                "environment. \n"
                f"Your task is to: {goal.strip()}.\n"
                f"Your current observation is: {observation.strip()}.\n"
                "Your admissible actions of the current situation are: \n"
                f"[\n{available_text}\n].\n\n"
                f"{no_history_instruction}\n"
            )
        else:
            prompt = (
                "\nYou are an expert autonomous agent operating in the WebShop e-commerce "
                "environment.\n"
                f"Your task is to: {goal.strip()}.\n"
                f"Prior to this step, you have already taken {completed} step(s). Below are the "
                f"most recent {len(history)} observations and the corresponding actions you took: "
                f"{history_text}\n"
                f"You are now at step {completed + 1} and your current observation is: "
                f"{observation.strip()}.\n"
                "Your admissible actions of the current situation are:\n"
                f"[\n{available_text}\n].\n\n"
                f"{instruction}\n"
            )
        if len(prompt) <= 20_000:
            return prompt
        return format_webshop_user_message(
            observation,
            available_actions,
            goal=goal,
            history=(),
            step_count=completed,
            prompt_contract=prompt_contract,
        )
    if prompt_contract == "plain_thought_action_v1":
        instruction = (
            "Now it's your turn to take one action for the current step.\n"
            "Reason step-by-step about the current situation and choose the admissible action "
            "that best advances the shopping goal. Reply in exactly two non-empty lines; "
            "do not use XML or add prose after Action.\n"
            "Thought: <brief reasoning>\n"
            "Action: <one admissible action>"
        )
    elif prompt_contract == "concise_native_thinking_action_v1":
        instruction = (
            "Now it's your turn to take one action for the current step.\n"
            "Use native internal reasoning briefly and finish it after at most three short "
            "reasoning steps. Do not restate or enumerate the task, observation, action list, "
            "or history. Then return exactly two non-empty visible lines; do not use XML or "
            "add prose after Action.\n"
            "Thought: <one short sentence supporting the action>\n"
            "Action: <one admissible action>"
        )
    elif prompt_contract == "seed_xml_think_action_v1":
        instruction = (
            "Now it's your turn to take one action for the current step.\n"
            "You should first reason step-by-step about the current situation, then think "
            "carefully which admissible action best advances the shopping goal. This reasoning "
            "process MUST be enclosed within <think> </think> tags.\n"
            "Once you've finished your reasoning, you should choose an admissible action for "
            "current step and present it within <action> </action> tags."
        )
    else:  # pragma: no cover - validated at the config boundary
        raise WebShopAdapterError(f"unsupported WebShop prompt contract: {prompt_contract!r}")
    if not history:
        return (
            "You are an expert autonomous agent operating in the WebShop e-commerce "
            "environment.\n"
            f"Your task is to: {goal.strip()}.\n"
            f"Your current observation is: {observation.strip()}.\n"
            "Your admissible actions of the current situation are:\n"
            f"[\n{available_text}\n].\n\n"
            f"{instruction}"
        )
    prompt = (
        "You are an expert autonomous agent operating in the WebShop e-commerce "
        "environment.\n"
        f"Your task is to: {goal.strip()}.\n"
        f"Prior to this step, you have already taken {completed} step(s). Below are the "
        f"most recent {len(history)} observations and the corresponding actions you took: "
        f"{history_text}\n"
        f"You are now at step {completed + 1} and your current observation is: "
        f"{observation.strip()}.\n"
        "Your admissible actions of the current situation are:\n"
        f"[\n{available_text}\n].\n\n"
        f"{instruction}"
    )
    if len(prompt) <= 20_000:
        return prompt
    return format_webshop_user_message(
        observation,
        available_actions,
        goal=goal,
        history=(),
        step_count=completed,
        prompt_contract=prompt_contract,
    )


def _step_document(action: str, step: WebShopStep, index: int) -> dict[str, JsonValue]:
    return {
        "schema": WEBSHOP_STEP_RESULT_SCHEMA,
        "accepted": True,
        "transition_index": index,
        "action": action,
        "observation": step.observation,
        "available_actions": step.available_actions.model_dump(mode="json"),
        "reward": step.reward,
        "task_score": step.task_score,
        "done": step.done,
        "success": step.success,
    }


class WebShopEpisodeEnvironment:
    """One fixed shopping goal with reset-and-replay action journaling."""

    def __init__(
        self,
        case: WebShopCase,
        episode: EpisodeSpec,
        *,
        backend: WebShopBackend,
        journal_root: Path,
        history_turns: int,
        prompt_contract: WebShopPromptContract,
        memory_access: Literal["split", "none", "read_only", "read_write"],
    ) -> None:
        self._case = case
        self._episode = episode
        self._backend = backend
        self._journal_root = journal_root
        self._history_turns = history_turns
        self._prompt_contract = prompt_contract
        self._memory_access = memory_access
        self._session: WebShopSession | None = None
        self._reset: WebShopReset | None = None
        self._transitions: list[_JournalTransition] = []
        self._tool_cache: dict[str, tuple[str, ToolExecutionResult]] = {}
        self._eval_cache: dict[str, tuple[str, TaskEvaluation]] = {}
        self._closed = False

    @property
    def episode_key(self) -> str:
        return stable_id(
            "episode",
            self._episode.run_id,
            self._episode.epoch_index,
            self._case.case_id,
            self._episode.episode_index,
        )

    @property
    def _journal_path(self) -> Path:
        name = hashlib.sha256(self.episode_key.encode("utf-8")).hexdigest() + ".json"
        return self._journal_root / name

    def _load_journal(self) -> _Journal:
        if not self._journal_path.exists():
            return _Journal(episode_key=self.episode_key, case_id=self._case.case_id)
        try:
            journal = _Journal.model_validate(
                json.loads(self._journal_path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise WebShopAdapterError("invalid WebShop action journal") from exc
        if journal.episode_key != self.episode_key or journal.case_id != self._case.case_id:
            raise WebShopAdapterError("WebShop action journal identity mismatch")
        return journal

    def _write_journal(self) -> None:
        self._journal_root.mkdir(parents=True, exist_ok=True)
        document = _Journal(
            episode_key=self.episode_key,
            case_id=self._case.case_id,
            transitions=self._transitions,
        )
        target = self._journal_path
        temporary = target.with_suffix(f".tmp-{os.getpid()}")
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(canonical_json(document.model_dump(mode="json")))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)

    def prepare(self) -> EpisodeResources:
        if self._session is not None:
            return self._resources()
        self._session = self._backend.open_session(self._case)
        self._reset = self._session.reset()
        self._transitions = []
        for record in self._load_journal().transitions:
            if self._transitions and self._transitions[-1].step.done:
                raise WebShopAdapterError("WebShop journal contains an action after terminal")
            actual = self._session.step(record.action)
            if actual != record.step:
                raise WebShopAdapterError("WebShop journal replay diverged")
            self._transitions.append(record)
            self._tool_cache[record.operation_id] = (
                record.action,
                ToolExecutionResult(
                    output_text=canonical_json(
                        {
                            **_step_document(record.action, actual, len(self._transitions)),
                            "next_prompt": self.initial_agent_input().messages[0].content,
                        }
                    ),
                    metadata={"case_id": self._case.case_id, "accepted": True},
                ),
            )
        return self._resources()

    def _resources(self) -> EpisodeResources:
        return EpisodeResources(
            workspace_ref=f"webshop://session/{self._case.case_id}",
            extra={"case_id": self._case.case_id, "split": self._case.split},
        )

    def _require_reset(self) -> None:
        if self._session is None or self._reset is None:
            raise WebShopAdapterError("WebShop environment must be prepared before use")

    def _current_state(self) -> tuple[str, WebShopAvailableActions]:
        assert self._reset is not None
        if not self._transitions:
            return self._reset.observation, self._reset.available_actions
        step = self._transitions[-1].step
        return step.observation, step.available_actions

    def initial_agent_input(self) -> AgentInput:
        self._require_reset()
        assert self._reset is not None
        observation, actions = self._current_state()
        history: list[tuple[str, str]] = []
        prior = self._reset.observation
        for record in self._transitions:
            history.append((prior, record.action))
            prior = record.step.observation
        recent_history = history[-self._history_turns :] if self._history_turns else []
        prompt = format_webshop_user_message(
            observation,
            actions,
            goal=self._reset.goal,
            history=recent_history,
            step_count=len(history),
            prompt_contract=self._prompt_contract,
        )
        return AgentInput(messages=[AgentMessage(role="user", content=prompt)])

    def retrieval_query_text(self) -> str:
        self._require_reset()
        assert self._reset is not None
        return retrieval_query(self._reset.goal, self._reset.observation)

    def pre_agent_termination(self) -> AgentResult | None:
        self._require_reset()
        if not self._transitions or not self._transitions[-1].step.done:
            return None
        terminal = self._transitions[-1].step
        return AgentResult(
            episode_id=self.episode_key,
            final_text=canonical_json(
                {
                    "schema": WEBSHOP_RUNTIME_RESULT_SCHEMA,
                    "case_id": self._case.case_id,
                    "termination_reason": "success" if terminal.reward == 1.0 else "done",
                    "environment_steps": len(self._transitions),
                }
            ),
            num_turns=0,
            finish_reason="success" if terminal.reward == 1.0 else "done",
        )

    def tool_bindings(self) -> Sequence[ToolBinding]:
        return [
            ToolBinding(
                spec=ToolSpec(
                    name="webshop_step",
                    description="Execute one search[...] or click[...] action.",
                    input_schema={
                        "type": "object",
                        "properties": {"action": {"type": "string"}},
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                ),
                executor="webshop.step",
            )
        ]

    def execute_tool(
        self, executor: str, arguments: dict[str, Any], *, operation_id: str
    ) -> ToolExecutionResult:
        self._require_reset()
        if executor != "webshop.step":
            raise WebShopAdapterError(f"unknown WebShop executor: {executor!r}")
        raw_action = arguments.get("action")
        if not isinstance(raw_action, str):
            raise WebShopActionError("WebShop step action must be text")
        # Both output protocols validate syntax here. Page availability belongs
        # to the official WebShop environment, where unavailable actions are
        # ordinary no-op transitions rather than adapter failures.
        action = normalize_action(raw_action)
        cached = self._tool_cache.get(operation_id)
        if cached is not None:
            previous, result = cached
            if previous != action:
                raise WebShopAdapterError("WebShop operation replayed with a different action")
            return result
        if self._transitions and self._transitions[-1].step.done:
            raise WebShopAdapterError("WebShop action attempted after terminal state")
        assert self._session is not None
        step = self._session.step(action)
        self._transitions.append(
            _JournalTransition(operation_id=operation_id, action=action, step=step)
        )
        self._write_journal()
        document = {
            **_step_document(action, step, len(self._transitions)),
            "next_prompt": self.initial_agent_input().messages[0].content,
        }
        result = ToolExecutionResult(
            output_text=canonical_json(document),
            metadata={"case_id": self._case.case_id, "accepted": True},
        )
        self._tool_cache[operation_id] = (action, result)
        return result

    def evaluate(self, result: AgentResult, *, operation_id: str) -> TaskEvaluation:
        self._require_reset()
        if result.episode_id != self.episode_key:
            raise WebShopAdapterError("WebShop result episode mismatch")
        result_key = hashlib.sha256(canonical_json(result).encode("utf-8")).hexdigest()
        cached = self._eval_cache.get(operation_id)
        if cached is not None:
            previous, evaluation = cached
            if previous != result_key:
                raise WebShopAdapterError("WebShop evaluation replayed with a different result")
            return evaluation
        terminal = self._transitions[-1].step if self._transitions else None
        # A partial task_score is useful diagnostics, never a success label.
        task_score = terminal.task_score if terminal is not None else 0.0
        success = terminal is not None and terminal.done and terminal.reward == 1.0
        status = TaskStatus.PASS if success else TaskStatus.FAIL
        failure_class = FailureClass.SUCCESS if success else FailureClass.EFFECTIVE_FAILURE
        raw_document = {
            "schema": "webshop_official_episode_result/v1",
            "case_id": self._case.case_id,
            "split": self._case.split,
            "steps": [record.model_dump(mode="json") for record in self._transitions],
            "success": success,
            "task_score": task_score,
        }
        evaluation = TaskEvaluation(
            draft=OutcomeDraft(
                episode_id=result.episode_id,
                task_status=status,
                failure_class=failure_class,
                per_case_results=[
                    CaseResult(
                        case_id=self._case.case_id,
                        status=status,
                        metrics={"success": 1.0 if success else 0.0, "task_score": task_score},
                    )
                ],
                task_metrics={
                    "success": 1.0 if success else 0.0,
                    "task_score": task_score,
                    "environment_steps": float(len(self._transitions)),
                },
                failure_evidence=None
                if success
                else f"WebShop episode ended without reward==1 ({result.finish_reason})",
            ),
            raw_artifacts=[
                TaskRawArtifact(
                    body_base64=base64.b64encode(
                        canonical_json(raw_document).encode("utf-8")
                    ).decode("ascii"),
                    mime="application/json",
                    artifact_schema="webshop_official_episode_result/v1",
                    producer="webshop.trusted_environment",
                    case_id=self._case.case_id,
                )
            ],
        )
        self._eval_cache[operation_id] = (result_key, evaluation)
        return evaluation

    def classify_infrastructure_error(self, failure: RawFailure) -> FailureClass:
        if failure.stage.startswith(
            ("provider", "transport", "model_runtime", "webshop_dependency", "environment")
        ):
            return FailureClass.INFRASTRUCTURE_ERROR
        return FailureClass.EFFECTIVE_FAILURE

    def leakage_policy(self) -> LeakagePolicy:
        return LeakagePolicy(allow_static_knowledge=False)

    def memory_mutable(self) -> bool:
        if self._memory_access == "split":
            return self._case.split == "train"
        return self._memory_access == "read_write"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._session is not None:
            self._session.close()


class WebShopTaskSuite:
    """Deterministic catalog wrapper for CPU WebShop sessions."""

    component_id = "webshop_task_suite_v1"

    def __init__(
        self,
        backend: WebShopBackend,
        *,
        journal_root: str | Path,
        max_steps: int = 30,
        history_turns: int = 2,
        prompt_contract: WebShopPromptContract = "plain_thought_action_v1",
        memory_access: Literal["split", "none", "read_only", "read_write"] = "split",
    ) -> None:
        if max_steps <= 0 or history_turns < 0:
            raise ValueError("WebShop step/history limits must be non-negative")
        cases = sorted(backend.list_cases(), key=lambda item: item.case_id)
        if not cases or len({case.case_id for case in cases}) != len(cases):
            raise WebShopAdapterError("WebShop suite requires non-empty unique cases")
        digest_provider = getattr(backend, "dataset_digest", None)
        dataset_digest = (
            str(digest_provider())
            if digest_provider is not None
            else hashlib.sha256(b"injected-webshop-backend/v1").hexdigest()
        )
        if len(dataset_digest) != 64:
            raise WebShopAdapterError("WebShop dataset digest must be sha256 text")
        self._backend = backend
        self._cases = {case.case_id: case for case in cases}
        self._journal_root = Path(journal_root)
        self.max_steps = max_steps
        self.history_turns = history_turns
        self.prompt_contract = prompt_contract
        self.memory_access = memory_access
        self._snapshot_config = WebShopSuiteSnapshotConfig(
            dataset_digest=dataset_digest,
            max_steps=max_steps,
            history_turns=history_turns,
            prompt_contract=prompt_contract,
            memory_access=memory_access,
            instances=[
                WebShopInstanceConfig(
                    case_id=case.case_id,
                    split=case.split,
                    goal_index=case.goal_index,
                )
                for case in cases
            ],
        )

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=WEBSHOP_SUITE_ID,
            version=WEBSHOP_SUITE_VERSION,
            interface_version=_INTERFACE_VERSION,
            source=PluginSource(distribution="memrl-framework", source_hash="builtin-webshop-v1"),
            config_schema="webshop_suite_snapshot_config/v1",
            capabilities=["dynamic_environment", "stateful_action_journal", "train_test_split"],
            deterministic=False,
            replayable=True,
        )

    def snapshot(self, config: JsonValue) -> TaskSnapshot:
        public = self._snapshot_config.model_dump(mode="json")
        if config is not None and canonical_json(config) != canonical_json(public):
            raise WebShopAdapterError("WebShop snapshot config does not match loaded dataset")
        digest = hashlib.sha256(canonical_json(public).encode("utf-8")).hexdigest()
        return TaskSnapshot(suite=_suite_ref(), snapshot_hash=digest, config=public)

    def list_instances(self, snapshot: TaskSnapshot) -> Sequence[TaskInstance]:
        if (
            snapshot.suite != _suite_ref()
            or snapshot.snapshot_hash != self.snapshot(None).snapshot_hash
        ):
            raise WebShopAdapterError("WebShop snapshot mismatch")
        return [
            TaskInstance(
                suite=_suite_ref(),
                instance_id=InstanceId(instance.case_id),
                ordinal=ordinal,
                config=instance.model_dump(mode="json"),
            )
            for ordinal, instance in enumerate(self._snapshot_config.instances)
        ]

    def create_environment(
        self, instance: TaskInstance, episode: EpisodeSpec
    ) -> EpisodeEnvironment:
        try:
            case = self._cases[str(instance.instance_id)]
        except KeyError as exc:
            raise WebShopAdapterError(f"unknown WebShop case: {instance.instance_id!r}") from exc
        return WebShopEpisodeEnvironment(
            case,
            episode,
            backend=self._backend,
            journal_root=self._journal_root,
            history_turns=self.history_turns,
            prompt_contract=self.prompt_contract,
            memory_access=self.memory_access,
        )

    def case(self, case_id: str) -> WebShopCase:
        """Return one frozen case for runtime construction and reporting."""
        try:
            return self._cases[case_id]
        except KeyError as exc:
            raise WebShopAdapterError(f"unknown WebShop case: {case_id!r}") from exc

    def aggregate(self, outcomes: Sequence[OutcomeObservation]) -> MetricSet:
        episodes = len(outcomes)
        infrastructure = sum(
            1 for outcome in outcomes if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR
        )
        valid = episodes - infrastructure
        successes = sum(1 for outcome in outcomes if outcome.failure_class is FailureClass.SUCCESS)
        task_scores = [
            outcome.task_metrics.get("task_score", 0.0)
            for outcome in outcomes
            if outcome.failure_class is not FailureClass.INFRASTRUCTURE_ERROR
        ]
        return {
            "episodes": float(episodes),
            "valid_episodes": float(valid),
            "successes": float(successes),
            "infrastructure_errors": float(infrastructure),
            "success_rate": successes / valid if valid else 0.0,
            "mean_task_score": sum(task_scores) / len(task_scores) if task_scores else 0.0,
        }


def _model_message(message: AgentMessage) -> ModelMessage:
    return ModelMessage(
        role=message.role,
        content=message.content,
        tool_call_id=message.tool_call_id,
    )


def _agent_message(message: ModelMessage) -> AgentMessage:
    return AgentMessage(
        role=message.role,
        content=message.content,
        tool_call_id=message.tool_call_id,
    )


class WebShopAgentRuntime:
    """Run the model-facing WebShop loop under one explicit response contract."""

    component_id = WEBSHOP_RUNTIME_ID
    def __init__(
        self,
        case: WebShopCase,
        model_runtime: ModelRuntime,
        *,
        max_steps: int = 30,
        action_max_output_tokens: int = 512,
        train_temperature: float = 1.0,
        evaluation_temperature: float = 0.4,
        prompt_contract: WebShopPromptContract = "plain_thought_action_v1",
    ) -> None:
        if max_steps <= 0 or action_max_output_tokens <= 0:
            raise ValueError("WebShop runtime limits must be positive")
        self._case = case
        self._model_runtime = model_runtime
        self._max_steps = max_steps
        self._action_max_output_tokens = action_max_output_tokens
        self._train_temperature = train_temperature
        self._evaluation_temperature = evaluation_temperature
        self._prompt_contract = prompt_contract

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=WEBSHOP_RUNTIME_ID,
            version=WEBSHOP_SUITE_VERSION,
            interface_version=_INTERFACE_VERSION,
            source=PluginSource(
                distribution="memrl-framework", source_hash="builtin-webshop-runtime-v1"
            ),
            config_schema="webshop_react_agent_runtime/v1",
            capabilities=["dynamic_environment", "text_react", "raw_transport_logging"],
            deterministic=self._model_runtime.manifest.deterministic,
            replayable=self._model_runtime.manifest.replayable,
        )

    @staticmethod
    def _system_memory_text(memory: MemoryContext | None) -> str:
        if memory is None or not memory.injected_text:
            return ""
        return WEBSHOP_SYSTEM_MEMORY_PREFIX + "\n\n" + memory.injected_text

    @classmethod
    def _model_messages(
        cls,
        current: str,
        memory: MemoryContext | None,
    ) -> list[ModelMessage]:
        messages: list[ModelMessage] = []
        system_text = cls._system_memory_text(memory)
        if system_text:
            messages.append(ModelMessage(role="system", content=system_text))
        messages.append(ModelMessage(role="user", content=current))
        return messages

    @staticmethod
    def _execution_events(execution: ModelTurnExecution, turn_index: int) -> Iterator[RuntimeEvent]:
        for raw in [*execution.prior_raw_requests, execution.raw_request]:
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                payload=raw.model_dump(mode="json"),
            )
        yield RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": turn_index})
        for raw in execution.raw_responses:
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                payload=raw.model_dump(mode="json"),
            )
        yield RuntimeEvent(
            kind=RuntimeEventKind.USAGE,
            payload=execution.result.usage.model_dump(mode="json"),
        )

    def run(self, request: AgentRunRequest, tool_gateway: ToolGateway) -> Iterator[RuntimeEvent]:
        transcript = [_model_message(message) for message in request.messages]
        if not transcript:
            yield RuntimeEvent(
                kind=RuntimeEventKind.ERROR,
                payload={"stage": "webshop_runtime", "message": "missing initial messages"},
            )
            return
        for message in transcript:
            yield RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE,
                payload={"message": _agent_message(message).model_dump(mode="json")},
            )
        current_prompt = next(
            (message.content for message in reversed(transcript) if message.role == "user"),
            "",
        )
        model_cap = request.budget.max_agent_turns or self._max_steps
        action_cap = min(self._max_steps, request.budget.max_tool_calls or self._max_steps)
        model_calls = request.resume_turn_offset
        actions = 0
        termination = "max_steps"
        last_step: dict[str, Any] | None = None
        started = time.monotonic()

        while model_calls < model_cap and actions < action_cap:
            remaining: float | None = None
            if request.budget.max_wall_time_seconds is not None:
                remaining = request.budget.max_wall_time_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    termination = "wall_time"
                    break
            model_calls += 1
            request_id = stable_id("webshop-model-turn", request.episode_id, model_calls)
            model_request = ModelTurnRequest(
                request_id=request_id,
                episode_id=request.episode_id,
                messages=self._model_messages(current_prompt, request.memory_context),
                tools=[],
                seed=request.seed,
                max_output_tokens=(
                    self._action_max_output_tokens
                    if request.budget.max_output_tokens is None
                    else min(
                        self._action_max_output_tokens,
                        request.budget.max_output_tokens,
                    )
                ),
                timeout_seconds=remaining,
                temperature=(
                    self._train_temperature
                    if self._case.split == "train"
                    else self._evaluation_temperature
                ),
                top_p=1.0,
                tool_choice="none",
            )
            try:
                execution = self._model_runtime.complete(model_request)
            except ModelTurnTimeoutError as exc:
                for raw in [*exc.record.prior_raw_requests, exc.record.raw_request]:
                    yield RuntimeEvent(
                        kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                        payload=raw.model_dump(mode="json"),
                    )
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROVIDER_TIMEOUT,
                    payload=exc.record.timeout.model_dump(mode="json"),
                )
                termination = "model_timeout"
                break
            except Exception as exc:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "model_runtime",
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                )
                return
            yield from self._execution_events(execution, model_calls)
            assistant = execution.result.message
            if assistant.tool_calls:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "webshop_runtime",
                        "message": "WebShop text runtime received a native tool call",
                    },
                )
                return
            try:
                action = decode_webshop_action(
                    assistant.content,
                    prompt_contract=self._prompt_contract,
                )
            except WebShopActionError:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.MESSAGE,
                    payload={"message": _agent_message(assistant).model_dump(mode="json")},
                )
                # A policy-format miss is a task failure, not an environment or
                # transport error. Finish normally so the trusted evaluator can
                # score it false and the completed trajectory remains available
                # to Memory formation and SFT acquisition.
                termination = "invalid_action_format"
                break
            yield RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE,
                payload={"message": _agent_message(assistant).model_dump(mode="json")},
            )
            call_id = stable_id("webshop-step", request.episode_id, model_calls)
            yield RuntimeEvent(
                kind=RuntimeEventKind.TOOL_REQUEST,
                payload={
                    "call_id": call_id,
                    "tool_name": "webshop_step",
                    "arguments": {"action": action},
                },
            )
            try:
                output = tool_gateway.call("webshop_step", {"action": action}, call_id=call_id)
            except Exception as exc:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "webshop_environment",
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                )
                return
            yield RuntimeEvent(
                kind=RuntimeEventKind.TOOL_RESULT,
                payload={"call_id": call_id, "output_text": output},
            )
            try:
                step = json.loads(output)
            except json.JSONDecodeError as exc:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "webshop_environment",
                        "message": f"invalid step result JSON: {exc}",
                    },
                )
                return
            if not isinstance(step, dict) or step.get("schema") != WEBSHOP_STEP_RESULT_SCHEMA:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "webshop_environment",
                        "message": "WebShop step result schema mismatch",
                    },
                )
                return
            next_prompt = step.get("next_prompt")
            if not isinstance(next_prompt, str) or not next_prompt:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "webshop_environment",
                        "message": "WebShop step result has no next prompt",
                    },
                )
                return
            actions += 1
            current_prompt = next_prompt
            last_step = step
            observation = ModelMessage(role="user", content=current_prompt)
            yield RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE,
                payload={"message": _agent_message(observation).model_dump(mode="json")},
            )
            if bool(step.get("done")):
                termination = "success" if float(step.get("reward", 0.0)) == 1.0 else "done"
                break
        else:
            termination = "max_steps" if actions >= action_cap else "model_call_limit"

        final_text = canonical_json(
            {
                "schema": WEBSHOP_RUNTIME_RESULT_SCHEMA,
                "case_id": self._case.case_id,
                "termination_reason": termination,
                "model_calls": model_calls,
                "environment_steps": actions,
                "last_visible_step": last_step,
            }
        )
        yield RuntimeEvent(
            kind=RuntimeEventKind.FINISHED,
            payload={
                "result": AgentResult(
                    episode_id=request.episode_id,
                    final_text=final_text,
                    num_turns=model_calls,
                    finish_reason=termination,
                ).model_dump(mode="json")
            },
        )
