"""ALFWorld TaskSuite, stateful Environment, and dynamic ReAct runtime."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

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
from memrl.tasks.alfworld import (
    ALFWorldActionError,
    ALFWorldAdapterError,
    ALFWorldBackend,
    ALFWorldCase,
    ALFWorldReset,
    ALFWorldSession,
    ALFWorldSplit,
    ALFWorldStep,
    catalog_digest,
    decode_react_action,
    retrieval_query,
)

ALFWORLD_SUITE_ID = "alfworld"
ALFWORLD_SUITE_VERSION = "0.2.0"
ALFWORLD_RUNTIME_ID = "alfworld-react-agent-runtime-v3"
ALFWORLD_HYBRID_RUNTIME_ID = "alfworld_react_agent_runtime_hybrid_v1"
ALFWORLD_HYBRID_RUNTIME_VERSION = "1.0.0"
ALFWORLD_HYBRID_PROMPT_CONTRACT = "hybrid_seed_system_memory_v1"
ALFWORLD_HYBRID_SYSTEM_MEMORY_PREFIX = (
    "Prior ALFWorld whole-episode experiences follow. Use them only as guidance; "
    "the current goal and observations are authoritative."
)
ALFWORLD_RUNTIME_RESULT_SCHEMA = "alfworld_runtime_result/v1"
ALFWORLD_STEP_RESULT_SCHEMA = "alfworld_step_result/v1"
ALFWORLD_JOURNAL_SCHEMA: Literal["alfworld_action_journal/v1"] = "alfworld_action_journal/v1"
ALFWORLD_PROMPT_MAX_TOKENS = 2_048
_INTERFACE_VERSION = "1"
_THOUGHT_LINE = re.compile(r"^\s*thought\s*:\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)

DEFAULT_ALFWORLD_SYSTEM_PROMPT = ""
_SEED_NO_HISTORY_TEMPLATE = (
    "\n"
    "You are an expert agent operating in the ALFRED Embodied Environment.\n"
    "Your current observation is: {current_observation}\n"
    "Your admissible actions of the current situation are: [{admissible_actions}].\n"
    "\n"
    "Now it's your turn to take an action.\n"
    "Reason step-by-step about the current situation, then choose one admissible action.\n"
    "Your response must use exactly this two-line format and stop after the Action line:\n"
    "Thought: <your reasoning>\n"
    "Action: <one admissible action>\n"
)
_SEED_HISTORY_TEMPLATE = (
    "\n"
    "You are an expert agent operating in the ALFRED Embodied Environment. Your task "
    "is to: {task_description}\n"
    "Prior to this step, you have already taken {step_count} step(s). Below are the most "
    "recent {history_length} observations and the corresponding actions you took: "
    "{action_history}\n"
    "You are now at step {current_step} and your current observation is: "
    "{current_observation}\n"
    "Your admissible actions of the current situation are: [{admissible_actions}].\n"
    "\n"
    "Now it's your turn to take an action.\n"
    "Reason step-by-step about the current situation, then choose one admissible action.\n"
    "Your response must use exactly this two-line format and stop after the Action line:\n"
    "Thought: <your reasoning>\n"
    "Action: <one admissible action>\n"
)
SEED_ALFWORLD_TEMPLATE_NO_HISTORY_SHA256 = (
    "3133cba61561e67a26c0647ba9e419f19a413932d0bd9a04753cb4d05bda1b66"
)
SEED_ALFWORLD_TEMPLATE_HISTORY_SHA256 = (
    "fb529de6b1cebd8258ff09ca0561789f5cc2d2595641ed6a2e54a16fe5475e16"
)


def _seed_envelope_pattern(template: str) -> re.Pattern[str]:
    pattern = re.escape(template)
    replacements = {
        "current_observation": r"(?P<current_observation>.*)",
        "admissible_actions": r"(?P<admissible_actions>.*)",
        "task_description": r"(?P<task_description>.*?)",
        "step_count": r"(?P<step_count>\d+)",
        "history_length": r"(?P<history_length>\d+)",
        "action_history": r"(?P<action_history>.*?)",
        "current_step": r"(?P<current_step>\d+)",
    }
    for name, replacement in replacements.items():
        pattern = pattern.replace(re.escape("{" + name + "}"), replacement)
    return re.compile(r"\A" + pattern + r"\Z", re.DOTALL)


_SEED_ENVELOPE_PATTERNS = (
    _seed_envelope_pattern(_SEED_NO_HISTORY_TEMPLATE),
    _seed_envelope_pattern(_SEED_HISTORY_TEMPLATE),
)
_SEED_HISTORY_BLOCK = re.compile(r"(?m)(?=^\[Observation \d+: ')")
_MEMORY_ENTRY_TRUNCATION = "\n[Memory entry truncated for the exact prompt budget]"
_MIN_VISIBLE_MEMORY_CHARS = 96
_MEMORY_ENTRY_CHAR_CAPS = (3_072, 2_048, 1_536, 1_024, 768, 512, 384, 256, 192, 128, 96)


class UserMessageTokenCounter(Protocol):
    """Exact token count after the sealed one-user chat template."""

    def count_user_message_tokens(self, text: str) -> int: ...


class ChatMessageTokenCounter(UserMessageTokenCounter, Protocol):
    """Exact served-chat count for the complete ordered message list."""

    def count_chat_message_tokens(self, messages: Sequence[ModelMessage]) -> int: ...


def hybrid_alfworld_prompt_digest() -> str:
    """Bind the unchanged SEED user templates and hybrid system Memory text."""
    document = {
        "contract": ALFWORLD_HYBRID_PROMPT_CONTRACT,
        "seed_prompt_digest": seed_alfworld_prompt_digest(),
        "system_memory_prefix": ALFWORLD_HYBRID_SYSTEM_MEMORY_PREFIX,
        "message_layout": "optional_system_memory_then_single_seed_user",
    }
    return hashlib.sha256(canonical_json(document).encode("utf-8")).hexdigest()


def _seed_history_variant(message: str, keep: int) -> tuple[str, int]:
    """Keep the newest ``keep`` history blocks without changing template text."""
    if keep < 0:
        raise ValueError("SEED history keep count must be non-negative")
    match = _SEED_ENVELOPE_PATTERNS[1].fullmatch(message)
    if match is None:
        return message, 0
    values = match.groupdict()
    declared = int(values["history_length"])
    action_history = values["action_history"]
    starts = [item.start() for item in _SEED_HISTORY_BLOCK.finditer(action_history)]
    if len(starts) != declared:
        raise ALFWorldAdapterError("SEED action-history structure does not match its count")
    blocks = [
        action_history[start:end].rstrip("\n")
        for start, end in zip(starts, [*starts[1:], len(action_history)], strict=True)
    ]
    retained = blocks[-min(keep, len(blocks)) :] if keep else []
    return (
        _SEED_HISTORY_TEMPLATE.format(
            task_description=values["task_description"],
            step_count=values["step_count"],
            history_length=len(retained),
            action_history="\n".join(retained),
            current_step=values["current_step"],
            current_observation=values["current_observation"],
            admissible_actions=values["admissible_actions"],
        ),
        len(retained),
    )


def _bounded_memory_entry(text: str, cap: int) -> str:
    if len(text) <= cap:
        return text
    if cap <= len(_MEMORY_ENTRY_TRUNCATION):
        return text[:cap]
    return text[: cap - len(_MEMORY_ENTRY_TRUNCATION)].rstrip() + _MEMORY_ENTRY_TRUNCATION


def seed_alfworld_prompt_digest() -> str:
    """Return the identity of the two formal ALFWorld user templates."""
    actual = (
        hashlib.sha256(_SEED_NO_HISTORY_TEMPLATE.encode("utf-8")).hexdigest(),
        hashlib.sha256(_SEED_HISTORY_TEMPLATE.encode("utf-8")).hexdigest(),
    )
    expected = (
        SEED_ALFWORLD_TEMPLATE_NO_HISTORY_SHA256,
        SEED_ALFWORLD_TEMPLATE_HISTORY_SHA256,
    )
    if actual != expected:
        raise ALFWorldAdapterError("SEED ALFWorld prompt templates changed without versioning")
    return hashlib.sha256(canonical_json(actual).encode("utf-8")).hexdigest()


def _seed_admissible_text(admissible_actions: Sequence[str]) -> str:
    return "\n ".join(f"'{action}'" for action in admissible_actions if action != "help")


def format_alfworld_user_message(
    observation: str,
    admissible_actions: Sequence[str],
    *,
    initial: bool,
    task_description: str = "",
    history: Sequence[tuple[str, str]] = (),
) -> str:
    """Render the formal single-user ALFWorld ReAct prompt."""
    if initial or not history:
        return _SEED_NO_HISTORY_TEMPLATE.format(
            current_observation=observation,
            admissible_actions=_seed_admissible_text(admissible_actions),
        )
    recent = history[-5:]
    start = len(history) - len(recent)
    action_history = "\n".join(
        f"[Observation {start + index + 1}: '{item_observation}', "
        f"Action {start + index + 1}: '{action}']"
        for index, (item_observation, action) in enumerate(recent)
    )
    return _SEED_HISTORY_TEMPLATE.format(
        task_description=task_description,
        step_count=len(history),
        history_length=len(recent),
        action_history=action_history,
        current_step=len(history) + 1,
        current_observation=observation,
        admissible_actions=_seed_admissible_text(admissible_actions),
    )


def strip_alfworld_admissible_actions(message: str) -> str:
    """Extract the current observation and omit transient affordance/history lists."""
    for pattern in _SEED_ENVELOPE_PATTERNS:
        match = pattern.fullmatch(message)
        if match is not None:
            return match.group("current_observation").strip()
    raise ALFWorldAdapterError(
        "model-visible ALFWorld message does not match the frozen SEED prompt envelope"
    )


def _normalized_assistant(content: str, action: str) -> ModelMessage:
    match = _THOUGHT_LINE.search(content)
    thought = (
        " ".join(match.group(1).strip().split())
        if match is not None and match.group(1).strip()
        else "Follow the task constraints and choose one concrete action."
    )
    return ModelMessage(
        role="assistant",
        content=f"Thought: {thought[:400]}\nAction: {action}",
    )


class ALFWorldInstanceConfig(StrictModel):
    """Public portable identity for one ALFWorld game."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    case_id: str = Field(min_length=1)
    split: ALFWorldSplit
    task_family: str = Field(min_length=1)
    locator_digest: str = Field(min_length=64, max_length=64)


class ALFWorldSuiteSnapshotConfig(StrictModel):
    """Public frozen benchmark configuration; private paths never appear."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    dataset_digest: str = Field(min_length=64, max_length=64)
    environment_digest: str = Field(min_length=64, max_length=64)
    prompt_digest: str = Field(min_length=64, max_length=64)
    decoder_policy: Literal["single_action_line_v1"] = "single_action_line_v1"
    include_few_shot: Literal[False] = False
    max_steps: int = Field(gt=0)
    max_invalid_actions: int = Field(ge=0)
    history_turns: int = Field(gt=0)
    action_max_output_tokens: int = Field(gt=0)
    instances: list[ALFWorldInstanceConfig] = Field(min_length=1)


class _JournalTransition(StrictModel):
    operation_id: str = Field(min_length=1)
    action: str
    step: ALFWorldStep


class _Journal(StrictModel):
    journal_schema: Literal["alfworld_action_journal/v1"] = ALFWORLD_JOURNAL_SCHEMA
    episode_key: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    transitions: list[_JournalTransition] = Field(default_factory=list)


def _suite_ref() -> TaskSuiteRef:
    return TaskSuiteRef(
        suite_id=SuiteId(ALFWORLD_SUITE_ID),
        plugin_version=ALFWORLD_SUITE_VERSION,
        interface_version=_INTERFACE_VERSION,
    )


def _step_document(action: str, step: ALFWorldStep, index: int) -> dict[str, JsonValue]:
    return {
        "schema": ALFWORLD_STEP_RESULT_SCHEMA,
        "accepted": True,
        "transition_index": index,
        "action": action,
        "observation": step.observation,
        "admissible_actions": list(step.admissible_commands),
        "reward": step.reward,
        "done": step.done,
        "won": step.won,
    }


class ALFWorldEpisodeEnvironment:
    """One fixed game plus a durable reset-and-replay action journal."""

    def __init__(
        self,
        case: ALFWorldCase,
        episode: EpisodeSpec,
        *,
        backend: ALFWorldBackend,
        journal_root: Path,
        system_prompt: str,
    ) -> None:
        self._case = case
        self._episode = episode
        self._backend = backend
        self._journal_root = journal_root
        self._system_prompt = system_prompt
        self._session: ALFWorldSession | None = None
        self._reset: ALFWorldReset | None = None
        self._transitions: list[_JournalTransition] = []
        self._admissible_commands: list[str] = []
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
        path = self._journal_path
        if not path.exists():
            return _Journal(episode_key=self.episode_key, case_id=self._case.case_id)
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            journal = _Journal.model_validate(document)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ALFWorldAdapterError(f"invalid ALFWorld action journal: {path.name}") from exc
        if journal.episode_key != self.episode_key or journal.case_id != self._case.case_id:
            raise ALFWorldAdapterError("ALFWorld action journal identity mismatch")
        return journal

    def _write_journal(self) -> None:
        self._journal_root.mkdir(parents=True, exist_ok=True)
        journal = _Journal(
            episode_key=self.episode_key,
            case_id=self._case.case_id,
            transitions=self._transitions,
        )
        target = self._journal_path
        temporary = target.with_suffix(f".tmp-{os.getpid()}")
        data = canonical_json(journal.model_dump(mode="json"))
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        directory_fd = os.open(self._journal_root, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def prepare(self) -> EpisodeResources:
        if self._session is not None:
            return self._resources()
        self._session = self._backend.open_session(self._case)
        self._reset = self._session.reset()
        self._admissible_commands = list(self._reset.admissible_commands)
        journal = self._load_journal()
        replayed: list[_JournalTransition] = []
        for record in journal.transitions:
            if replayed and (replayed[-1].step.done or replayed[-1].step.won):
                raise ALFWorldAdapterError(
                    "ALFWorld journal contains actions after a terminal step"
                )
            actual = self._session.step(record.action)
            if canonical_json(actual) != canonical_json(record.step):
                raise ALFWorldAdapterError(
                    "ALFWorld journal replay diverged from the recorded authoritative transition"
                )
            replayed.append(record)
            self._admissible_commands = list(actual.admissible_commands)
            result = ToolExecutionResult(
                output_text=canonical_json(_step_document(record.action, actual, len(replayed))),
                metadata={"case_id": self._case.case_id, "replayed": True},
            )
            self._tool_cache[record.operation_id] = (record.action, result)
        self._transitions = replayed
        return self._resources()

    def _resources(self) -> EpisodeResources:
        digest = hashlib.sha256(
            canonical_json([self.episode_key, self._case.case_id]).encode("utf-8")
        ).hexdigest()
        return EpisodeResources(
            workspace_ref=f"alfworld://workspace/{digest[:24]}",
            extra={
                "case_id": self._case.case_id,
                "task_family": self._case.task_family,
                "split": self._case.split,
            },
        )

    def _require_reset(self) -> None:
        if self._session is None or self._reset is None:
            raise ALFWorldAdapterError("ALFWorld environment must be prepared before use")

    def initial_agent_input(self) -> AgentInput:
        self._require_reset()
        assert self._reset is not None
        history: list[tuple[str, str]] = []
        prior_observation = self._reset.observation
        for record in self._transitions:
            history.append((prior_observation, record.action))
            prior_observation = record.step.observation
        current_admissible = (
            self._transitions[-1].step.admissible_commands
            if self._transitions
            else self._reset.admissible_commands
        )
        prompt = format_alfworld_user_message(
            prior_observation,
            current_admissible,
            initial=not history,
            task_description=self._reset.goal,
            history=history,
        )
        return AgentInput(messages=[AgentMessage(role="user", content=prompt)])

    def retrieval_query_text(self) -> str:
        self._require_reset()
        assert self._reset is not None
        return retrieval_query(
            self._case.task_family,
            self._reset.goal,
            self._reset.observation,
        )

    def pre_agent_termination(self) -> AgentResult | None:
        """Finish a resumed episode whose authoritative terminal step is durable."""
        self._require_reset()
        if not self._transitions:
            return None
        record = self._transitions[-1]
        terminal = record.step
        if not (terminal.done or terminal.won):
            return None
        termination = "won" if terminal.won else "done"
        final_text = canonical_json(
            {
                "schema": ALFWORLD_RUNTIME_RESULT_SCHEMA,
                "case_id": self._case.case_id,
                "task_family": self._case.task_family,
                "termination_reason": termination,
                "model_calls": 0,
                "environment_steps": len(self._transitions),
                "last_visible_step": _step_document(
                    record.action, terminal, len(self._transitions)
                ),
            }
        )
        return AgentResult(
            episode_id=self.episode_key,
            final_text=final_text,
            num_turns=0,
            finish_reason=termination,
        )

    def tool_bindings(self) -> Sequence[ToolBinding]:
        return [
            ToolBinding(
                spec=ToolSpec(
                    name="alfworld_step",
                    description=(
                        "Execute one parsed textual action in the trusted ALFWorld environment."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {"action": {"type": "string"}},
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                ),
                executor="alfworld.step",
            )
        ]

    def execute_tool(
        self, executor: str, arguments: dict[str, Any], *, operation_id: str
    ) -> ToolExecutionResult:
        self._require_reset()
        if executor != "alfworld.step":
            raise ALFWorldAdapterError(f"unknown ALFWorld executor: {executor!r}")
        action_value = arguments.get("action")
        if not isinstance(action_value, str):
            raise ALFWorldActionError("ALFWorld step action must be text")
        action = action_value
        cached = self._tool_cache.get(operation_id)
        if cached is not None:
            previous_action, result = cached
            if previous_action != action:
                raise ALFWorldAdapterError("ALFWorld operation replayed with a different action")
            return result
        if self._transitions and (
            self._transitions[-1].step.done or self._transitions[-1].step.won
        ):
            raise ALFWorldAdapterError("ALFWorld action attempted after terminal state")
        assert self._session is not None
        step = self._session.step(action)
        record = _JournalTransition(operation_id=operation_id, action=action, step=step)
        self._transitions.append(record)
        self._admissible_commands = list(step.admissible_commands)
        self._write_journal()
        result = ToolExecutionResult(
            output_text=canonical_json(
                {
                    **_step_document(action, step, len(self._transitions)),
                    "next_prompt": self.initial_agent_input().messages[0].content,
                }
            ),
            metadata={"case_id": self._case.case_id, "accepted": True},
        )
        self._tool_cache[operation_id] = (action, result)
        return result

    def evaluate(self, result: AgentResult, *, operation_id: str) -> TaskEvaluation:
        self._require_reset()
        if result.episode_id != self.episode_key:
            raise ALFWorldAdapterError("ALFWorld result episode mismatch")
        result_key = hashlib.sha256(canonical_json(result).encode("utf-8")).hexdigest()
        cached = self._eval_cache.get(operation_id)
        if cached is not None:
            previous_key, evaluation = cached
            if previous_key != result_key:
                raise ALFWorldAdapterError("ALFWorld evaluation replayed with a different result")
            return evaluation
        try:
            runtime_result = json.loads(result.final_text)
        except json.JSONDecodeError as exc:
            raise ALFWorldAdapterError("ALFWorld runtime result is not JSON") from exc
        if (
            not isinstance(runtime_result, dict)
            or runtime_result.get("schema") != ALFWORLD_RUNTIME_RESULT_SCHEMA
            or runtime_result.get("case_id") != self._case.case_id
        ):
            raise ALFWorldAdapterError("ALFWorld runtime result schema or case mismatch")
        terminal = self._transitions[-1].step if self._transitions else None
        success = terminal is not None and terminal.won
        status = TaskStatus.PASS if success else TaskStatus.FAIL
        failure_class = FailureClass.SUCCESS if success else FailureClass.EFFECTIVE_FAILURE
        raw_document = {
            "schema": "alfworld_official_episode_result/v1",
            "case_id": self._case.case_id,
            "split": self._case.split,
            "task_family": self._case.task_family,
            "runtime_termination": runtime_result.get("termination_reason"),
            "steps": [record.model_dump(mode="json") for record in self._transitions],
            "success": success,
        }
        raw = canonical_json(raw_document).encode("utf-8")
        evaluation = TaskEvaluation(
            draft=OutcomeDraft(
                episode_id=result.episode_id,
                task_status=status,
                failure_class=failure_class,
                per_case_results=[
                    CaseResult(
                        case_id=self._case.case_id,
                        status=status,
                        metrics={"accuracy": 1.0 if success else 0.0},
                    )
                ],
                task_metrics={
                    "accuracy": 1.0 if success else 0.0,
                    "environment_steps": float(len(self._transitions)),
                },
                failure_evidence=None
                if success
                else f"ALFWorld episode ended without won=true ({result.finish_reason})",
            ),
            raw_artifacts=[
                TaskRawArtifact(
                    body_base64=base64.b64encode(raw).decode("ascii"),
                    mime="application/json",
                    artifact_schema="alfworld_official_episode_result/v1",
                    producer="alfworld.trusted_environment",
                    case_id=self._case.case_id,
                )
            ],
        )
        self._eval_cache[operation_id] = (result_key, evaluation)
        return evaluation

    def classify_infrastructure_error(self, failure: RawFailure) -> FailureClass:
        infrastructure = (
            "provider",
            "transport",
            "credential",
            "model_runtime",
            "alfworld_dependency",
            "alfworld_environment",
            "environment",
        )
        if failure.stage.startswith(infrastructure):
            return FailureClass.INFRASTRUCTURE_ERROR
        return FailureClass.EFFECTIVE_FAILURE

    def leakage_policy(self) -> LeakagePolicy:
        return LeakagePolicy(
            forbidden_path_patterns=[
                "**/*expert_plan*",
                "**/*admissible_commands*",
                "**/*gamefile*",
            ],
            allow_static_knowledge=False,
        )

    def memory_mutable(self) -> bool:
        return self._case.split == "train"

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._session is not None:
                self._session.close()


class ALFWorldTaskSuite:
    """Deterministic ALFWorld suite across train/ID/OOD official splits."""

    component_id = "alfworld_task_suite_v1"

    def __init__(
        self,
        backend: ALFWorldBackend,
        *,
        journal_root: str | Path,
        system_prompt: str = DEFAULT_ALFWORLD_SYSTEM_PROMPT,
        max_steps: int = 50,
        max_invalid_actions: int = 0,
        history_turns: int = 5,
        action_max_output_tokens: int = 512,
    ) -> None:
        if (
            max_steps <= 0
            or max_invalid_actions != 0
            or history_turns != 5
            or action_max_output_tokens != 512
        ):
            raise ValueError("ALFWorld runtime must match SEED: retry=0, history=5, output=512")
        if system_prompt:
            raise ValueError("SEED-compatible ALFWorld uses exactly one user message")
        cases = sorted(backend.list_cases(), key=lambda item: item.case_id)
        if not cases or len({case.case_id for case in cases}) != len(cases):
            raise ALFWorldAdapterError("ALFWorld suite requires non-empty unique cases")
        self._backend = backend
        self._cases = {case.case_id: case for case in cases}
        self._journal_root = Path(journal_root)
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_invalid_actions = max_invalid_actions
        self.history_turns = history_turns
        self.action_max_output_tokens = action_max_output_tokens
        self._snapshot_config = ALFWorldSuiteSnapshotConfig(
            dataset_digest=catalog_digest(cases),
            environment_digest=self._environment_digest(),
            prompt_digest=seed_alfworld_prompt_digest(),
            max_steps=max_steps,
            max_invalid_actions=max_invalid_actions,
            history_turns=history_turns,
            action_max_output_tokens=action_max_output_tokens,
            instances=[
                ALFWorldInstanceConfig(
                    case_id=case.case_id,
                    split=case.split,
                    task_family=case.task_family,
                    locator_digest=case.locator_digest,
                )
                for case in cases
            ],
        )

    def _environment_digest(self) -> str:
        provider = getattr(self._backend, "environment_digest", None)
        if provider is None:
            return hashlib.sha256(b"injected-alfworld-backend/v1").hexdigest()
        digest = provider()
        if not isinstance(digest, str) or len(digest) != 64:
            raise ALFWorldAdapterError("ALFWorld backend environment digest must be sha256 hex")
        return digest

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=ALFWORLD_SUITE_ID,
            version=ALFWORLD_SUITE_VERSION,
            interface_version=_INTERFACE_VERSION,
            source=PluginSource(distribution="memrl-framework", source_hash="builtin-alfworld-v2"),
            config_schema="alfworld_suite_snapshot_config/v2",
            capabilities=[
                "dynamic_environment",
                "official_splits",
                "stateful_action_journal",
                "train_heldout_split",
            ],
            deterministic=False,
            replayable=True,
        )

    def snapshot(self, config: JsonValue) -> TaskSnapshot:
        public = self._snapshot_config.model_dump(mode="json")
        if config is not None and canonical_json(config) != canonical_json(public):
            raise ALFWorldAdapterError("ALFWorld snapshot config does not match loaded dataset")
        digest = hashlib.sha256(canonical_json(public).encode("utf-8")).hexdigest()
        return TaskSnapshot(suite=_suite_ref(), snapshot_hash=digest, config=public)

    def list_instances(self, snapshot: TaskSnapshot) -> Sequence[TaskInstance]:
        if (
            snapshot.suite != _suite_ref()
            or snapshot.snapshot_hash != self.snapshot(None).snapshot_hash
        ):
            raise ALFWorldAdapterError("ALFWorld snapshot mismatch")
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
        case = self.case(str(instance.instance_id))
        return ALFWorldEpisodeEnvironment(
            case,
            episode,
            backend=self._backend,
            journal_root=self._journal_root,
            system_prompt=self.system_prompt,
        )

    def case(self, case_id: str) -> ALFWorldCase:
        try:
            return self._cases[case_id]
        except KeyError as exc:
            raise ALFWorldAdapterError(f"unknown ALFWorld case: {case_id!r}") from exc

    def aggregate(self, outcomes: Sequence[OutcomeObservation]) -> MetricSet:
        episodes = len(outcomes)
        infrastructure = sum(
            1 for outcome in outcomes if outcome.failure_class is FailureClass.INFRASTRUCTURE_ERROR
        )
        valid = episodes - infrastructure
        successes = sum(1 for outcome in outcomes if outcome.failure_class is FailureClass.SUCCESS)
        return {
            "episodes": float(episodes),
            "valid_episodes": float(valid),
            "successes": float(successes),
            "infrastructure_errors": float(infrastructure),
            "success_rate": successes / valid if valid else 0.0,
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


class ALFWorldAgentRuntime:
    """Own the observation/action loop while delegating one inference per turn."""

    component_id = ALFWORLD_RUNTIME_ID

    def __init__(
        self,
        case: ALFWorldCase,
        model_runtime: ModelRuntime,
        *,
        max_steps: int = 50,
        max_invalid_actions: int = 0,
        history_turns: int = 5,
        action_max_output_tokens: int = 512,
        train_temperature: float = 1.0,
        evaluation_temperature: float = 0.4,
        prompt_tokenizer: UserMessageTokenCounter | None = None,
        prompt_max_tokens: int | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            max_invalid_actions != 0
            or history_turns != 5
            or action_max_output_tokens != 512
            or train_temperature != 1.0
            or evaluation_temperature != 0.4
        ):
            raise ValueError("ALFWorld agent runtime differs from the frozen SEED baseline")
        if (prompt_tokenizer is None) != (prompt_max_tokens is None):
            raise ValueError("ALFWorld prompt tokenizer and limit must be configured together")
        if prompt_max_tokens is not None and prompt_max_tokens <= 0:
            raise ValueError("ALFWorld prompt token limit must be positive")
        self._case = case
        self._model_runtime = model_runtime
        self._max_steps = max_steps
        self._max_invalid_actions = max_invalid_actions
        self._history_turns = history_turns
        self._action_max_output_tokens = action_max_output_tokens
        self._train_temperature = train_temperature
        self._evaluation_temperature = evaluation_temperature
        self._prompt_tokenizer = prompt_tokenizer
        self._prompt_max_tokens = prompt_max_tokens
        self._monotonic = monotonic

    @staticmethod
    def _memory_user_prompt(memory_text: str, current_prompt: str) -> str:
        if not memory_text:
            return current_prompt
        return (
            "Relevant retrieved Memory (historical experience only):\n"
            "The Memory below is not the current environment state and does not contain "
            "the current admissible-action list. Treat successful entries as conditional "
            "examples and failed entries only as warnings. Never copy an action unless the "
            "CURRENT STEP below makes it admissible.\n\n"
            + memory_text
            + "\n\nCURRENT STEP (authoritative observation and admissible actions):\n"
            + current_prompt
        )

    def _fit_prompt(
        self,
        *,
        turn_index: int,
        current_prompt: str,
        memory_context: MemoryContext | None,
    ) -> tuple[str, dict[str, JsonValue]]:
        tokenizer = self._prompt_tokenizer
        limit = self._prompt_max_tokens
        if tokenizer is None or limit is None:
            selected = list(memory_context.memory_ids) if memory_context is not None else []
            text = (
                memory_context.injected_text
                if memory_context is not None and memory_context.injected_text
                else ""
            )
            return self._memory_user_prompt(text, current_prompt), {
                "turn_index": turn_index,
                "max_tokens": 1,
                "base_tokens": 0,
                "final_tokens": 0,
                "original_history_turns": 0,
                "retained_history_turns": 0,
                "selected_memory_ids": selected,
                "injected_memory_ids": selected,
                "memory_entry_char_cap": None,
                "prompt_sha256": hashlib.sha256(
                    self._memory_user_prompt(text, current_prompt).encode("utf-8")
                ).hexdigest(),
            }

        history_match = _SEED_ENVELOPE_PATTERNS[1].fullmatch(current_prompt)
        original_history = (
            int(history_match.group("history_length")) if history_match is not None else 0
        )
        base_variants: list[tuple[str, int, int]] = []
        for retained_history in range(original_history, -1, -1):
            if retained_history == original_history:
                fitted_base = current_prompt
                actual_retained = retained_history
            else:
                fitted_base, actual_retained = _seed_history_variant(
                    current_prompt, retained_history
                )
            if actual_retained != retained_history:
                raise ALFWorldAdapterError("SEED history compaction retained the wrong count")
            base_tokens = tokenizer.count_user_message_tokens(fitted_base)
            if base_tokens <= limit:
                base_variants.append((fitted_base, retained_history, base_tokens))
        if not base_variants:
            raise ALFWorldAdapterError(
                "mandatory current observation and admissible actions exceed prompt_max_tokens"
            )

        selected_ids = list(memory_context.memory_ids) if memory_context is not None else []
        original_memory = (
            memory_context.injected_text
            if memory_context is not None and memory_context.injected_text
            else ""
        )
        if not original_memory:
            fitted_base, retained_history, base_tokens = base_variants[0]
            return fitted_base, {
                "turn_index": turn_index,
                "max_tokens": limit,
                "base_tokens": base_tokens,
                "final_tokens": base_tokens,
                "original_history_turns": original_history,
                "retained_history_turns": retained_history,
                "selected_memory_ids": selected_ids,
                "injected_memory_ids": [],
                "memory_entry_char_cap": None,
                "prompt_sha256": hashlib.sha256(fitted_base.encode("utf-8")).hexdigest(),
            }

        def evidence(
            prompt: str,
            *,
            base_tokens: int,
            final_tokens: int,
            retained_history: int,
            retained_entries: int,
            cap: int | None,
        ) -> tuple[str, dict[str, JsonValue]]:
            return prompt, {
                "turn_index": turn_index,
                "max_tokens": limit,
                "base_tokens": base_tokens,
                "final_tokens": final_tokens,
                "original_history_turns": original_history,
                "retained_history_turns": retained_history,
                "selected_memory_ids": selected_ids,
                "injected_memory_ids": selected_ids[:retained_entries],
                "memory_entry_char_cap": cap,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            }

        if memory_context is None or memory_context.prompt_layout is None:
            for fitted_base, retained_history, base_tokens in base_variants:
                prompt = self._memory_user_prompt(original_memory, fitted_base)
                final_tokens = tokenizer.count_user_message_tokens(prompt)
                if final_tokens <= limit:
                    return evidence(
                        prompt,
                        base_tokens=base_tokens,
                        final_tokens=final_tokens,
                        retained_history=retained_history,
                        retained_entries=len(selected_ids),
                        cap=None,
                    )
            raise ALFWorldAdapterError(
                "over-budget Memory context has no structured layout for safe fitting"
            )

        layout = memory_context.prompt_layout
        if len(layout.entry_texts) != len(selected_ids):
            raise ALFWorldAdapterError("Memory prompt layout is not aligned with selected IDs")

        def fit_entries(
            fitted_base: str,
            *,
            retained_history: int,
            base_tokens: int,
            retained_entries: int,
        ) -> tuple[str, dict[str, JsonValue]] | None:
            entry_texts = layout.entry_texts[:retained_entries]
            max_cap = max((len(text) for text in entry_texts), default=0)
            caps: list[int | None] = [None]
            caps.extend(
                cap for cap in _MEMORY_ENTRY_CHAR_CAPS if _MIN_VISIBLE_MEMORY_CHARS <= cap < max_cap
            )
            for cap in caps:
                bounded = (
                    entry_texts
                    if cap is None
                    else [_bounded_memory_entry(text, cap) for text in entry_texts]
                )
                memory_text = type(layout)(
                    header=layout.header,
                    entry_texts=bounded,
                    footer=layout.footer,
                ).render()
                prompt = self._memory_user_prompt(memory_text, fitted_base)
                final_tokens = tokenizer.count_user_message_tokens(prompt)
                if final_tokens <= limit:
                    return evidence(
                        prompt,
                        base_tokens=base_tokens,
                        final_tokens=final_tokens,
                        retained_history=retained_history,
                        retained_entries=retained_entries,
                        cap=cap,
                    )
            return None

        # Selection identity outranks old SEED history.  Try all selected
        # Memories against progressively shorter histories before dropping any
        # selected ID.  Each candidate is counted exactly, so this search makes
        # no invalid monotonicity assumption about BPE tokenization.
        for fitted_base, retained_history, base_tokens in base_variants:
            fitted = fit_entries(
                fitted_base,
                retained_history=retained_history,
                base_tokens=base_tokens,
                retained_entries=len(selected_ids),
            )
            if fitted is not None:
                return fitted

        # Only after history reaches zero may lower-ranked Memories be removed.
        fitted_base, retained_history, base_tokens = base_variants[-1]
        for retained_entries in range(len(selected_ids) - 1, 0, -1):
            fitted = fit_entries(
                fitted_base,
                retained_history=retained_history,
                base_tokens=base_tokens,
                retained_entries=retained_entries,
            )
            if fitted is not None:
                return fitted
        raise ALFWorldAdapterError(
            "prompt_max_tokens cannot preserve even the highest-ranked compact Memory"
        )

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=ALFWORLD_RUNTIME_ID,
            version=ALFWORLD_SUITE_VERSION,
            interface_version=_INTERFACE_VERSION,
            source=PluginSource(distribution="memrl-framework", source_hash="builtin-alfworld-v3"),
            config_schema="alfworld_react_agent_runtime/v3",
            capabilities=["dynamic_environment", "text_react", "raw_transport_logging"],
            deterministic=self._model_runtime.manifest.deterministic,
            replayable=self._model_runtime.manifest.replayable,
        )

    def _model_messages(
        self,
        fitted_prompt: str,
        memory_context: MemoryContext | None,
    ) -> list[ModelMessage]:
        """Render the ALFWorld history as a single user message."""
        del memory_context
        return [ModelMessage(role="user", content=fitted_prompt)]

    @staticmethod
    def _execution_events(execution: ModelTurnExecution, turn_index: int) -> Iterator[RuntimeEvent]:
        for raw_request in [*execution.prior_raw_requests, execution.raw_request]:
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                payload=raw_request.model_dump(mode="json"),
            )
        yield RuntimeEvent(kind=RuntimeEventKind.TURN_START, payload={"turn_index": turn_index})
        for response in execution.raw_responses:
            yield RuntimeEvent(
                kind=RuntimeEventKind.PROVIDER_RAW_RESPONSE,
                payload=response.model_dump(mode="json"),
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
                payload={"stage": "alfworld_runtime", "message": "missing initial messages"},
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
        model_cap = request.budget.max_agent_turns or self._max_steps + self._max_invalid_actions
        action_cap = min(self._max_steps, request.budget.max_tool_calls or self._max_steps)
        model_calls = request.resume_turn_offset
        actions = 0
        termination = "max_steps"
        last_step: dict[str, Any] | None = None
        started = self._monotonic()

        while model_calls < model_cap and actions < action_cap:
            if request.budget.max_wall_time_seconds is not None:
                remaining = request.budget.max_wall_time_seconds - (self._monotonic() - started)
                if remaining <= 0:
                    termination = "wall_time"
                    break
            else:
                remaining = None
            model_calls += 1
            request_id = stable_id("alfworld-model-turn", request.episode_id, model_calls)
            try:
                fitted_prompt, prompt_budget = self._fit_prompt(
                    turn_index=model_calls,
                    current_prompt=current_prompt,
                    memory_context=request.memory_context,
                )
            except (ALFWorldAdapterError, ValueError) as exc:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={"stage": "alfworld_prompt_budget", "message": str(exc)},
                )
                return
            if self._prompt_tokenizer is not None:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.PROMPT_BUDGET,
                    payload=prompt_budget,
                )
            model_request = ModelTurnRequest(
                request_id=request_id,
                episode_id=request.episode_id,
                messages=self._model_messages(fitted_prompt, request.memory_context),
                tools=[],
                seed=request.seed,
                max_output_tokens=(
                    self._action_max_output_tokens
                    if request.budget.max_output_tokens is None
                    else min(self._action_max_output_tokens, request.budget.max_output_tokens)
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
                for raw in getattr(exc, "prior_raw_requests", []):
                    yield RuntimeEvent(
                        kind=RuntimeEventKind.PROVIDER_RAW_REQUEST,
                        payload=raw.model_dump(mode="json"),
                    )
                for attr, kind in (
                    ("raw_request", RuntimeEventKind.PROVIDER_RAW_REQUEST),
                    ("raw_response", RuntimeEventKind.PROVIDER_RAW_RESPONSE),
                ):
                    attached_raw = getattr(exc, attr, None)
                    if attached_raw is not None:
                        yield RuntimeEvent(kind=kind, payload=attached_raw.model_dump(mode="json"))
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "model_runtime",
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                )
                return
            if self._prompt_tokenizer is not None:
                expected_input_tokens = int(prompt_budget["final_tokens"])
                observed_input_tokens = execution.result.usage.input_tokens
                if observed_input_tokens != expected_input_tokens:
                    yield from self._execution_events(execution, model_calls)
                    yield RuntimeEvent(
                        kind=RuntimeEventKind.ERROR,
                        payload={
                            "stage": "alfworld_prompt_token_accounting",
                            "message": (
                                "served /v1/tokenize chat count does not match provider "
                                f"usage.input_tokens: expected={expected_input_tokens} "
                                f"observed={observed_input_tokens}"
                            ),
                        },
                    )
                    return
            yield from self._execution_events(execution, model_calls)
            assistant = execution.result.message
            if assistant.tool_calls:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "model_runtime",
                        "message": "ALFWorld text runtime received an unexpected native tool call",
                    },
                )
                return
            try:
                action = decode_react_action(assistant.content)
            except ALFWorldActionError:
                transcript.append(assistant)
                yield RuntimeEvent(
                    kind=RuntimeEventKind.MESSAGE,
                    payload={"message": _agent_message(assistant).model_dump(mode="json")},
                )
                action = "inventory"
            else:
                normalized_assistant = _normalized_assistant(assistant.content, action)
                transcript.append(normalized_assistant)
                yield RuntimeEvent(
                    kind=RuntimeEventKind.MESSAGE,
                    payload={
                        "message": _agent_message(normalized_assistant).model_dump(mode="json")
                    },
                )
            # Bind the action identity to the durable Agent turn namespace so
            # interrupted sessions continue after ``resume_turn_offset``.
            call_id = stable_id("alfworld-step", request.episode_id, model_calls)
            yield RuntimeEvent(
                kind=RuntimeEventKind.TOOL_REQUEST,
                payload={
                    "call_id": call_id,
                    "tool_name": "alfworld_step",
                    "arguments": {"action": action},
                },
            )
            try:
                output = tool_gateway.call("alfworld_step", {"action": action}, call_id=call_id)
            except Exception as exc:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "alfworld_environment",
                        "message": f"{type(exc).__name__}: {exc}",
                    },
                )
                return
            yield RuntimeEvent(
                kind=RuntimeEventKind.TOOL_RESULT,
                payload={"call_id": call_id, "output_text": output},
            )
            try:
                step_document = json.loads(output)
            except json.JSONDecodeError as exc:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "alfworld_environment",
                        "message": f"invalid step result JSON: {exc}",
                    },
                )
                return
            if (
                not isinstance(step_document, dict)
                or step_document.get("schema") != ALFWORLD_STEP_RESULT_SCHEMA
            ):
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "alfworld_environment",
                        "message": "ALFWorld step result schema mismatch",
                    },
                )
                return
            actions += 1
            raw_admissible = step_document.get("admissible_actions", [])
            if not isinstance(raw_admissible, list) or not all(
                isinstance(item, str) for item in raw_admissible
            ):
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "alfworld_environment",
                        "message": "ALFWorld step admissible action list is malformed",
                    },
                )
                return
            next_prompt = step_document.get("next_prompt")
            if not isinstance(next_prompt, str) or not next_prompt:
                yield RuntimeEvent(
                    kind=RuntimeEventKind.ERROR,
                    payload={
                        "stage": "alfworld_environment",
                        "message": "ALFWorld step result has no next SEED prompt",
                    },
                )
                return
            current_prompt = next_prompt
            last_step = step_document
            observation_message = ModelMessage(role="user", content=current_prompt)
            transcript.append(observation_message)
            yield RuntimeEvent(
                kind=RuntimeEventKind.MESSAGE,
                payload={"message": _agent_message(observation_message).model_dump(mode="json")},
            )
            if bool(step_document.get("done")) or bool(step_document.get("won")):
                termination = "won" if bool(step_document.get("won")) else "done"
                break
        else:
            termination = "max_steps" if actions >= action_cap else "model_call_limit"

        final_text = canonical_json(
            {
                "schema": ALFWORLD_RUNTIME_RESULT_SCHEMA,
                "case_id": self._case.case_id,
                "task_family": self._case.task_family,
                "termination_reason": termination,
                "model_calls": model_calls,
                "environment_steps": actions,
                "last_visible_step": cast(JsonValue, last_step),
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


class ALFWorldHybridAgentRuntime(ALFWorldAgentRuntime):
    """SEED user wire plus old-v6 system-level Memory, with no app input cap.

    Runtime ``MESSAGE`` events intentionally remain the Memory-free SEED
    trajectory.  The fully assembled system+user provider request is retained
    by the existing raw-request evidence path, while SFT/Former projections
    continue to consume only ``MESSAGE`` events.
    """

    component_id = ALFWORLD_HYBRID_RUNTIME_ID

    def __init__(
        self,
        case: ALFWorldCase,
        model_runtime: ModelRuntime,
        *,
        max_steps: int = 50,
        max_invalid_actions: int = 0,
        history_turns: int = 5,
        action_max_output_tokens: int = 512,
        train_temperature: float = 1.0,
        evaluation_temperature: float = 0.4,
        prompt_tokenizer: ChatMessageTokenCounter,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(
            case,
            model_runtime,
            max_steps=max_steps,
            max_invalid_actions=max_invalid_actions,
            history_turns=history_turns,
            action_max_output_tokens=action_max_output_tokens,
            train_temperature=train_temperature,
            evaluation_temperature=evaluation_temperature,
            monotonic=monotonic,
        )
        self._prompt_tokenizer = prompt_tokenizer

    @staticmethod
    def _system_memory_text(memory_context: MemoryContext | None) -> str:
        if memory_context is None or not memory_context.injected_text:
            return ""
        return ALFWORLD_HYBRID_SYSTEM_MEMORY_PREFIX + "\n\n" + memory_context.injected_text

    def _model_messages(
        self,
        fitted_prompt: str,
        memory_context: MemoryContext | None,
    ) -> list[ModelMessage]:
        messages: list[ModelMessage] = []
        system_text = self._system_memory_text(memory_context)
        if system_text:
            messages.append(ModelMessage(role="system", content=system_text))
        messages.append(ModelMessage(role="user", content=fitted_prompt))
        return messages

    def _fit_prompt(
        self,
        *,
        turn_index: int,
        current_prompt: str,
        memory_context: MemoryContext | None,
    ) -> tuple[str, dict[str, JsonValue]]:
        tokenizer = cast(ChatMessageTokenCounter, self._prompt_tokenizer)
        selected = list(memory_context.memory_ids) if memory_context is not None else []
        history_match = _SEED_ENVELOPE_PATTERNS[1].fullmatch(current_prompt)
        history_turns = (
            int(history_match.group("history_length")) if history_match is not None else 0
        )
        base_messages = [ModelMessage(role="user", content=current_prompt)]
        final_messages = self._model_messages(current_prompt, memory_context)
        base_tokens = tokenizer.count_chat_message_tokens(base_messages)
        final_tokens = tokenizer.count_chat_message_tokens(final_messages)
        return current_prompt, {
            "turn_index": turn_index,
            "max_tokens": None,
            "base_tokens": base_tokens,
            "final_tokens": final_tokens,
            "original_history_turns": history_turns,
            "retained_history_turns": history_turns,
            "selected_memory_ids": selected,
            "injected_memory_ids": selected,
            "memory_entry_char_cap": None,
            "prompt_sha256": hashlib.sha256(
                canonical_json(
                    [message.model_dump(mode="json") for message in final_messages]
                ).encode("utf-8")
            ).hexdigest(),
        }

    @property
    def manifest(self) -> PluginManifest:
        return PluginManifest(
            plugin_id=ALFWORLD_HYBRID_RUNTIME_ID,
            version=ALFWORLD_HYBRID_RUNTIME_VERSION,
            interface_version=_INTERFACE_VERSION,
            source=PluginSource(
                distribution="memrl-framework", source_hash="builtin-alfworld-hybrid-v1"
            ),
            config_schema="alfworld_react_agent_runtime_hybrid/v1",
            capabilities=[
                "dynamic_environment",
                "text_react",
                "raw_transport_logging",
                "system_memory",
                "uncapped_application_input",
            ],
            deterministic=self._model_runtime.manifest.deterministic,
            replayable=self._model_runtime.manifest.replayable,
        )
