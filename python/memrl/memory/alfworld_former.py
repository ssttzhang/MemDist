"""Leakage-safe whole-Episode Memory Former for ALFWorld."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from memrl.contracts.memory import (
    MemoryDraft,
    MemoryReflectionPrompt,
    MemoryReflectionResult,
    PipelineContext,
)
from memrl.contracts.runtime import FinishedPayload, RuntimeEvent, RuntimeEventKind
from memrl.domain.base import canonical_json
from memrl.domain.memory import MemoryKind
from memrl.domain.outcome import FailureClass, OutcomeObservation, TaskStatus
from memrl.memory.errors import FormingError
from memrl.tasks.alfworld import (
    ALFWORLD_QUERY_SCHEMA,
    ALFWorldActionError,
    ALFWorldAdapterError,
    decode_react_action,
)
from memrl.tasks.alfworld_engine import (
    ALFWORLD_STEP_RESULT_SCHEMA,
    strip_alfworld_admissible_actions,
)

ALFWORLD_MEMORY_SCHEMA = "alfworld_episode_memory/v1"
ALFWORLD_HYBRID_MEMORY_SCHEMA = "alfworld_episode_memory_hybrid_reflection/v1"
_ALFWORLD_PAYLOAD_QUERY_SCHEMA = "alfworld_retrieval_query/v1"
_MAX_TEXT = 8_000
_MAX_REFLECTION = 16_000
_MAX_RENDERABLE_CHARS = 4_000
_MAX_RENDERED_ACTION_CHARS = 180
_MAX_RENDERED_OBSERVATION_CHARS = 260
_MAX_RENDERED_TRANSITIONS = 12
_FORBIDDEN = (
    "expert_plan",
    "admissible_commands",
    "extra.gamefile",
    "ground_truth",
    "possible_answer",
)
_FORBIDDEN_REFLECTION_MARKERS = (
    "<think>",
    "</think>",
    "relevant retrieved memory",
    "your admissible actions of the current situation are:",
    "[memory 1]",
)
_HYBRID_PARENT_REFLECTION_MARKERS = (
    "prior alfworld whole-episode experiences follow",
    "successful memory",
    "failed memory",
)
# A private absolute Unix path has at least a root directory and one child
# component (for example ``/mnt/private`` or ``/etc/passwd``).  Requiring that
# second component is important for model evidence: a malformed SEED closing
# tag can be decoded as an action beginning ``/think]``.  That string is not a
# filesystem path and must remain available to the whole-Episode Memory Former
# instead of silently dropping the Episode's only Memory draft.
_PRIVATE_PATH = re.compile(
    r"(?:^|[\s'\"])(?:/(?!/)(?=[A-Za-z0-9._~-]+/)[A-Za-z0-9._~+/-]+|[a-zA-Z]:\\)"
)
# Model-produced reasoning can contain slash-separated category prose that is
# not environment evidence (for example ``/dressers/shelves``).  Retain a
# narrower defense-in-depth scan for roots that can identify private/system
# storage; external observations and queries continue to use ``_PRIVATE_PATH``.
_MODEL_PRIVATE_PATH = re.compile(
    r"(?:^|[\s'\"])(?:/(?:mnt|data|workspace|home|root|etc|tmp|var|opt|usr|proc|sys|dev|run|srv)/"
    r"[A-Za-z0-9._~+/-]+|[a-zA-Z]:\\)",
    re.IGNORECASE,
)

_REFLECTION_SYSTEM = """You form reusable memory for an ALFWorld agent.
Use only the supplied model-visible goal, observations, actions, and authoritative normalized
outcome. Identify the task pattern, what worked, what failed, and a concise next-attempt strategy.
Never request or invent expert plans, admissible-command lists, hidden simulator state, private
paths, or evaluator data. Treat the supplied outcome as final. Return concise ordinary text, not
JSON or a code fence."""


def _reject_private(text: str, *, label: str, check_paths: bool = True) -> None:
    lowered = text.lower()
    token = next((item for item in _FORBIDDEN if item in lowered), None)
    if token is not None or (check_paths and _PRIVATE_PATH.search(text)):
        matched = token or "absolute private path"
        raise FormingError(f"ALFWorld leakage guard rejected {label}: {matched!r}")


def _reject_model_private(text: str, *, label: str) -> None:
    """Reject recognizable private roots in model-produced text.

    A model can hallucinate words such as ``ground_truth`` without receiving
    hidden evaluator data.  The final Memory payload and renderable text are
    still scanned for forbidden markers below; checking raw model output here
    would drop an otherwise valid Episode before the hybrid projection removes
    malformed assistant text and fallback actions.
    """

    if _MODEL_PRIVATE_PATH.search(text):
        raise FormingError(f"ALFWorld leakage guard rejected {label}: 'absolute private path'")


def _reject_reflection_scaffold(text: str) -> None:
    lowered = text.lower()
    marker = next((item for item in _FORBIDDEN_REFLECTION_MARKERS if item in lowered), None)
    if marker is not None:
        raise FormingError(
            f"ALFWorld reflection contains forbidden prompt/Memory scaffold: {marker!r}"
        )


def _visible_observation(message: str) -> str:
    try:
        return strip_alfworld_admissible_actions(message)
    except ALFWorldAdapterError as exc:
        raise FormingError("ALFWorld model-visible message envelope is malformed") from exc


def _query_document(query_text: str) -> dict[str, str]:
    try:
        value = json.loads(query_text)
    except json.JSONDecodeError as exc:
        raise FormingError("ALFWorld query must be canonical JSON") from exc
    if not isinstance(value, dict) or value.get("schema") != ALFWORLD_QUERY_SCHEMA:
        raise FormingError(f"ALFWorld query must use {ALFWORLD_QUERY_SCHEMA!r}")
    if set(value) != {"schema", "task_family", "goal", "visible_observation"}:
        raise FormingError("ALFWorld query contains unsupported fields")
    family = value.get("task_family")
    goal = value.get("goal")
    visible_observation = value.get("visible_observation")
    if (
        not isinstance(family, str)
        or not family
        or not isinstance(goal, str)
        or not goal
        or not isinstance(visible_observation, str)
        or not visible_observation
    ):
        raise FormingError("ALFWorld query fields must be non-empty text")
    # Inspect decoded leaf values. Running the path regex over canonical JSON
    # would turn a harmless ``w:\n`` (letter-colon followed by a newline) into
    # the serialized bytes ``w:\\n`` and misclassify it as a Windows path.
    _reject_private(family, label="retrieval query family")
    _reject_private(goal, label="retrieval query goal")
    _reject_private(visible_observation, label="retrieval query observation")
    return {"schema": _ALFWORLD_PAYLOAD_QUERY_SCHEMA, "task_family": family, "goal": goal}


def _clip(text: str, limit: int) -> str:
    """Bound one model-visible field without hiding that evidence was shortened."""
    if len(text) <= limit:
        return text
    marker = " ... [truncated]"
    return text[: limit - len(marker)].rstrip() + marker


def _transition_excerpt(transitions: Sequence[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Keep both the beginning and terminal behavior of a long Episode.

    The full trajectory remains in the payload.  The renderable projection is
    intentionally compact: a failed 30-step rollout must not become a second
    prompt that the policy can imitate token for token.
    """
    if len(transitions) <= _MAX_RENDERED_TRANSITIONS:
        return list(transitions)
    half = _MAX_RENDERED_TRANSITIONS // 2
    return [*transitions[:half], None, *transitions[-half:]]


def _render_transition_trace(transitions: Sequence[dict[str, Any]]) -> str:
    lines: list[str] = []
    omitted = max(0, len(transitions) - _MAX_RENDERED_TRANSITIONS)
    for transition in _transition_excerpt(transitions):
        if transition is None:
            lines.append(f"... {omitted} intermediate step(s) omitted ...")
            continue
        step = int(transition["step"])
        observation = _clip(
            str(transition.get("observation") or "no observation"),
            _MAX_RENDERED_OBSERVATION_CHARS,
        )
        assistant = transition.get("assistant")
        action_value = transition.get("action")
        strict_projection = bool(transition.get("strict_projection", False))
        if isinstance(assistant, str) and isinstance(action_value, str):
            try:
                strict_projection = decode_react_action(assistant) == action_value
            except ALFWorldActionError:
                strict_projection = False
        if strict_projection:
            action = _clip(str(transition["action"]), _MAX_RENDERED_ACTION_CHARS)
            lines.append(f"{step}. Action: {action}\n   Result: {observation}")
        else:
            lines.append(
                f"{step}. Malformed-response fallback action omitted from reusable Memory.\n"
                f"   Result: {observation}"
            )
    return "\n".join(lines) if lines else "No environment action was completed."


def _bounded_renderable(text: str) -> str:
    if len(text) <= _MAX_RENDERABLE_CHARS:
        return text
    marker = "\n[renderable Memory truncated; full trajectory remains in evidence payload]"
    return text[: _MAX_RENDERABLE_CHARS - len(marker)].rstrip() + marker


def _visible_episode(trajectory: Sequence[RuntimeEvent]) -> dict[str, Any]:
    initial_user: str | None = None
    latest_assistant = ""
    pending: dict[str, dict[str, Any]] = {}
    unbound_action: str | None = None
    transitions: list[dict[str, Any]] = []
    invalid_attempts: list[dict[str, Any]] = []
    pending_invalid_index: int | None = None
    finish_reason: str | None = None
    for event in trajectory:
        payload = event.payload
        if event.kind is RuntimeEventKind.MESSAGE:
            message = payload.get("message")
            if not isinstance(message, dict):
                raise FormingError("ALFWorld trajectory contains malformed message evidence")
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                raise FormingError("ALFWorld trajectory message requires role/content text")
            if role == "system":
                continue
            if role == "user":
                if pending_invalid_index is not None and content.startswith(
                    "Invalid action format:"
                ):
                    _reject_private(content, label="model-visible correction")
                    # The benchmark Runtime emits this model-visible correction
                    # immediately after an assistant response fails strict Action
                    # decoding. Preserve it as part of the whole-Episode evidence
                    # without treating it as an environment observation.
                    invalid_attempts[pending_invalid_index]["feedback"] = content[:_MAX_TEXT]
                    pending_invalid_index = None
                    continue

                # A SEED user envelope contains current environment evidence as
                # well as a history of model-produced actions. Parse the
                # frozen envelope first and apply the private-path guard only
                # to the authoritative current observation. Scanning the
                # whole envelope would misclassify echoed model prose such as
                # ``/dressers/shelves`` as hidden environment state.
                observation = _visible_observation(content)
                _reject_private(observation, label="model-visible observation")
                if initial_user is None:
                    initial_user = observation[:_MAX_TEXT]
                elif unbound_action is not None:
                    observation = observation.removeprefix("Observation:").strip()
                    transitions.append(
                        {
                            "step": len(transitions) + 1,
                            "assistant": latest_assistant,
                            "action": unbound_action,
                            "accepted": True,
                            "observation": observation[:_MAX_TEXT],
                            "replayed": True,
                        }
                    )
                    unbound_action = None
            elif role == "assistant":
                latest_assistant = content[:_MAX_TEXT]
                _reject_model_private(content, label="model-visible message")
                try:
                    unbound_action = decode_react_action(content)
                except ALFWorldActionError:
                    # Malformed provider completions are evidence, not a
                    # reusable action projection.  A model can naturally emit
                    # slash-separated prose such as ``/dressers/shelves``;
                    # treating that as a private filesystem path would drop
                    # the Episode's required Memory.  Continue to reject all
                    # hidden-state markers, while the TOOL_REQUEST branch
                    # below also keeps the fallback action out of renderable
                    # Memory.  Strictly decoded actions remain path-checked.
                    unbound_action = None
                    invalid_attempts.append(
                        {
                            "attempt": len(invalid_attempts) + 1,
                            "assistant": latest_assistant,
                            "feedback": None,
                        }
                    )
                    pending_invalid_index = len(invalid_attempts) - 1
                else:
                    pending_invalid_index = None
            else:
                _reject_private(content, label="model-visible message")
        elif event.kind is RuntimeEventKind.TOOL_REQUEST:
            call_id = payload.get("call_id")
            name = payload.get("tool_name")
            arguments = payload.get("arguments")
            if (
                not isinstance(call_id, str)
                or name != "alfworld_step"
                or not isinstance(arguments, dict)
                or not isinstance(arguments.get("action"), str)
            ):
                raise FormingError("ALFWorld trajectory contains malformed step request")
            action = str(arguments["action"])
            strict_projection = unbound_action == action
            # A malformed provider completion can be projected by the runtime
            # into an arbitrary fallback action.  That raw action is retained
            # only in the evidence payload and is deliberately omitted from
            # the reusable Memory text below.  Do not mistake slash-separated
            # model fragments (for example ``/stove/toaster ...``) for a
            # private filesystem path and drop the Episode's only draft.
            # Recognizable private roots and forbidden hidden-state markers
            # remain rejected in both strict and malformed projections.
            _reject_model_private(action, label="action")
            if strict_projection:
                unbound_action = None
            record = {
                "step": len(transitions) + 1,
                "assistant": latest_assistant,
                "action": action,
                "accepted": None,
                "observation": None,
            }
            transitions.append(record)
            pending[call_id] = record
        elif event.kind is RuntimeEventKind.TOOL_RESULT:
            call_id = payload.get("call_id")
            output = payload.get("output_text")
            if not isinstance(call_id, str) or not isinstance(output, str):
                raise FormingError("ALFWorld trajectory contains malformed step result")
            pending_record = pending.pop(call_id) if call_id in pending else None
            if pending_record is None:
                raise FormingError(f"ALFWorld step result has no request: {call_id!r}")
            try:
                result = json.loads(output)
            except json.JSONDecodeError as exc:
                raise FormingError("ALFWorld step result must be JSON") from exc
            if not isinstance(result, dict) or result.get("schema") != ALFWORLD_STEP_RESULT_SCHEMA:
                raise FormingError("ALFWorld step result schema mismatch")
            result_observation = result.get("observation")
            if not isinstance(result_observation, str):
                raise FormingError("ALFWorld step observation must be text")
            _reject_private(result_observation, label="observation")
            pending_record.update(
                {
                    "accepted": bool(result.get("accepted")),
                    "observation": result_observation[:_MAX_TEXT],
                }
            )
        elif event.kind is RuntimeEventKind.FINISHED:
            finish_reason = FinishedPayload.model_validate(event.payload).result.finish_reason
    if pending:
        raise FormingError(f"ALFWorld trajectory has unfinished steps: {sorted(pending)}")
    if initial_user is None:
        raise FormingError("ALFWorld trajectory is missing the initial model-visible task")
    return {
        "initial_task": initial_user,
        "transitions": transitions,
        "invalid_attempts": invalid_attempts,
        "finish_reason": finish_reason,
    }


class ALFWorldEvidenceFormer:
    """Create exactly one bounded whole-Episode Memory after trusted scoring."""

    component_id = "alfworld_episode_memory_v2"
    reflection_prompt_id = "alfworld_post_episode_reflection_v1"
    reflection_model_source = "experiment_model"
    # ALFWorld's formal discovery law requires exactly one bounded Memory for
    # every completed train Episode. Reflection enriches that Memory, but it is
    # not part of the authoritative trajectory evidence. If reflection fails,
    # the Engine may therefore fall back to ``form`` without weakening the
    # trajectory, outcome, leakage, or retrieval-identity checks.
    reflection_failure_policy = "unreflected_fallback"

    def form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> list[MemoryDraft]:
        return self._form(trajectory, outcome, context, reflection=None)

    def reflection_prompt(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> MemoryReflectionPrompt:
        evidence = self._evidence(trajectory, outcome, context)
        return MemoryReflectionPrompt(
            system_prompt=_REFLECTION_SYSTEM,
            user_prompt=(
                "Reflect on this completed ALFWorld episode. The normalized outcome is "
                "authoritative. Give four short sections: Task Pattern, What Worked, What "
                "Failed, Next Attempt.\n\nMODEL-VISIBLE EPISODE EVIDENCE:\n"
                + canonical_json(evidence)
            ),
        )

    def form_reflected(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: MemoryReflectionResult,
    ) -> list[MemoryDraft]:
        text = reflection.final_text.strip()
        if not text or len(text) > _MAX_REFLECTION:
            raise FormingError("ALFWorld reflection response is empty or too large")
        _reject_private(text, label="reflection")
        _reject_reflection_scaffold(text)
        reflected = {
            "status": "complete",
            "text": text,
            "runtime_plugin_id": reflection.runtime_plugin_id,
            "runtime_plugin_version": reflection.runtime_plugin_version,
            "artifacts": {
                "assembled_request": reflection.assembled_request_artifact,
                "raw_requests": reflection.raw_request_artifacts,
                "raw_responses": reflection.raw_response_artifacts,
                "result": reflection.result_artifact,
            },
        }
        return self._form(trajectory, outcome, context, reflection=reflected)

    def _evidence(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> dict[str, Any]:
        query = _query_document(context.query_text)
        visible = _visible_episode(trajectory)
        return {
            "query": query,
            "task_status": outcome.task_status.value,
            "failure_class": outcome.failure_class.value,
            "success": outcome.failure_class is FailureClass.SUCCESS
            and outcome.task_status is TaskStatus.PASS,
            **visible,
        }

    def _form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        *,
        reflection: dict[str, Any] | None,
    ) -> list[MemoryDraft]:
        evidence = self._evidence(trajectory, outcome, context)
        capsule = {
            "schema": ALFWORLD_MEMORY_SCHEMA,
            "episode_id": context.episode_id,
            **evidence,
            "reflection": reflection or {"status": "not_run"},
            "evidence_refs": sorted(outcome.raw_artifact_hashes),
        }
        payload = canonical_json(capsule)
        # All model-controlled leaf strings were checked before serialization.
        # Keep the forbidden-token aggregate check, but never interpret JSON
        # escape backslashes as evidence of an absolute filesystem path.
        _reject_private(payload, label="Memory payload", check_paths=False)
        succeeded = bool(evidence["success"])
        common = (
            f" ({evidence['query']['task_family']})\n"
            f"Outcome: {evidence['task_status']} / {evidence['failure_class']}\n"
            f"Goal pattern: {_clip(str(evidence['query']['goal']), 800)}\n"
        )
        if succeeded:
            renderable = _bounded_renderable(
                "SUCCESSFUL MEMORY — grounded example to adapt"
                + common
                + "Usage rule: Reuse an action only when the current observation and current "
                "admissible-action list support it.\n"
                + "Successful grounded trace:\n"
                + _render_transition_trace(evidence["transitions"])
                + "\nInvalid-format attempts omitted from reusable text: "
                + str(len(evidence["invalid_attempts"]))
            )
        else:
            # A failed Episode establishes only that the attempted rollout did
            # not solve the task.  It does not establish which action caused
            # the failure, and an LLM reflection is not authoritative evidence.
            # Keep both in the payload for audit/SFT, but never expose them as
            # a reusable action plan to the policy.
            terminal_observation = "No completed environment transition was recorded."
            transitions = evidence["transitions"]
            if transitions:
                terminal_observation = _clip(
                    str(transitions[-1].get("observation") or terminal_observation),
                    _MAX_RENDERED_OBSERVATION_CHARS,
                )
            renderable = _bounded_renderable(
                "FAILED MEMORY — authoritative warning only"
                + common
                + "Usage rule: This Episode endorses no action sequence. Do not imitate or infer "
                "a causal strategy from it.\n"
                + f"Terminal observation: {terminal_observation}\n"
                + "The attempted actions and free-form reflection remain audit evidence only."
            )
        _reject_private(renderable, label="renderable Memory", check_paths=False)
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=payload,
                searchable_text=context.query_text,
                renderable_text=renderable,
            )
        ]


class ALFWorldHybridEvidenceFormer(ALFWorldEvidenceFormer):
    """Recursion-safe grounded Memory for the hybrid system-Memory runtime.

    Raw assistant text and thoughts remain in the canonical Runtime trajectory
    artifacts used by audit/SFT.  They are deliberately excluded from this
    Memory payload and from the reflection prompt so an assistant echo of a
    parent Memory cannot become a recursively nested child Memory.
    """

    component_id = "alfworld_episode_memory_hybrid_reflection_v1"
    reflection_prompt_id = "alfworld_hybrid_post_episode_reflection_v1"

    def form_reflected(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        reflection: MemoryReflectionResult,
    ) -> list[MemoryDraft]:
        lowered = reflection.final_text.lower()
        marker = next(
            (item for item in _HYBRID_PARENT_REFLECTION_MARKERS if item in lowered),
            None,
        )
        if marker is not None:
            raise FormingError(
                f"hybrid ALFWorld reflection echoes parent Memory scaffold: {marker!r}"
            )
        return super().form_reflected(trajectory, outcome, context, reflection)

    def _evidence(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
    ) -> dict[str, Any]:
        evidence = super()._evidence(trajectory, outcome, context)
        sanitized_transitions: list[dict[str, Any]] = []
        for raw in evidence["transitions"]:
            assistant = raw.get("assistant")
            action = raw.get("action")
            strict_projection = False
            if isinstance(assistant, str) and isinstance(action, str):
                try:
                    strict_projection = decode_react_action(assistant) == action
                except ALFWorldActionError:
                    strict_projection = False
            sanitized: dict[str, Any] = {
                "step": raw["step"],
                "action": action if strict_projection else None,
                "accepted": raw.get("accepted"),
                "observation": raw.get("observation"),
                "strict_projection": strict_projection,
            }
            if "replayed" in raw:
                sanitized["replayed"] = raw["replayed"]
            sanitized_transitions.append(sanitized)
        evidence["transitions"] = sanitized_transitions
        evidence["invalid_attempts"] = [
            {
                "attempt": item.get("attempt"),
                "feedback_present": bool(item.get("feedback")),
            }
            for item in evidence["invalid_attempts"]
        ]
        return evidence

    @staticmethod
    def _reflection_render(reflection: dict[str, Any] | None) -> str:
        if reflection is None or reflection.get("status") != "complete":
            return "No model reflection was available; rely only on grounded evidence."
        text = reflection.get("text")
        if not isinstance(text, str) or not text.strip():
            raise FormingError("hybrid ALFWorld reflection record has no text")
        return _clip(text.strip(), 1_200)

    def _form(
        self,
        trajectory: Sequence[RuntimeEvent],
        outcome: OutcomeObservation,
        context: PipelineContext,
        *,
        reflection: dict[str, Any] | None,
    ) -> list[MemoryDraft]:
        evidence = self._evidence(trajectory, outcome, context)
        capsule = {
            "schema": ALFWORLD_HYBRID_MEMORY_SCHEMA,
            "episode_id": context.episode_id,
            **evidence,
            "reflection": reflection or {"status": "not_run"},
            "evidence_refs": sorted(outcome.raw_artifact_hashes),
            "projection_policy": "no_raw_assistant_or_thought_v1",
        }
        payload = canonical_json(capsule)
        _reject_private(payload, label="hybrid Memory payload", check_paths=False)
        common = (
            f" ({evidence['query']['task_family']})\n"
            f"Outcome: {evidence['task_status']} / {evidence['failure_class']}\n"
            f"Goal pattern: {_clip(str(evidence['query']['goal']), 800)}\n"
        )
        if bool(evidence["success"]):
            renderable = _bounded_renderable(
                "SUCCESSFUL MEMORY — grounded example to adapt"
                + common
                + "Usage rule: Reuse an action only when the current observation and current "
                "admissible-action list support it.\n"
                + "Successful grounded trace:\n"
                + _render_transition_trace(evidence["transitions"])
            )
        else:
            reflection_text = self._reflection_render(reflection)
            terminal_observation = "No completed environment transition was recorded."
            transitions = evidence["transitions"]
            if transitions:
                terminal_observation = _clip(
                    str(transitions[-1].get("observation") or terminal_observation),
                    _MAX_RENDERED_OBSERVATION_CHARS,
                )
            renderable = _bounded_renderable(
                "FAILED MEMORY — grounded warning with unverified reflection"
                + common
                + "Usage rule: This Episode endorses no action sequence. Do not imitate or infer "
                "a causal strategy from it.\n"
                + f"Terminal observation: {terminal_observation}\n"
                + "Model reflection (unverified hypothesis only):\n"
                + reflection_text
            )
        _reject_private(renderable, label="hybrid renderable Memory", check_paths=False)
        _reject_reflection_scaffold(renderable)
        return [
            MemoryDraft(
                kind=MemoryKind.EPISODE.value,
                namespace=context.namespace,
                payload_text=payload,
                searchable_text=context.query_text,
                renderable_text=renderable,
            )
        ]
