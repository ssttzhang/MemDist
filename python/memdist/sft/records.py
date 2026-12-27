"""Benchmark-independent SFT records.

ALFWorld and WebShop serialize recent history into a single user message.
For native tool use, decision_contexts retains the request and tools available
at each decision. Only the final assistant message is supervised."""

from __future__ import annotations

import copy
import json
from typing import Any, Literal

from pydantic import Field, model_validator

from memdist.contracts.base import StrictModel

#: How a rollout's messages map onto individual policy decisions.
#:
#: ``single_user_serialized_history_v1``: every model call carries one user
#: message that already contains the rolling history, so decision *n* is the
#: pair ``(messages[2n], messages[2n + 1])``.  Treating successive prompts as
#: one growing chat would duplicate history and train on contexts the rollout
#: policy never saw.
PromptContract = Literal["single_user_serialized_history_v1"]

PROMPT_CONTRACT: PromptContract = "single_user_serialized_history_v1"

#: Assistant targets are the provider's raw completion bytes, so that what the
#: student learns is exactly what the rollout policy emitted.
AssistantTargetContract = Literal["provider_raw_completion/v1"]

ASSISTANT_TARGET_CONTRACT: AssistantTargetContract = "provider_raw_completion/v1"


class ChatMessage(StrictModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

    @model_validator(mode="after")
    def _non_assistant_context_is_visible(self) -> ChatMessage:
        if self.role not in ("assistant", "tool") and not self.content:
            raise ValueError("non-assistant context message cannot be empty")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages can carry tool calls")
        if self.role == "tool" and (not self.tool_call_id or self.content is None):
            raise ValueError("tool results require a call ID and text content")
        return self


class FullTrajectorySFTRecord(StrictModel):
    """One rollout episode, reduced to auditable supervised decisions.

    ``suite_id`` and ``task_family`` are free strings validated by the
    benchmark's adapter rather than literals, which is what lets a second
    benchmark produce records without editing this module.
    """

    schema_version: Literal["memdist_full_trajectory_sft/v4"] = "memdist_full_trajectory_sft/v4"
    prompt_contract: PromptContract = PROMPT_CONTRACT
    assistant_target_contract: AssistantTargetContract = ASSISTANT_TARGET_CONTRACT
    record_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    suite_id: str = Field(min_length=1)
    task_family: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    source_run_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_episode_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_epoch_index: int = Field(ge=0)
    outcome: Literal["pass", "fail"]
    source_memory_context_removed: bool
    source_raw_response_sha256: tuple[str, ...] = ()
    masked_assistant_turn_indices: tuple[int, ...] = ()
    messages: tuple[ChatMessage, ...] = ()
    native_messages: bool = False
    decision_contexts: tuple[tuple[ChatMessage, ...], ...] = ()
    decision_tools: tuple[tuple[dict[str, Any], ...], ...] = ()

    @model_validator(mode="after")
    def _valid_conversation(self) -> FullTrajectorySFTRecord:
        if self.native_messages:
            if self.messages or not self.decision_contexts:
                raise ValueError("native records use explicit decision contexts, not messages")
            if len(self.decision_tools) != len(self.decision_contexts):
                raise ValueError("native decision tools must align with decision contexts")
            for context in self.decision_contexts:
                if len(context) < 2 or context[0].role not in ("system", "user"):
                    raise ValueError("native decisions require their complete request context")
                if context[-1].role != "assistant":
                    raise ValueError("native decision must end with an assistant target")
            assistant_turns = len(self.decision_contexts)
        else:
            if self.decision_contexts or self.decision_tools:
                raise ValueError("serialized-history records cannot carry native contexts")
            self._valid_serialized_history()
            assistant_turns = sum(message.role == "assistant" for message in self.messages)

        if len(self.source_raw_response_sha256) != assistant_turns:
            raise ValueError("raw-target trajectory has incomplete artifact identities")
        if any(
            len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest)
            for digest in self.source_raw_response_sha256
        ):
            raise ValueError("raw-target trajectory has malformed artifact identities")
        if tuple(sorted(set(self.masked_assistant_turn_indices))) != (
            self.masked_assistant_turn_indices
        ) or any(
            index < 0 or index >= assistant_turns for index in self.masked_assistant_turn_indices
        ):
            raise ValueError("masked assistant turn indices are invalid")
        return self

    def _valid_serialized_history(self) -> None:
        if len(self.messages) < 2:
            raise ValueError("trajectory requires at least two messages")
        if any(
            message.tool_calls
            or message.tool_call_id
            or message.name
            or not isinstance(message.content, str)
            for message in self.messages
        ):
            raise ValueError("serialized-history messages cannot carry native tool fields")
        roles = tuple(message.role for message in self.messages)
        if "system" in roles:
            raise ValueError("a serialized-history trajectory carries no system message")
        if roles[0] != "user" or roles[-1] != "assistant":
            raise ValueError("trajectory must start with a user turn and end with an assistant one")
        if any(
            role != ("user" if index % 2 == 0 else "assistant") for index, role in enumerate(roles)
        ):
            raise ValueError("trajectory roles must alternate user and assistant")


def policy_decision_messages(
    record: FullTrajectorySFTRecord,
) -> tuple[tuple[ChatMessage, ...], ...]:
    """Return the exact no-Memory context of each sampled policy decision.

    One pair per decision, because the runtime issues one user message per model
    call with the history already serialised inside it.  Every returned context
    therefore ends at exactly one assistant target.
    """

    masked = set(record.masked_assistant_turn_indices)
    if record.native_messages:
        return tuple(
            context for turn, context in enumerate(record.decision_contexts) if turn not in masked
        )
    return tuple(
        (record.messages[index], record.messages[index + 1])
        for turn, index in enumerate(range(0, len(record.messages), 2))
        if turn not in masked
    )


def policy_decision_tools(
    record: FullTrajectorySFTRecord,
) -> tuple[tuple[dict[str, Any], ...], ...]:
    if not record.native_messages:
        return tuple(() for _ in policy_decision_messages(record))
    masked = set(record.masked_assistant_turn_indices)
    return tuple(tools for turn, tools in enumerate(record.decision_tools) if turn not in masked)


def chat_template_messages(messages: tuple[ChatMessage, ...]) -> list[dict[str, Any]]:
    """Prepare HF template input without changing recorded provider arguments."""

    rendered = []
    for message in messages:
        item = message.model_dump(mode="json", exclude_none=True, exclude_defaults=True)
        # Keep empty assistant content for tool-only completions.
        item.setdefault("content", message.content or "")
        for call in item.get("tool_calls", []):
            function = call["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                function["arguments"] = json.loads(arguments)
        rendered.append(item)
    return rendered


def chat_template_kwargs(tools: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    # Omit tools for old text-only templates, including lightweight test tokenizers.
    return {"tools": copy.deepcopy(list(tools))} if tools else {}
