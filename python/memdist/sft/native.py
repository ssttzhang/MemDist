"""One real policy decision, including thinking and native function calls.

This format is separate from the existing serialized-history v4 records.
Tool results and previous assistant turns are context, not supervised targets.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import Field, model_validator

from memdist.contracts.base import StrictModel


class FunctionCall(StrictModel):
    name: str = Field(min_length=1)
    arguments: str

    @model_validator(mode="after")
    def valid_arguments(self) -> FunctionCall:
        if not isinstance(json.loads(self.arguments), dict):
            raise ValueError("tool arguments must encode a JSON object")
        return self


class ToolCall(StrictModel):
    id: str = Field(min_length=1)
    type: Literal["function"] = "function"
    function: FunctionCall


class NativeMessage(StrictModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

    @model_validator(mode="after")
    def valid_role(self) -> NativeMessage:
        if self.role != "assistant" and (self.reasoning_content is not None or self.tool_calls):
            raise ValueError("only assistant messages may contain thinking or tool calls")
        if (self.role == "tool") != (self.tool_call_id is not None):
            raise ValueError("tool results require tool_call_id; other roles must omit it")
        if self.role != "assistant" and self.content is None:
            raise ValueError("context messages require content")
        return self

    def chat_dict(self) -> dict[str, Any]:
        value = self.model_dump(mode="json", exclude_none=True)
        if not self.tool_calls:
            value.pop("tool_calls", None)
        else:
            # HF tool templates expect structured arguments, unlike the API wire.
            for call in value["tool_calls"]:
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        return value


class NativeDecision(StrictModel):
    schema_version: Literal["native_policy_decision/v1"] = "native_policy_decision/v1"
    mode: Literal["harness", "direct"]
    task_id: str = Field(min_length=1)
    source_run_id: str = Field(min_length=1)
    source_episode_id: str = Field(min_length=1)
    source_request_id: str = Field(min_length=1)
    source_attempt: int = Field(ge=1)
    source_session_id: str | None = None
    source_request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_response_sha256: tuple[str, ...] = Field(min_length=1)
    decision_index: int = Field(ge=0)
    messages: tuple[NativeMessage, ...] = Field(min_length=1)
    tools: tuple[dict[str, Any], ...] = ()
    target: NativeMessage
    thinking: bool = True
    memory_removed: bool = False

    @model_validator(mode="after")
    def valid_decision(self) -> NativeDecision:
        if self.target.role != "assistant":
            raise ValueError("the target must be an assistant message")
        if not self.target.content and not self.target.tool_calls:
            raise ValueError("a thinking-only response is not a completed action")
        if self.mode == "direct" and (self.tools or self.target.tool_calls):
            raise ValueError("direct decisions cannot call tools")
        if not self.thinking and self.target.reasoning_content:
            raise ValueError("thinking-off record contains a thinking target")
        declared = set()
        for tool in self.tools:
            if tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
                raise ValueError("native tools require function schemas")
            name = tool["function"].get("name")
            if not isinstance(name, str) or not name or name in declared:
                raise ValueError("tool names must be nonempty and unique")
            declared.add(name)
        if any(call.function.name not in declared for call in self.target.tool_calls):
            raise ValueError("target calls an undeclared tool")
        pending: set[str] = set()
        used: set[str] = set()
        for message in (*self.messages, self.target):
            if message.role == "tool":
                if message.tool_call_id not in pending:
                    raise ValueError("tool result has no preceding unresolved call")
                pending.remove(message.tool_call_id)
            else:
                if pending:
                    raise ValueError("tool calls must receive results before the next message")
                for call in message.tool_calls:
                    if call.id in used:
                        raise ValueError("tool call identifiers must be unique")
                    used.add(call.id)
                    pending.add(call.id)
        for digest in self.source_response_sha256:
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("malformed response artifact identity")
        return self


class NativeTrajectory(StrictModel):
    """Group decisions by source Episode to preserve trajectory minibatching."""

    decisions: tuple[NativeDecision, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def same_episode(self) -> NativeTrajectory:
        first = self.decisions[0]
        for index, decision in enumerate(self.decisions):
            if (
                decision.source_run_id,
                decision.source_episode_id,
                decision.task_id,
                decision.mode,
                decision.thinking,
            ) != (
                first.source_run_id,
                first.source_episode_id,
                first.task_id,
                first.mode,
                first.thinking,
            ) or decision.decision_index != index:
                raise ValueError("native trajectory must contain one Episode's ordered decisions")
        return self


class SuccessfulNativeTrajectory(NativeTrajectory):
    """Task-verified native episode admitted to success-only acquisition."""

    source_epoch_index: int = Field(ge=0)
    outcome: Literal["pass"] = "pass"

    @property
    def case_id(self) -> str:
        return self.decisions[0].task_id

    @property
    def source_run_id(self) -> str:
        return self.decisions[0].source_run_id

    @property
    def source_episode_id(self) -> str:
        return self.decisions[0].source_episode_id


def tokenize_native(tokenizer: Any, record: NativeDecision, *, max_length: int) -> dict[str, Any]:
    """Use the model template; supervise only the current generated suffix.

    A nonmatching prefix fails explicitly: silently training a different prompt
    would change the policy context. No native record is truncated here.
    """
    messages = [message.chat_dict() for message in record.messages]
    options: dict[str, Any] = {
        "tokenize": True,
        "return_dict": False,
        "enable_thinking": record.thinking,
    }
    if record.tools:
        options["tools"] = list(record.tools)
    prefix = list(tokenizer.apply_chat_template(messages, add_generation_prompt=True, **options))
    complete = list(
        tokenizer.apply_chat_template(
            [*messages, record.target.chat_dict()], add_generation_prompt=False, **options
        )
    )
    if complete[: len(prefix)] != prefix:
        raise ValueError("native target template does not preserve its generation prefix")
    if len(complete) > max_length:
        raise ValueError(
            f"native decision has {len(complete)} tokens above max_length={max_length}"
        )
    if len(complete) <= len(prefix):
        raise ValueError("native decision has no assistant loss tokens")
    return {
        "input_ids": complete,
        "labels": [-100] * len(prefix) + complete[len(prefix) :],
        "sequence_tokens": len(complete),
        "assistant_tokens": len(complete) - len(prefix),
    }
