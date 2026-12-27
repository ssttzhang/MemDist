"""Extract exact native decisions, retaining tools and removing only injected Memory."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from memdist.benchmarks.seed_event_store import to_sft_examples as convert_records
from memdist.contracts import SFTExample
from memdist.contracts.base import canonical_json
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord

from .adapter import SUITE_ID, native_result


def _message(raw: Mapping[str, Any]) -> ChatMessage:
    content = raw.get("content")
    reasoning = raw.get("reasoning_content")
    alternate = raw.get("reasoning")
    if alternate is not None:
        if reasoning not in (None, "", alternate):
            raise ValueError("conflicting provider reasoning fields")
        reasoning = alternate
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError("provider reasoning must be text")
    if reasoning:
        if raw["role"] != "assistant":
            raise ValueError("only assistant messages may contain reasoning")
        if content and "</think>" in content:
            raise ValueError("ambiguous combined and separate provider reasoning")
        # v4's content representation survives SFTExample round trips. Qwen's
        # native template splits this exact reasoning envelope back out, so both
        # reasoning and the action receive assistant loss, including tool-only
        # decisions. Do not substitute an action-only target here.
        content = "<think>\n" + reasoning + "\n</think>\n\n" + (content or "")
    return ChatMessage(
        role=raw["role"], content=content,
        tool_calls=tuple(raw.get("tool_calls") or ()),
        tool_call_id=raw.get("tool_call_id"), name=raw.get("name"),
    )


def _validate_tool_history(context: Sequence[ChatMessage], *, allow_pending: bool = True) -> None:
    pending: set[str] = set()
    used: set[str] = set()
    for message in context:
        if message.role == "tool":
            if message.tool_call_id not in pending:
                raise ValueError("tool result has no preceding unresolved call ID")
            pending.remove(message.tool_call_id)
        else:
            if pending:
                raise ValueError("tool calls require results before the next model message")
            for call in message.tool_calls:
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id or call_id in used:
                    raise ValueError("tool calls require unique nonempty IDs")
                used.add(call_id)
                pending.add(call_id)
    if pending and not allow_pending:
        raise ValueError("provider request has unresolved tool calls")


def _trainable_target(raw: Mapping[str, Any], declared: set[str]) -> bool:
    """Native policy mistakes stay in evidence/history, but are not SFT targets."""
    calls = raw.get("tool_calls") or ()
    if not isinstance(calls, (list, tuple)):
        return False
    identifiers = set()
    for call in calls:
        if not isinstance(call, Mapping) or not isinstance(call.get("function"), Mapping):
            return False
        function, identifier = call["function"], call.get("id")
        if (not isinstance(function.get("name"), str) or function["name"] not in declared or not isinstance(identifier, str)
                or not identifier or identifier in identifiers):
            return False
        identifiers.add(identifier)
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (ValueError, TypeError):
                return False
        if not isinstance(arguments, Mapping):
            return False
    return True


def record_from_episode(
    episode: Mapping[str, Any],
    *,
    train_case_ids: Collection[str],
    source_run_id: str,
    source_episode_id: str,
    source_epoch_index: int = 0,
) -> FullTrajectorySFTRecord | None:
    """Keep complete native decisions; raw skipped exchanges remain in node evidence.

    Context-budget failures have no assistant target. Length-truncated responses
    may have malformed tool calls and are omitted before interpreting that target.
    Neither kind discards earlier completed policy decisions.
    """
    case_id, _, success = native_result(episode)
    if case_id not in train_case_ids:
        raise ValueError("AutomationBench SFT only accepts train tasks")
    if episode.get("discard_trajectory") or episode.get("budget_stop_reason") == "wall_clock_timeout":
        return None
    exchanges = episode.get("provider_exchanges")
    if not isinstance(exchanges, (list, tuple)) or not exchanges:
        raise ValueError("AutomationBench SFT requires recorded native provider exchanges")
    injected = episode.get("injected_memory_message")
    if injected is not None and (
        not isinstance(injected, Mapping) or injected.get("role") != "system"
        or not isinstance(injected.get("content"), str) or not injected["content"]
    ):
        raise ValueError("injected Memory must be an explicit nonempty system message")
    contexts, tools, digests = [], [], []
    for exchange in exchanges:
        if exchange.get("error") or exchange.get("http_status", 200) >= 400:
            if (
                exchange.get("error_kind") == "context_budget"
                and exchange.get("http_status") == 400
                and episode.get("status") == "completed"
                and episode.get("budget_stop_reason") == "context_budget"
            ):
                continue
            raise ValueError("provider exchange has an unexpected transport or HTTP error")
        request, response = exchange["request"], exchange["response"]
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("provider response must contain exactly one assistant choice")
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            continue
        raw_assistant = choice["message"]
        if raw_assistant.get("role") != "assistant":
            raise ValueError("provider response is not an assistant decision")
        raw_messages = request["messages"]
        if not isinstance(raw_messages, list):
            raise ValueError("provider request messages must be a list")
        if injected is not None:
            matches = [i for i, message in enumerate(raw_messages) if message == injected]
            if len(matches) != 1:
                raise ValueError("provider request must contain its exact injected Memory once")
            raw_messages = [m for i, m in enumerate(raw_messages) if i != matches[0]]
        decision_tools = tuple(request.get("tools") or ())
        declared = {tool["function"]["name"] for tool in decision_tools}
        history = tuple(_message(message) for message in raw_messages)
        _validate_tool_history(history, allow_pending=False)
        if not _trainable_target(raw_assistant, declared):
            continue
        assistant = _message(raw_assistant)
        if not (assistant.content or assistant.tool_calls):
            continue
        context = (*history, assistant)
        _validate_tool_history(context)
        contexts.append(context)
        tools.append(decision_tools)
        # Existing FullTrajectorySFTRecord requires provider response identities.
        digests.append(hashlib.sha256(canonical_json(response).encode()).hexdigest())
    if not contexts:
        return None
    identity = {
        "source_run_id": source_run_id, "source_episode_id": source_episode_id,
        "decision_contexts": [[m.model_dump(mode="json") for m in c] for c in contexts],
        "decision_tools": tools, "source_raw_response_sha256": digests,
    }
    return FullTrajectorySFTRecord(
        record_id=hashlib.sha256(canonical_json(identity).encode()).hexdigest(),
        suite_id=SUITE_ID, task_family=case_id.split(".", 1)[0], case_id=case_id,
        source_run_id=source_run_id, source_episode_id=source_episode_id,
        source_epoch_index=source_epoch_index, outcome="pass" if success else "fail",
        source_memory_context_removed=injected is not None,
        source_raw_response_sha256=tuple(digests),
        native_messages=True, decision_contexts=tuple(contexts), decision_tools=tuple(tools),
    )


def to_sft_examples(
    trajectories: Sequence[object], *, strip_tool_call_thought: bool = False,
) -> tuple[SFTExample, ...]:
    """Apply the configured SFT ablation after AWT selects original trajectories."""
    if not strip_tool_call_thought:
        return convert_records(trajectories)
    from .sft_ablation import remove_tool_call_content

    cleaned = []
    for record in trajectories:
        if not isinstance(record, FullTrajectorySFTRecord):
            raise TypeError("SFT trajectory must be a FullTrajectorySFTRecord")
        cleaned.append(FullTrajectorySFTRecord.model_validate(
            remove_tool_call_content(record.model_dump(mode="json"))
        ))
    return convert_records(cleaned)


__all__ = ["record_from_episode", "to_sft_examples"]
