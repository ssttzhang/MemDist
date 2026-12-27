"""Private Action-only label adapter for the frozen ScienceWorld SFT trainer.

The adapter deliberately leaves the serialized record, rendered conversation,
and input token IDs unchanged.  It changes only the causal-LM labels: the one
validated ``Action:`` line and the assistant closing boundary are supervised.
The preceding teacher Thought remains in the model input, but has label -100.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from memdist.benchmarks.scienceworld.actions import parse_scienceworld_action
from memdist.benchmarks.scienceworld.sft_data import validate_native_no_memory_record
from memdist.sft import probe
from memdist.sft.census import render_policy_decision_token_ids
from memdist.sft.records import (
    FullTrajectorySFTRecord,
    chat_template_kwargs,
    chat_template_messages,
    policy_decision_messages,
    policy_decision_tools,
)

_ACTION_LINE = re.compile(r"(?im)^[ \t]*Action[ \t]*:[ \t]*(.*)$")
_ASSISTANT_HEADER = "<|im_start|>assistant\n"
_ASSISTANT_END = "<|im_end|>\n"
_EMPTY_THINKING_WRAPPER = re.compile(r"(?s)^\s*<think>\s*</think>\s*$")


def _flat_ids(value: Any) -> list[int]:
    return probe._flat_token_ids(value)


def _offsets(tokenizer: Any, rendered: str, full_ids: Sequence[int]) -> list[tuple[int, int]]:
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if _flat_ids(encoded) != list(full_ids):
        raise ValueError("rendered text token IDs differ from production input IDs")
    raw = encoded.get("offset_mapping")
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if (
        isinstance(raw, list)
        and len(raw) == 1
        and raw
        and isinstance(raw[0], list)
        and raw[0]
        and isinstance(raw[0][0], (list, tuple))
    ):
        raw = raw[0]
    if not isinstance(raw, list) or len(raw) != len(full_ids):
        raise ValueError("fast tokenizer did not return one offset per input token")
    result: list[tuple[int, int]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("tokenizer returned a malformed offset")
        start, stop = int(item[0]), int(item[1])
        if start < 0 or stop < start or stop > len(rendered):
            raise ValueError("tokenizer returned an out-of-range offset")
        result.append((start, stop))
    return result


def _last_assistant_segment(
    messages: Sequence[Mapping[str, Any]], rendered: str
) -> tuple[int, int]:
    expected = sum(message.get("role") == "assistant" for message in messages)
    cursor = 0
    segments: list[tuple[int, int]] = []
    while True:
        header = rendered.find(_ASSISTANT_HEADER, cursor)
        if header < 0:
            break
        content_start = header + len(_ASSISTANT_HEADER)
        end = rendered.find("<|im_end|>", content_start)
        if end < 0:
            raise ValueError("assistant segment has no closing chat boundary")
        segments.append((content_start, end))
        cursor = end + len("<|im_end|>")
    if len(segments) != expected or not segments:
        raise ValueError(
            f"rendered assistant segment count mismatch: expected {expected}, got {len(segments)}"
        )
    return segments[-1]


def _target_bounds(
    messages: Sequence[Mapping[str, Any]], rendered: str
) -> tuple[int, int, str]:
    """Locate the unchanged target behind an optional empty template wrapper."""
    content_start, content_stop = _last_assistant_segment(messages, rendered)
    target = messages[-1].get("content")
    if not isinstance(target, str) or not target:
        raise ValueError("ScienceWorld assistant target must be nonempty text")
    rendered_content = rendered[content_start:content_stop]
    rendered_target = target.rstrip(" \t\r\n")
    if not rendered_target or not rendered_content.endswith(rendered_target):
        raise ValueError("chat template changed the recorded assistant target")
    removed_suffix = target[len(rendered_target) :]
    if removed_suffix and not removed_suffix.isspace():
        raise ValueError("chat template removed non-whitespace target content")
    decoration = rendered_content[: len(rendered_content) - len(rendered_target)]
    if decoration and _EMPTY_THINKING_WRAPPER.fullmatch(decoration) is None:
        raise ValueError("chat template inserted nonempty content before the recorded target")
    target_start = content_start + len(decoration)
    return target_start, content_stop, decoration


def action_only_decision(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    rendered: str,
    full_ids: Sequence[int],
) -> dict[str, Any]:
    """Return unchanged inputs and labels for one ScienceWorld decision."""

    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("decision must end with its assistant target")
    target = messages[-1].get("content")
    if not isinstance(target, str) or not target:
        raise ValueError("ScienceWorld assistant target must be nonempty text")
    parsed = parse_scienceworld_action(target)
    matches = list(_ACTION_LINE.finditer(target))
    if parsed is None or len(matches) != 1:
        raise ValueError("target must contain exactly one executable Action line")
    match = matches[0]
    if match.group(1).strip() != parsed:
        raise ValueError("Action line differs from the command accepted by the runtime parser")

    target_start, content_stop, _decoration = _target_bounds(messages, rendered)
    action_range = (
        target_start + match.start(),
        target_start + match.end(),
    )
    boundary_start = content_stop
    boundary_stop = boundary_start + len(_ASSISTANT_END)
    if rendered[boundary_start:boundary_stop] != _ASSISTANT_END:
        raise ValueError("assistant closing boundary differs from the Qwen training contract")
    boundary_range = (boundary_start, boundary_stop)

    labels = [-100] * len(full_ids)
    action_positions: set[int] = set()
    boundary_positions: set[int] = set()
    for position, (start, stop) in enumerate(_offsets(tokenizer, rendered, full_ids)):
        if stop <= start:
            continue
        action_overlap = start < action_range[1] and stop > action_range[0]
        boundary_overlap = start < boundary_range[1] and stop > boundary_range[0]
        if not action_overlap and not boundary_overlap:
            continue
        if action_overlap:
            outside = rendered[start : min(stop, action_range[0])] + rendered[
                max(start, action_range[1]) : stop
            ]
            if outside and not outside.isspace():
                raise ValueError("an Action token crosses into non-whitespace Thought text")
            action_positions.add(position)
        if boundary_overlap:
            outside = rendered[start : min(stop, boundary_range[0])] + rendered[
                max(start, boundary_range[1]) : stop
            ]
            if outside and not outside.isspace():
                raise ValueError("a boundary token crosses into non-whitespace assistant text")
            boundary_positions.add(position)
        labels[position] = int(full_ids[position])
    if not action_positions or not boundary_positions:
        raise ValueError("Action or assistant-boundary supervision has zero tokens")
    if action_positions & boundary_positions:
        raise ValueError("one token cannot represent both Action text and assistant boundary")
    return {
        "input_ids": list(full_ids),
        "labels": labels,
        "sequence_tokens": len(full_ids),
        "assistant_tokens": len(action_positions) + len(boundary_positions),
        "action_tokens": len(action_positions),
        "boundary_tokens": len(boundary_positions),
        "thought_supervised_tokens": 0,
        "action_positions": tuple(sorted(action_positions)),
        "boundary_positions": tuple(sorted(boundary_positions)),
    }


BaseTokenizer = Callable[[Any, Any, int], dict[str, Any]]


def tokenize_trajectory_action_only(
    tokenizer: Any,
    record: FullTrajectorySFTRecord,
    max_length: int,
    *,
    base_tokenize: BaseTokenizer | None = None,
) -> dict[str, Any]:
    """Apply private labels on top of the frozen production tokenization."""

    validate_native_no_memory_record(record)
    original = (base_tokenize or probe._tokenize_trajectory)(tokenizer, record, max_length)
    contexts = policy_decision_messages(record)
    tools = policy_decision_tools(record)
    production_ids = render_policy_decision_token_ids(tokenizer, record)
    if len(original["decisions"]) != len(contexts):
        raise ValueError("production tokenization decision count differs from the record")
    decisions: list[dict[str, Any]] = []
    for context, decision_tools, full_ids, old in zip(
        contexts, tools, production_ids, original["decisions"], strict=True
    ):
        if list(old["input_ids"]) != list(full_ids):
            raise ValueError("production tokenization has inconsistent input IDs")
        messages = chat_template_messages(context)
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
            **chat_template_kwargs(decision_tools),
        )
        if not isinstance(rendered, str):
            raise ValueError("chat template did not return rendered text")
        converted = action_only_decision(tokenizer, messages, rendered, full_ids)
        if any(
            new_label != -100 and new_label != old_label
            for new_label, old_label in zip(converted["labels"], old["labels"], strict=True)
        ):
            raise ValueError("Action-only labels are not a subset of production labels")
        decisions.append(converted)
    return {
        "decisions": decisions,
        "sequence_tokens": max(item["sequence_tokens"] for item in decisions),
        "assistant_tokens": sum(item["assistant_tokens"] for item in decisions),
        "action_tokens": sum(item["action_tokens"] for item in decisions),
        "boundary_tokens": sum(item["boundary_tokens"] for item in decisions),
        "thought_supervised_tokens": 0,
    }
