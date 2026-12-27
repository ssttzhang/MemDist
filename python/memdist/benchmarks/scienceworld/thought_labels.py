"""Private two-arm Thought-conditioning adapter for ScienceWorld SFT.

``keep_thought`` delegates to the already reviewed Action-only adapter without
changing its input IDs or labels. ``drop_thought`` removes only the prefix of
the *current* assistant target before its unique ``Action:`` line, then applies
the same Action-plus-assistant-boundary supervision. Earlier messages, tools,
record masks, and the serialized source record are never changed.
"""

from __future__ import annotations

import importlib.util
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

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

ThoughtArm = Literal["keep_thought", "drop_thought"]
ARMS: tuple[ThoughtArm, ...] = ("keep_thought", "drop_thought")

_ACTION_LINE = re.compile(r"(?im)^[ \t]*Action[ \t]*:[ \t]*(.*)$")
_THOUGHT_PREFIX = re.compile(r"(?is)^\s*(?:Thought\s*:|<think(?:\s|>))")


def _load_reviewed_action_adapter() -> ModuleType:
    configured = os.environ.get("SCIENCEWORLD_ACTION_ONLY_LABELS")
    default = Path(__file__).resolve().with_name("action_only_labels.py")
    path = Path(configured).expanduser().resolve() if configured else default
    if not path.is_file():
        raise RuntimeError(
            "reviewed Action-only helper is unavailable; set "
            "SCIENCEWORLD_ACTION_ONLY_LABELS to action_only_labels.py"
        )
    spec = importlib.util.spec_from_file_location("_reviewed_scienceworld_action_labels", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load reviewed Action-only helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("action_only_decision", "tokenize_trajectory_action_only"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"reviewed Action-only helper lacks {name}: {path}")
    return module


_ACTION_ONLY = _load_reviewed_action_adapter()


def selected_arm_from_env() -> ThoughtArm:
    value = os.environ.get("SCIENCEWORLD_THOUGHT_ARM")
    if value not in ARMS:
        raise ValueError(
            "SCIENCEWORLD_THOUGHT_ARM must be exactly keep_thought or drop_thought"
        )
    return cast(ThoughtArm, value)


def _split_current_target(target: Any) -> tuple[str, str, str]:
    if not isinstance(target, str) or not target:
        raise ValueError("ScienceWorld assistant target must be nonempty text")
    parsed = parse_scienceworld_action(target)
    matches = list(_ACTION_LINE.finditer(target))
    if parsed is None or len(matches) != 1:
        raise ValueError(
            "current target must end with exactly one executable Action line"
        )
    match = matches[0]
    if match.group(1).strip() != parsed:
        raise ValueError("Action line differs from the command accepted by the runtime parser")
    return target[: match.start()], target[match.start() :], parsed


def _flat_ids(value: Any) -> list[int]:
    return probe._flat_token_ids(value)


def _render(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    *,
    tokenize: bool,
) -> Any:
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=tokenize,
        add_generation_prompt=False,
        enable_thinking=False,
        **chat_template_kwargs(tuple(dict(item) for item in tools)),
    )


def _teacher_prefix_token_positions(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    rendered: str,
    full_ids: Sequence[int],
    prefix: str,
) -> tuple[int, ...]:
    """Locate the masked current-target prefix that remains causally visible."""

    if not prefix:
        return ()
    target_start, _content_stop, _decoration = _ACTION_ONLY._target_bounds(messages, rendered)
    target = messages[-1].get("content")
    if not isinstance(target, str):
        raise ValueError("current assistant target is not text")
    prefix_range = (target_start, target_start + len(prefix))
    positions = tuple(
        position
        for position, (start, stop) in enumerate(
            _ACTION_ONLY._offsets(tokenizer, rendered, full_ids)
        )
        if stop > start and start < prefix_range[1] and stop > prefix_range[0]
    )
    if not positions:
        raise ValueError("teacher Thought prefix has zero input tokens")
    return positions


def _render_normalized_drop_target(tokenizer, messages, tools, command):
    """Mirror native template trim only when the entire rendering is identical.

    The raw record stays unchanged. Bounds are subsequently computed against the
    trimmed temporary target, preventing its removed leading spaces from shifting
    Action labels. Existing target/assistant-marker checks remain strict.
    """
    target = messages[-1]["content"]
    normalized = target.strip()
    if not normalized or parse_scienceworld_action(normalized) != command:
        raise ValueError("native target whitespace normalization changed the executable command")
    rendered = _render(tokenizer, messages, tools, tokenize=False)
    if not isinstance(rendered, str):
        raise ValueError("chat template did not return rendered text")
    normalized_messages = [dict(message) for message in messages]
    normalized_messages[-1] = {**normalized_messages[-1], "content": normalized}
    if normalized != target:
        normalized_rendered = _render(tokenizer, normalized_messages, tools, tokenize=False)
        if normalized_rendered != rendered:
            raise ValueError("target whitespace normalization changed native chat rendering")
    return normalized_messages, rendered


BaseTokenizer = Callable[[Any, Any, int], dict[str, Any]]


def _annotate_keep(
    tokenizer: Any,
    record: FullTrajectorySFTRecord,
    converted: dict[str, Any],
) -> dict[str, Any]:
    contexts = policy_decision_messages(record)
    tools = policy_decision_tools(record)
    if len(contexts) != len(converted["decisions"]):
        raise ValueError("reviewed Action-only decision count differs from the record")
    decisions: list[dict[str, Any]] = []
    prefix_tokens = 0
    thought_decisions = 0
    for context, decision_tools, old in zip(
        contexts, tools, converted["decisions"], strict=True
    ):
        messages = chat_template_messages(context)
        prefix, _action_target, _command = _split_current_target(messages[-1]["content"])
        rendered = _render(tokenizer, messages, decision_tools, tokenize=False)
        if not isinstance(rendered, str):
            raise ValueError("chat template did not return rendered text")
        has_teacher_thought = bool(_THOUGHT_PREFIX.match(prefix))
        positions = (
            _teacher_prefix_token_positions(
                tokenizer, messages, rendered, old["input_ids"], prefix
            )
            if has_teacher_thought
            else ()
        )
        if positions:
            thought_decisions += 1
            prefix_tokens += len(positions)
            if any(old["labels"][position] != -100 for position in positions):
                raise ValueError("teacher Thought prefix unexpectedly carries direct labels")
            if max(positions) >= min(old["action_positions"]):
                raise ValueError("teacher Thought prefix is not causally before the Action target")
        decisions.append(
            {
                **old,
                "current_teacher_prefix_tokens": len(positions),
                "current_teacher_thought_in_input": has_teacher_thought,
                "teacher_thought_causally_before_action": bool(positions),
            }
        )
    return {
        **converted,
        "arm": "keep_thought",
        "decisions": decisions,
        "current_teacher_prefix_tokens": prefix_tokens,
        "current_teacher_thought_decisions": thought_decisions,
        "current_teacher_thought_in_input": thought_decisions > 0,
        "teacher_thought_causally_before_action_decisions": thought_decisions,
    }


def _drop_current_thought(
    tokenizer: Any,
    record: FullTrajectorySFTRecord,
    max_length: int,
    *,
    base_tokenize: BaseTokenizer,
) -> dict[str, Any]:
    original = base_tokenize(tokenizer, record, max_length)
    contexts = policy_decision_messages(record)
    tools = policy_decision_tools(record)
    production_ids = render_policy_decision_token_ids(tokenizer, record)
    if not (
        len(original["decisions"]) == len(contexts) == len(tools) == len(production_ids)
    ):
        raise ValueError("production tokenization decision count differs from the record")

    decisions: list[dict[str, Any]] = []
    removed_prefix_characters = 0
    changed_input_decisions = 0
    for context, decision_tools, old_ids, old in zip(
        contexts, tools, production_ids, original["decisions"], strict=True
    ):
        if list(old["input_ids"]) != list(old_ids):
            raise ValueError("production tokenization has inconsistent input IDs")
        messages = chat_template_messages(context)
        history = tuple(messages[:-1])
        prefix, action_target, command = _split_current_target(messages[-1]["content"])
        dropped_messages = [dict(message) for message in messages]
        dropped_messages[-1] = {**dropped_messages[-1], "content": action_target}
        if tuple(dropped_messages[:-1]) != history:
            raise ValueError("drop_thought changed a system, user, or history message")
        if parse_scienceworld_action(action_target) != command:
            raise ValueError("drop_thought changed the executable command")

        dropped_messages, rendered = _render_normalized_drop_target(
            tokenizer, dropped_messages, decision_tools, command
        )
        full_ids = _flat_ids(_render(tokenizer, dropped_messages, decision_tools, tokenize=True))
        if len(full_ids) > max_length:
            raise ValueError(
                f"record {record.record_id} drop_thought decision has {len(full_ids)} "
                f"tokens, above max_length={max_length}; the adapter refuses to truncate"
            )
        converted = _ACTION_ONLY.action_only_decision(
            tokenizer, dropped_messages, rendered, full_ids
        )
        if converted["thought_supervised_tokens"] != 0:
            raise ValueError("drop_thought unexpectedly supervised Thought tokens")
        changed = list(full_ids) != list(old_ids)
        changed_input_decisions += int(changed)
        removed_prefix_characters += len(prefix)
        decisions.append(
            {
                **converted,
                "current_teacher_prefix_tokens": 0,
                "current_teacher_thought_in_input": False,
                "teacher_thought_causally_before_action": False,
                "input_ids_changed_from_keep": changed,
                "removed_prefix_characters": len(prefix),
            }
        )
    return {
        "arm": "drop_thought",
        "decisions": decisions,
        "sequence_tokens": max(item["sequence_tokens"] for item in decisions),
        "assistant_tokens": sum(item["assistant_tokens"] for item in decisions),
        "action_tokens": sum(item["action_tokens"] for item in decisions),
        "boundary_tokens": sum(item["boundary_tokens"] for item in decisions),
        "thought_supervised_tokens": 0,
        "current_teacher_prefix_tokens": 0,
        "current_teacher_thought_decisions": 0,
        "current_teacher_thought_in_input": False,
        "teacher_thought_causally_before_action_decisions": 0,
        "input_ids_changed_from_keep_decisions": changed_input_decisions,
        "removed_prefix_characters": removed_prefix_characters,
    }


def tokenize_trajectory_thought_conditioning(
    tokenizer: Any,
    record: FullTrajectorySFTRecord,
    max_length: int,
    *,
    arm: ThoughtArm,
    base_tokenize: BaseTokenizer | None = None,
) -> dict[str, Any]:
    """Tokenize one immutable record under an explicitly selected arm."""

    validate_native_no_memory_record(record)
    if arm not in ARMS:
        raise ValueError("arm must be exactly keep_thought or drop_thought")
    production = base_tokenize or probe._tokenize_trajectory
    if arm == "keep_thought":
        converted = _ACTION_ONLY.tokenize_trajectory_action_only(
            tokenizer, record, max_length, base_tokenize=production
        )
        return _annotate_keep(tokenizer, record, converted)
    return _drop_current_thought(
        tokenizer, record, max_length, base_tokenize=production
    )


__all__ = [
    "ARMS",
    "ThoughtArm",
    "selected_arm_from_env",
    "tokenize_trajectory_thought_conditioning",
]
