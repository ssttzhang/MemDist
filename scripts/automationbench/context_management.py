"""Deterministic compaction of model-visible AutomationBench API search history."""
from __future__ import annotations

import copy
import json


def deduplicate_api_search_history(body: dict) -> tuple[dict, dict]:
    """Replace repeated API cards using only messages preceding each card.

    The first occurrence stays complete. Recomputing this deterministic view
    from the native history preserves every earlier output message when the
    history grows, without storing a second mutable conversation in the worker.
    """
    result = copy.deepcopy(body)
    calls = {}
    seen_definitions = {}
    stats = {"policy": "api_search_dedup", "changed_search_messages": 0,
             "deduplicated_definitions": 0, "removed_characters": 0}
    for message in result.get("messages", []):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                calls[call["id"]] = call.get("function", {}).get("name")
        if (message.get("role") != "tool"
                or calls.get(message.get("tool_call_id")) != "api_search"):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            continue
        entries = []
        for index, entry in enumerate(payload["results"]):
            if not isinstance(entry, dict) or not entry.get("id"):
                entries.append(entry)
                continue
            definition = json.dumps(entry, sort_keys=True, ensure_ascii=False)
            if definition not in seen_definitions:
                seen_definitions[definition] = (message.get("tool_call_id"), index)
                entries.append(entry)
                continue
            call_id, first_index = seen_definitions[definition]
            reference = {"id": entry["id"], "summary": (
                f"Identical API definition in earlier tool result {call_id}, "
                f"results[{first_index}].")}
            if len(json.dumps(reference, ensure_ascii=False)) >= len(definition):
                entries.append(entry)
                continue
            entries.append(reference)
            stats["deduplicated_definitions"] += 1
        if entries != payload["results"]:
            payload["results"] = entries
            message["content"] = json.dumps(payload, ensure_ascii=False)
            stats["changed_search_messages"] += 1
            stats["removed_characters"] += len(content) - len(message["content"])
    return result, stats


def compact_api_search_history(body: dict, *, recent_turns: int = 5) -> tuple[dict, dict]:
    """Keep recent decisions intact; summarize and deduplicate older API cards.

    Only api_search tool responses are eligible. Equality uses the entire original
    API definition, so changed definitions of the same API remain separate.
    The native environment's original messages are never mutated.
    """
    if recent_turns < 1:
        raise ValueError("recent_turns must be positive")
    result = copy.deepcopy(body)
    messages = result.get("messages", [])
    assistant_positions = [i for i, message in enumerate(messages)
                           if message.get("role") == "assistant"]
    recent_start = assistant_positions[-recent_turns] if len(assistant_positions) >= recent_turns else 0
    calls = {}
    seen_definitions = set()
    stats = {"policy": "api_search_compact", "recent_full_turns": recent_turns,
             "changed_search_messages": 0, "compacted_definitions": 0,
             "deduplicated_definitions": 0, "removed_characters": 0}
    for index, message in enumerate(messages):
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                calls[call["id"]] = call.get("function", {}).get("name")
        if (index >= recent_start or message.get("role") != "tool"
                or calls.get(message.get("tool_call_id")) != "api_search"):
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            continue
        entries = []
        for entry in payload["results"]:
            if not isinstance(entry, dict) or not entry.get("id"):
                entries.append(entry)
                continue
            definition = json.dumps(entry, sort_keys=True, ensure_ascii=False)
            if definition in seen_definitions:
                entries.append({"id": entry["id"], "summary": "Same API summary as earlier."})
                stats["deduplicated_definitions"] += 1
            else:
                seen_definitions.add(definition)
                card = {key: entry[key] for key in ("id", "method", "description", "url") if key in entry}
                entries.append(card)
                stats["compacted_definitions"] += int(card != entry)
        if entries != payload["results"]:
            payload["results"] = entries
            message["content"] = json.dumps(payload, ensure_ascii=False)
            stats["changed_search_messages"] += 1
            stats["removed_characters"] += len(content) - len(message["content"])
    return result, stats
