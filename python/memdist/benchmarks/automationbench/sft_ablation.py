"""Explicit paired SFT data ablations; the default extractor is unchanged."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from memdist.sft.records import FullTrajectorySFTRecord


def _copy_native_record(record: Mapping[str, Any]) -> dict[str, Any]:
    FullTrajectorySFTRecord.model_validate(record)
    if not record.get("native_messages"):
        raise ValueError("AutomationBench content ablation requires native messages")
    return copy.deepcopy(dict(record))


def remove_tool_call_content(record: Mapping[str, Any]) -> dict[str, Any]:
    """Clear assistant tool-call prose throughout every native decision context.

    Copy one native v4 JSONL trajectory, clearing ``content`` on all assistant
    messages carrying tool calls, including historical messages and the current
    target. Native messages live inside ``decision_contexts``; the v4 schema
    requires the legacy ``messages`` field to be empty for native records.

    Tool names, argument strings, observations, system/user messages and
    tool-free assistant messages remain unchanged. IDs/digests retain their
    source-evidence meaning, as with the historical current-only diagnostic.
    """
    transformed = _copy_native_record(record)
    for context in transformed["decision_contexts"]:
        for message in context:
            if message["role"] == "assistant" and message.get("tool_calls"):
                message["content"] = ""
    return transformed


def remove_tool_call_target_content(record: Mapping[str, Any]) -> dict[str, Any]:
    """Reproduce the historical current-only diagnostic, retaining history prose.

    Each ``decision_contexts`` item contains the actual request history followed
    by its current assistant target. Only that last message's ``content`` becomes
    an empty string when it has tool calls. Historical assistant prose and
    tool-free terminal targets remain intact, as do tool argument strings.

    Existing IDs and response digests continue to identify the source evidence;
    they are not identities of the transformed completion. The caller records
    this explicit ablation alongside the separate output dataset.
    """
    transformed = _copy_native_record(record)
    for context in transformed["decision_contexts"]:
        target = context[-1]
        if target.get("tool_calls"):
            target["content"] = ""
    return transformed
