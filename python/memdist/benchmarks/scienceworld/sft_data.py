"""Extract ScienceWorld SFT decisions from canonical provider evidence."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from memdist.benchmarks.scienceworld.adapter import SUITE_ID
from memdist.benchmarks.seed_event_store import (
    SFTEvidenceContract,
    _artifact_bytes,
    _payloads,
    to_sft_examples,
)
from memdist.contracts import SFTExample
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord

from .actions import parse_scienceworld_action

MEMORY_PREFIX = "Historical experience (not current state):\n"


def validate_native_no_memory_record(record: FullTrajectorySFTRecord) -> None:
    """Accept native prompts both after exact removal and when retrieval was off."""
    if not isinstance(record, FullTrajectorySFTRecord):
        raise TypeError("ScienceWorld SFT accepts FullTrajectorySFTRecord only")
    if not record.native_messages:
        raise ValueError("ScienceWorld SFT requires native no-Memory records")
    for context in record.decision_contexts:
        for message in context:
            if message.role == "user" and (message.content or "").startswith(MEMORY_PREFIX):
                raise ValueError("ScienceWorld SFT user prompt still contains injected Memory")


class ScienceWorldSFTContract:
    """Bind extraction to an explicit train-case whitelist and family map."""

    def __init__(self, train_case_families: Mapping[str, str]) -> None:
        families = dict(train_case_families)
        if not families or any(not case_id or not family for case_id, family in families.items()):
            raise ValueError("ScienceWorld train case families must be non-empty text")
        self._train_case_families = families

    @property
    def suite_id(self) -> str:
        return SUITE_ID

    def strip_memory(self, content: str) -> tuple[str, bool]:
        # The extractor uses the recorded injection artifact for exact removal.
        if not content.startswith(MEMORY_PREFIX):
            return content, False
        marker = "\n\nGoal:"
        before, separator, after = content.rpartition(marker)
        if not separator or not before.startswith(MEMORY_PREFIX):
            raise ValueError("ScienceWorld Memory prompt has no unambiguous current goal")
        return "Goal:" + after, True

    def assert_training_case(self, case_id: str) -> None:
        if case_id not in self._train_case_families:
            raise ValueError(f"{case_id!r} is not in the selected ScienceWorld train set")

    def case_task_family(self, case_id: str) -> str:
        self.assert_training_case(case_id)
        return self._train_case_families[case_id]

    @staticmethod
    def masked_assistant_turn_indices(
        *, finish_reason: str, assistant_contents: Sequence[str]
    ) -> tuple[int, ...]:
        del finish_reason
        return tuple(
            index
            for index, content in enumerate(assistant_contents)
            if parse_scienceworld_action(content) is None
        )


def _document(artifact_root: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    digest = payload.get("artifact_sha256")
    if not isinstance(digest, str):
        raise ValueError("ScienceWorld provider evidence has no artifact identity")
    document = json.loads(_artifact_bytes(artifact_root, digest))
    if not isinstance(document, dict):
        raise ValueError("ScienceWorld provider evidence must contain a JSON object")
    return document


def _message(raw: Mapping[str, Any], *, response: bool = False) -> ChatMessage:
    role, content = raw.get("role"), raw.get("content")
    # The executed model runtime normalizes a legal null assistant response to
    # empty text. Preserve that decision and its raw artifact; the existing
    # no-action mask excludes it from supervision. Requests stay strict.
    if (
        response and role == "assistant" and "content" in raw and content is None
        and raw.get("tool_calls") in (None, [])
    ):
        content = ""
    if role not in {"system", "user", "assistant"} or not isinstance(content, str):
        raise ValueError("ScienceWorld provider message is malformed")
    return ChatMessage(role=role, content=content)


def _injected_text(connection: sqlite3.Connection, episode_id: str, artifact_root: Path) -> str:
    injections = _payloads(connection, episode_id, "memory_context_rendered")
    if len(injections) != 1:
        raise ValueError("ScienceWorld episode must have one recorded Memory context")
    record = injections[0].get("record")
    digest = record.get("artifact_sha256") if isinstance(record, dict) else None
    if not isinstance(digest, str):
        raise ValueError("ScienceWorld Memory context has no artifact identity")
    return _artifact_bytes(artifact_root, digest).decode("utf-8")


def _strip_exact_memory(
    messages: Sequence[ChatMessage], injected_text: str
) -> tuple[tuple[ChatMessage, ...], bool]:
    if not injected_text:
        return tuple(messages), False
    prefix = MEMORY_PREFIX + injected_text + "\n\n"
    cleaned: list[ChatMessage] = []
    removed = False
    for message in messages:
        if (
            message.role == "user"
            and message.content is not None
            and message.content.startswith(prefix)
        ):
            if removed:
                raise ValueError("ScienceWorld Memory appears in multiple provider messages")
            message = message.model_copy(update={"content": message.content[len(prefix) :]})
            removed = True
        cleaned.append(message)
    if not removed:
        raise ValueError("recorded ScienceWorld Memory was not found in the provider request")
    return tuple(cleaned), True


def _native_decisions(
    connection: sqlite3.Connection,
    episode_id: str,
    artifact_root: Path,
    contract: ScienceWorldSFTContract,
) -> tuple[tuple[tuple[ChatMessage, ...], ...], tuple[str, ...], tuple[int, ...], bool]:
    injected = _injected_text(connection, episode_id, artifact_root)
    rows = connection.execute(
        "SELECT event_type, payload_json FROM events WHERE episode_id = ? ORDER BY seq",
        (episode_id,),
    ).fetchall()
    requests: dict[tuple[str, int], dict[str, Any]] = {}
    contexts: list[tuple[ChatMessage, ...]] = []
    digests: list[str] = []
    length_masked: list[int] = []
    executed_actions: list[str] = []
    removed = False
    for event_type, payload_json in rows:
        payload = json.loads(str(payload_json))
        if event_type == "agent_finished":
            break
        if event_type == "tool_call":
            arguments = payload.get("arguments")
            action = arguments.get("action") if isinstance(arguments, dict) else None
            if payload.get("tool_name") == "scienceworld_step" and isinstance(action, str):
                executed_actions.append(action)
            continue
        if event_type not in {"agent_request_raw", "agent_response_raw"}:
            continue
        if event_type == "agent_request_raw" and payload.get("purpose") != "provider_raw_request":
            continue
        if payload.get("call_kind", "agent") != "agent":
            continue
        key = (payload.get("request_id"), payload.get("attempt"))
        if not isinstance(key[0], str) or not isinstance(key[1], int):
            raise ValueError("ScienceWorld provider evidence has no request identity")
        if event_type == "agent_request_raw":
            requests[key] = payload
            continue
        if not payload.get("final"):
            continue
        request_payload = requests.get(key)
        if request_payload is None:
            raise ValueError("ScienceWorld final response has no matching provider request")
        request, response = (
            _document(artifact_root, request_payload),
            _document(artifact_root, payload),
        )
        raw_messages, choices = request.get("messages"), response.get("choices")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("ScienceWorld raw request has no messages")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("ScienceWorld raw response must contain exactly one choice")
        raw_target = choices[0].get("message")
        if not isinstance(raw_target, dict):
            raise ValueError("ScienceWorld raw response has no assistant message")
        request_messages = tuple(_message(raw) for raw in raw_messages if isinstance(raw, dict))
        if len(request_messages) != len(raw_messages):
            raise ValueError("ScienceWorld raw request contains malformed messages")
        clean, stripped = _strip_exact_memory(request_messages, injected)
        removed = removed or stripped
        if not clean or clean[-1].role != "user":
            raise ValueError("ScienceWorld provider request must end with its current user prompt")
        contexts.append((*clean, _message(raw_target, response=True)))
        if choices[0].get("finish_reason") == "length":
            length_masked.append(len(contexts) - 1)
        digest = payload.get("artifact_sha256")
        if not isinstance(digest, str):
            raise ValueError("ScienceWorld provider response has no artifact identity")
        digests.append(digest)

    assistant_contents = tuple(context[-1].content or "" for context in contexts)
    parsed_actions = tuple(parse_scienceworld_action(content) or ""
                           for content in assistant_contents)
    if parsed_actions != tuple(executed_actions):
        raise ValueError("ScienceWorld raw policy targets disagree with executed actions")
    semantic_masked = contract.masked_assistant_turn_indices(
        finish_reason="terminal", assistant_contents=assistant_contents
    )
    masked = tuple(sorted(set(length_masked) | set(semantic_masked)))
    if not contexts:
        raise ValueError("ScienceWorld completed episode has no provider policy decisions")
    return tuple(contexts), tuple(digests), masked, removed


def extract_episode(
    connection: sqlite3.Connection,
    episode_id: str,
    *,
    contract: SFTEvidenceContract,
    artifact_root: Path,
) -> FullTrajectorySFTRecord:
    """Build no-Memory decisions from raw calls actually executed by ScienceWorld."""

    if not isinstance(contract, ScienceWorldSFTContract):
        raise TypeError("ScienceWorld extractor requires ScienceWorldSFTContract")
    prepared = _payloads(connection, episode_id, "episode_prepared")
    evaluations = _payloads(connection, episode_id, "evaluation_completed")
    finished = _payloads(connection, episode_id, "agent_finished")
    if len(prepared) != 1 or len(evaluations) != 1 or len(finished) != 1:
        raise ValueError(f"ScienceWorld episode {episode_id} is not durably complete")
    episode, outcome = prepared[0].get("episode"), evaluations[0].get("outcome")
    if not isinstance(episode, dict) or not isinstance(episode.get("spec"), dict):
        raise ValueError("ScienceWorld episode has malformed preparation evidence")
    if not isinstance(outcome, dict) or outcome.get("task_status") not in {"pass", "fail"}:
        raise ValueError("ScienceWorld SFT requires a completed task outcome")
    results = outcome.get("per_case_results")
    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
        raise ValueError("ScienceWorld episode must contain exactly one case result")
    case_id = results[0].get("case_id")
    if not isinstance(case_id, str):
        raise ValueError("ScienceWorld episode has no case identifier")
    contract.assert_training_case(case_id)
    spec = episode["spec"]
    contexts, digests, masked, removed = _native_decisions(
        connection, episode_id, artifact_root, contract
    )
    return FullTrajectorySFTRecord(
        record_id=episode_id,
        suite_id=contract.suite_id,
        task_family=contract.case_task_family(case_id),
        case_id=case_id,
        source_run_id=str(spec.get("run_id")),
        source_episode_id=episode_id,
        source_epoch_index=int(spec.get("epoch_index", -1)),
        outcome=str(outcome["task_status"]),
        source_memory_context_removed=removed,
        source_raw_response_sha256=digests,
        masked_assistant_turn_indices=masked,
        native_messages=True,
        decision_contexts=contexts,
        decision_tools=tuple(() for _ in contexts),
    )


def scienceworld_to_sft_examples(
    trajectories: Sequence[object],
) -> tuple[SFTExample, ...]:
    return to_sft_examples(trajectories)


__all__ = [
    "MEMORY_PREFIX",
    "ScienceWorldSFTContract",
    "extract_episode",
    "scienceworld_to_sft_examples",
    "validate_native_no_memory_record",
]
