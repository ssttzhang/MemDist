"""Extract WebShop SFT decisions from the actual provider transport."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from memdist.benchmarks.seed_event_store import (
    SFTEvidenceContract,
    _artifact_bytes,
    _payloads,
)
from memdist.benchmarks.webshop.adapter import WebshopSFTContract
from memdist.contracts.base import canonical_json
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord
from memrl.runtimes.qwen_thinking import split_embedded_qwen_thinking
from memrl.tasks.webshop_engine import WEBSHOP_SYSTEM_MEMORY_PREFIX


def _document(artifact_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    digest = payload.get("artifact_sha256")
    if not isinstance(digest, str):
        raise ValueError("WebShop provider evidence has no artifact identity")
    document = json.loads(_artifact_bytes(artifact_root, digest))
    if not isinstance(document, dict):
        raise ValueError("WebShop provider evidence must contain a JSON object")
    return document


def _message(
    raw: dict[str, Any],
    *,
    split_thinking: bool = False,
    allow_null_assistant_content: bool = False,
) -> ChatMessage:
    role, content = raw.get("role"), raw.get("content")
    # An immediate stop may be returned as explicit null instead of empty text.
    if (
        allow_null_assistant_content
        and role == "assistant"
        and "content" in raw
        and content is None
        and not raw.get("tool_calls")
        and not raw.get("reasoning_content")
    ):
        content = ""
    if role not in {"system", "user", "assistant"} or not isinstance(content, str):
        raise ValueError("WebShop provider message is malformed")
    if split_thinking and role == "assistant":
        content, _ = split_embedded_qwen_thinking(
            content,
            raw.get("reasoning_content"),
        )
    return ChatMessage(role=role, content=content)


def _without_runtime_memory(
    messages: list[ChatMessage],
    contract: WebshopSFTContract,
) -> tuple[tuple[ChatMessage, ...], bool]:
    clean: list[ChatMessage] = []
    removed = False
    runtime_prefix = WEBSHOP_SYSTEM_MEMORY_PREFIX + "\n\n"
    for message in messages:
        if (
            message.role == "system"
            and message.content is not None
            and message.content.startswith(runtime_prefix)
        ):
            removed = True
            continue
        if message.role != "assistant" and message.content is not None:
            content, stripped = contract.strip_memory(message.content)
            removed = removed or stripped
            if stripped and not content:
                continue
            message = message.model_copy(update={"content": content})
        clean.append(message)
    return tuple(clean), removed


def _native_decisions(
    connection: sqlite3.Connection,
    episode_id: str,
    artifact_root: Path,
    contract: WebshopSFTContract,
) -> tuple[
    tuple[tuple[ChatMessage, ...], ...],
    tuple[str, ...],
    tuple[int, ...],
    bool,
]:
    requests: dict[tuple[str, int], dict[str, Any]] = {}
    consumed: set[str] = set()
    contexts: list[tuple[ChatMessage, ...]] = []
    response_digests: list[str] = []
    response_masked: list[int] = []
    memory_removed = False
    rows = connection.execute(
        "SELECT event_type, payload_json FROM events WHERE episode_id = ? "
        "AND event_type IN ('agent_request_raw', 'agent_response_raw') ORDER BY seq",
        (episode_id,),
    )
    for event_type, payload_json in rows:
        payload = json.loads(str(payload_json))
        if not isinstance(payload, dict) or payload.get("call_kind", "agent") != "agent":
            continue
        request_id, attempt = payload.get("request_id"), payload.get("attempt")
        if event_type == "agent_request_raw":
            if payload.get("purpose") != "provider_raw_request":
                continue
            if not isinstance(request_id, str) or not isinstance(attempt, int):
                raise ValueError("WebShop provider request has no request identity")
            requests[(request_id, attempt)] = payload
            continue
        if not payload.get("final"):
            continue
        if not isinstance(request_id, str) or not isinstance(attempt, int):
            raise ValueError("WebShop provider response has no request identity")
        request_payload = requests.get((request_id, attempt))
        if request_payload is None:
            raise ValueError("WebShop final response has no matching provider request")
        if request_id in consumed:
            raise ValueError("WebShop policy decision has multiple final responses")
        consumed.add(request_id)

        request = _document(artifact_root, request_payload)
        response = _document(artifact_root, payload)
        raw_messages = request.get("messages")
        choices = response.get("choices")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("WebShop raw request has no messages")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("WebShop raw response must contain exactly one choice")
        raw_target = choices[0].get("message")
        if not isinstance(raw_target, dict):
            raise ValueError("WebShop raw response has no assistant message")
        assistant = _message(
            raw_target,
            split_thinking=True,
            allow_null_assistant_content=True,
        )
        if assistant.role != "assistant":
            raise ValueError("WebShop raw response target is not an assistant")

        request_messages = []
        for raw in raw_messages:
            if not isinstance(raw, dict):
                raise ValueError("WebShop raw request contains malformed message")
            request_messages.append(_message(raw))
        clean_messages, stripped = _without_runtime_memory(request_messages, contract)
        memory_removed = memory_removed or stripped
        if not clean_messages or clean_messages[-1].role != "user":
            raise ValueError("WebShop provider request must end with its current user prompt")
        contexts.append((*clean_messages, assistant))

        digest = payload.get("artifact_sha256")
        if not isinstance(digest, str):
            raise ValueError("WebShop provider response has no artifact identity")
        response_digests.append(digest)
        if not assistant.content or choices[0].get("finish_reason") == "length":
            response_masked.append(len(contexts) - 1)

    if not contexts:
        raise ValueError("WebShop completed episode has no provider policy decisions")
    return (
        tuple(contexts),
        tuple(response_digests),
        tuple(response_masked),
        memory_removed,
    )


def extract_episode(
    connection: sqlite3.Connection,
    episode_id: str,
    *,
    contract: SFTEvidenceContract,
    artifact_root: Path,
) -> FullTrajectorySFTRecord:
    """Build no-Memory WebShop decisions from recorded provider requests."""

    if not isinstance(contract, WebshopSFTContract):
        raise TypeError("WebShop native extractor requires WebshopSFTContract")
    prepared = _payloads(connection, episode_id, "episode_prepared")
    evaluations = _payloads(connection, episode_id, "evaluation_completed")
    finished = _payloads(connection, episode_id, "agent_finished")
    if len(prepared) != 1 or len(evaluations) != 1 or len(finished) != 1:
        raise ValueError(f"WebShop episode {episode_id} is not durably complete")
    episode = prepared[0].get("episode")
    outcome = evaluations[0].get("outcome")
    if not isinstance(episode, dict) or not isinstance(episode.get("spec"), dict):
        raise ValueError("WebShop episode has malformed preparation evidence")
    if not isinstance(outcome, dict) or outcome.get("task_status") not in {"pass", "fail"}:
        raise ValueError("WebShop SFT requires a completed task outcome")
    results = outcome.get("per_case_results")
    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
        raise ValueError("WebShop episode must contain exactly one case result")
    case_id = results[0].get("case_id")
    if not isinstance(case_id, str):
        raise ValueError("WebShop episode has no case identifier")
    contract.assert_training_case(case_id)

    spec = episode["spec"]
    contexts, digests, response_masked, removed = _native_decisions(
        connection, episode_id, artifact_root, contract
    )
    assistant_contents = tuple(context[-1].content or "" for context in contexts)
    semantic_masked = contract.masked_assistant_turn_indices(
        finish_reason=str(finished[0].get("finish_reason", "")),
        assistant_contents=assistant_contents,
    )
    masked = tuple(sorted(set(response_masked) | set(semantic_masked)))
    identity = {
        "case_id": case_id,
        "source_run_id": spec.get("run_id"),
        "source_episode_id": episode_id,
        "source_raw_response_sha256": digests,
        "decision_contexts": [
            [message.model_dump(mode="json") for message in context] for context in contexts
        ],
        "masked_assistant_turn_indices": masked,
    }
    return FullTrajectorySFTRecord(
        record_id=hashlib.sha256(canonical_json(identity).encode()).hexdigest(),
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
