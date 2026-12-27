"""Read SEED/MemRL event-store trajectories for benchmark SFT wrappers.

This module owns the SQLite event layout, provider-response JSON and artifact
store paths used by the current rollout implementation.  None of those details
belong to the MemDist algorithm core.

Stripping Memory matters more than it looks.  A student trained on contexts that
still contained retrieved Memory would be learning to imitate a teacher that had
help, and would then be evaluated without it.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Protocol, runtime_checkable

from memdist.contracts import SFTExample, SFTMessage
from memdist.contracts.base import canonical_json
from memdist.sft.records import (
    ChatMessage,
    FullTrajectorySFTRecord,
    policy_decision_messages,
    policy_decision_tools,
)


@runtime_checkable
class SFTEvidenceContract(Protocol):
    """What the extractor needs to know about one benchmark's rollouts."""

    @property
    def suite_id(self) -> str:
        """Identifier recorded on every produced record."""

    def strip_memory(self, content: str) -> tuple[str, bool]:
        """Return the policy input without injected Memory."""

    def assert_training_case(self, case_id: str) -> None:
        """Reject a case that must not become training data.

        Guards the train/gate boundary at the point where data is created, which
        is the only place it can be enforced cheaply.
        """

    def case_task_family(self, case_id: str) -> str:
        """Classify a case for family-stratified accounting."""

    def masked_assistant_turn_indices(
        self,
        *,
        finish_reason: str,
        assistant_contents: Sequence[str],
    ) -> tuple[int, ...]:
        """Return zero-based assistant turns retained as evidence but not supervised."""


def _payloads(
    connection: sqlite3.Connection, episode_id: str, event_type: str
) -> list[dict[str, object]]:
    rows = connection.execute(
        "SELECT payload_json FROM events WHERE episode_id = ? AND event_type = ? ORDER BY seq",
        (episode_id, event_type),
    ).fetchall()
    payloads: list[dict[str, object]] = []
    for (payload_json,) in rows:
        payload = json.loads(str(payload_json))
        if not isinstance(payload, dict):
            raise ValueError(f"episode {episode_id} has malformed {event_type} evidence")
        payloads.append(payload)
    return payloads


def _artifact_bytes(artifact_root: Path, digest: str) -> bytes:
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"malformed provider artifact digest: {digest!r}")
    path = artifact_root / "sha256" / digest[:2] / digest
    payload = path.read_bytes()
    observed = hashlib.sha256(payload).hexdigest()
    if observed != digest:
        raise ValueError(f"provider artifact {digest} does not match its content")
    return payload


def _raw_assistant_content(artifact_root: Path, payload: dict[str, object]) -> str:
    digest = payload.get("artifact_sha256")
    if not isinstance(digest, str):
        raise ValueError("provider raw response has no artifact identity")
    document = json.loads(_artifact_bytes(artifact_root, digest).decode("utf-8"))
    choices = document.get("choices") if isinstance(document, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("provider raw response does not carry exactly one choice")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("provider raw response has no assistant message")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("provider raw assistant completion is not text")
    return content


def _strip_memory(content: str, markers: Sequence[str]) -> tuple[str, bool]:
    for marker in markers:
        if marker in content:
            return content.split(marker, maxsplit=1)[0].rstrip(), True
    return content, False


def _messages_with_raw_targets(
    connection: sqlite3.Connection,
    episode_id: str,
    artifact_root: Path,
    contract: SFTEvidenceContract,
) -> tuple[list[ChatMessage], bool, tuple[str, ...]]:
    rows = connection.execute(
        "SELECT event_type, payload_json FROM events WHERE episode_id = ? "
        "AND event_type IN ('agent_response_raw', 'agent_message') ORDER BY seq",
        (episode_id,),
    ).fetchall()
    messages: list[ChatMessage] = []
    pending_raw: str | None = None
    pending_digest: str | None = None
    raw_digests: list[str] = []
    removed = False
    for event_type, payload_json in rows:
        payload = json.loads(str(payload_json))
        if str(event_type) == "agent_response_raw":
            if pending_raw is not None:
                raise ValueError("provider response was not consumed by one assistant turn")
            pending_raw = _raw_assistant_content(artifact_root, payload)
            pending_digest = str(payload["artifact_sha256"])
            continue
        message = payload.get("message")
        if not isinstance(message, dict):
            raise ValueError("agent message evidence is malformed")
        role = message.get("role")
        content = message.get("content")
        if role == "assistant":
            if pending_raw is None:
                raise ValueError("assistant turn has no preceding raw provider completion")
            if pending_digest is None:
                raise ValueError("raw provider completion has no artifact identity")
            content = pending_raw
            raw_digests.append(pending_digest)
            pending_raw = None
            pending_digest = None
        elif pending_raw is not None:
            raise ValueError("raw provider completion is not followed by its assistant turn")
        if role != "assistant" and isinstance(content, str):
            content, stripped = contract.strip_memory(content)
            removed = removed or stripped
        messages.append(ChatMessage.model_validate({"role": role, "content": content}))
    if pending_raw is not None:
        raise ValueError("terminal provider response has no normalized assistant evidence")
    return messages, removed, tuple(raw_digests)


def extract_episode(
    connection: sqlite3.Connection,
    episode_id: str,
    *,
    contract: SFTEvidenceContract,
    artifact_root: Path,
) -> FullTrajectorySFTRecord:
    prepared = _payloads(connection, episode_id, "episode_prepared")
    evaluations = _payloads(connection, episode_id, "evaluation_completed")
    if len(prepared) != 1 or len(evaluations) != 1:
        raise ValueError(f"episode {episode_id} is not durably complete")

    episode = prepared[0]["episode"]
    if not isinstance(episode, dict) or not isinstance(episode.get("spec"), dict):
        raise ValueError(f"episode {episode_id} has malformed preparation evidence")
    spec = episode["spec"]

    outcome = evaluations[0].get("outcome")
    if not isinstance(outcome, dict):
        raise ValueError(f"episode {episode_id} has malformed outcome evidence")
    task_status = outcome.get("task_status")
    if task_status not in {"pass", "fail"}:
        raise ValueError(f"episode {episode_id} has unsupported task status {task_status!r}")
    results = outcome.get("per_case_results")
    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
        raise ValueError(f"episode {episode_id} must contain exactly one case result")
    case_id = results[0].get("case_id")
    if not isinstance(case_id, str):
        raise ValueError(f"episode {episode_id} has no case identifier")
    contract.assert_training_case(case_id)

    finished = _payloads(connection, episode_id, "agent_finished")
    if len(finished) != 1 or not isinstance(finished[0].get("finish_reason"), str):
        raise ValueError(f"episode {episode_id} has malformed finish evidence")
    finish_reason = str(finished[0]["finish_reason"])

    messages, memory_removed, raw_digests = _messages_with_raw_targets(
        connection, episode_id, artifact_root, contract
    )
    # The runtime records the next observation prompt before checking the
    # terminal flag.  It has no assistant target and is not an SFT sample.
    if messages and messages[-1].role == "user":
        messages.pop()
    assistant_contents = tuple(
        message.content for message in messages if message.role == "assistant"
    )
    masked_assistant_turn_indices = contract.masked_assistant_turn_indices(
        finish_reason=finish_reason,
        assistant_contents=assistant_contents,
    )

    identity = {
        "case_id": case_id,
        "source_run_id": spec.get("run_id"),
        "source_episode_id": episode_id,
        "prompt_contract": FullTrajectorySFTRecord.model_fields["prompt_contract"].default,
        "assistant_target_contract": FullTrajectorySFTRecord.model_fields[
            "assistant_target_contract"
        ].default,
        "source_raw_response_sha256": raw_digests,
        "messages": [message.model_dump(mode="json") for message in messages],
    }
    if masked_assistant_turn_indices:
        identity["masked_assistant_turn_indices"] = masked_assistant_turn_indices
    return FullTrajectorySFTRecord(
        record_id=hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest(),
        suite_id=contract.suite_id,
        task_family=contract.case_task_family(case_id),
        case_id=case_id,
        source_run_id=str(spec.get("run_id")),
        source_episode_id=episode_id,
        source_epoch_index=int(spec.get("epoch_index", -1)),
        outcome=task_status,
        source_memory_context_removed=memory_removed,
        source_raw_response_sha256=raw_digests,
        masked_assistant_turn_indices=masked_assistant_turn_indices,
        messages=tuple(messages),
    )


def to_sft_examples(trajectories: Sequence[object]) -> tuple[SFTExample, ...]:
    """Convert normalized rollout records into policy-call training examples."""

    examples: list[SFTExample] = []
    for trajectory in trajectories:
        if not isinstance(trajectory, FullTrajectorySFTRecord):
            raise TypeError("SFT trajectory must be a FullTrajectorySFTRecord")
        decisions = zip(
            policy_decision_messages(trajectory), policy_decision_tools(trajectory), strict=True
        )
        for decision_index, (context, tools) in enumerate(decisions):
            assistant = context[-1]
            examples.append(
                SFTExample(
                    context=tuple(
                        SFTMessage(
                            role=message.role,
                            content=message.content,
                            tool_calls=message.tool_calls,
                            tool_call_id=message.tool_call_id,
                            name=message.name,
                        )
                        for message in context[:-1]
                    ),
                    target=assistant.content or "",
                    trajectory_id=trajectory.record_id,
                    decision_index=decision_index,
                    native_messages=trajectory.native_messages,
                    target_tool_calls=assistant.tool_calls,
                    tools=tools,
                    source_memory_context_removed=trajectory.source_memory_context_removed,
                )
            )
    return tuple(examples)


def write_jsonl(path: Path, records: Sequence[FullTrajectorySFTRecord]) -> str:
    if not records:
        raise ValueError("refusing to write an empty SFT dataset")
    payload = "".join(canonical_json(record) + "\n" for record in records).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary)
        raise
    return hashlib.sha256(payload).hexdigest()
