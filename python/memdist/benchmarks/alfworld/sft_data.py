"""ALFWorld's side of the SFT evidence contract.

Only three things about SFT extraction are ALFWorld-specific: which case
identifiers may become training data, which markers introduce injected Memory
into a prompt, and how a case maps onto a task family.  Everything else lives in
:mod:`memdist.benchmarks.seed_event_store`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from memdist.benchmarks.alfworld.adapter import SUITE_ID
from memdist.benchmarks.alfworld.families import task_family
from memdist.benchmarks.seed_event_store import (
    SFTEvidenceContract,
    _artifact_bytes,
    _payloads,
    to_sft_examples,
    write_jsonl,
)
from memdist.contracts import SFTExample
from memdist.contracts.base import canonical_json
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord
from memrl.tasks.alfworld import ALFWorldActionError, decode_react_action

#: Prefix of the only case identifiers admissible as training data.  The gate
#: panels must never leak into SFT, so the boundary is enforced here rather than
#: trusted to callers.
TRAIN_CASE_PREFIX = f"{SUITE_ID}:train:"

#: Texts the runtime writes immediately before injected Memory.  Both lanes that
#: ever produced sealed evidence are listed, because a rollout recorded under
#: either one must still yield a clean student input.
MEMORY_MARKERS: tuple[str, ...] = (
    "\n\nPrior ALFWorld whole-episode experiences follow.",
    "Prior ALFWorld whole-episode experiences follow.",
    "\n\nRelevant retrieved Memory for this turn:\n",
)

# The current runtime places retrieved Memory before the authoritative
# observation, so the legacy "keep everything before the marker" helper cannot
# parse it.  These strings intentionally mirror
# ``ALFWorldAgentRuntime._memory_user_prompt``.
RUNTIME_MEMORY_PREFIX = "Relevant retrieved Memory (historical experience only):\n"
RUNTIME_CURRENT_STEP_MARKER = (
    "\n\nCURRENT STEP (authoritative observation and admissible actions):\n"
)


class AlfworldSFTContract:
    """Bind ALFWorld to the benchmark-independent SFT extractor."""

    @property
    def suite_id(self) -> str:
        return SUITE_ID

    @property
    def memory_markers(self) -> Sequence[str]:
        return MEMORY_MARKERS

    def strip_memory(self, content: str) -> tuple[str, bool]:
        from memdist.benchmarks.seed_event_store import _strip_memory

        if content.startswith(RUNTIME_MEMORY_PREFIX):
            _memory_prompt, separator, current_prompt = content.rpartition(
                RUNTIME_CURRENT_STEP_MARKER
            )
            if not separator or not current_prompt:
                raise ValueError(
                    "ALFWorld runtime Memory prompt has no authoritative current-step payload"
                )
            return current_prompt, True
        return _strip_memory(content, MEMORY_MARKERS)

    def assert_training_case(self, case_id: str) -> None:
        if not case_id.startswith(TRAIN_CASE_PREFIX):
            raise ValueError(f"{case_id!r} is not an ALFWorld train case")

    def case_task_family(self, case_id: str) -> str:
        return task_family(case_id)

    def masked_assistant_turn_indices(
        self,
        *,
        finish_reason: str,
        assistant_contents: Sequence[str],
    ) -> tuple[int, ...]:
        del finish_reason
        return tuple(
            index
            for index, content in enumerate(assistant_contents)
            if not _is_executed_action_target(content)
        )


def alfworld_to_sft_examples(trajectories: Sequence[object]) -> tuple[SFTExample, ...]:
    """Remove the empty lane left by a standalone runtime Memory message."""

    cleaned: list[FullTrajectorySFTRecord] = []
    for trajectory in trajectories:
        if not isinstance(trajectory, FullTrajectorySFTRecord):
            raise TypeError("ALFWorld SFT trajectory must be a FullTrajectorySFTRecord")
        messages = tuple(
            message
            for message in trajectory.messages
            if not (message.role == "system" and message.content == "")
        )
        cleaned.append(trajectory.model_copy(update={"messages": messages}))
    return to_sft_examples(cleaned)


def _document(artifact_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    digest = payload.get("artifact_sha256")
    if not isinstance(digest, str):
        raise ValueError("ALFWorld provider evidence has no artifact identity")
    document = json.loads(_artifact_bytes(artifact_root, digest))
    if not isinstance(document, dict):
        raise ValueError("ALFWorld provider evidence must contain a JSON object")
    return document


def _message(raw: dict[str, Any]) -> ChatMessage:
    role, content = raw.get("role"), raw.get("content")
    if role not in {"system", "user", "assistant"} or not isinstance(content, str):
        raise ValueError("ALFWorld provider message is malformed")
    return ChatMessage(role=role, content=content)


def _native_decisions(
    connection: sqlite3.Connection,
    episode_id: str,
    artifact_root: Path,
    contract: AlfworldSFTContract,
) -> tuple[
    tuple[tuple[ChatMessage, ...], ...],
    tuple[str, ...],
    tuple[int, ...],
    bool,
]:
    """Recover actual provider contexts and remove standalone runtime Memory."""

    requests: dict[tuple[str, int], dict[str, Any]] = {}
    consumed: set[str] = set()
    contexts: list[tuple[ChatMessage, ...]] = []
    response_digests: list[str] = []
    length_masked: list[int] = []
    removed = False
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
                raise ValueError("ALFWorld provider request has no request identity")
            requests[(request_id, attempt)] = payload
            continue
        if not payload.get("final"):
            continue
        if not isinstance(request_id, str) or not isinstance(attempt, int):
            raise ValueError("ALFWorld provider response has no request identity")
        request_payload = requests.get((request_id, attempt))
        if request_payload is None:
            raise ValueError("ALFWorld final response has no matching provider request")
        if request_id in consumed:
            raise ValueError("ALFWorld policy decision has multiple final responses")
        consumed.add(request_id)
        request = _document(artifact_root, request_payload)
        response = _document(artifact_root, payload)
        raw_messages = request.get("messages")
        choices = response.get("choices")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("ALFWorld raw request has no messages")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError("ALFWorld raw response must contain exactly one choice")
        raw_target = choices[0].get("message")
        if not isinstance(raw_target, dict):
            raise ValueError("ALFWorld raw response has no assistant message")
        assistant = _message(raw_target)
        if assistant.role != "assistant":
            raise ValueError("ALFWorld raw response target is not an assistant")

        messages: list[ChatMessage] = []
        for raw in raw_messages:
            if not isinstance(raw, dict):
                raise ValueError("ALFWorld raw request contains malformed message")
            message = _message(raw)
            if message.role != "assistant":
                content, stripped = contract.strip_memory(message.content or "")
                removed = removed or stripped
                if stripped and not content:
                    continue
                message = message.model_copy(update={"content": content})
            messages.append(message)
        if not messages or messages[-1].role != "user":
            raise ValueError("ALFWorld provider request must end with its current user prompt")
        contexts.append((*messages, assistant))
        digest = payload.get("artifact_sha256")
        if not isinstance(digest, str):
            raise ValueError("ALFWorld provider response has no artifact identity")
        response_digests.append(digest)
        if choices[0].get("finish_reason") == "length":
            length_masked.append(len(contexts) - 1)
    if not contexts:
        raise ValueError("ALFWorld completed episode has no provider policy decisions")
    return tuple(contexts), tuple(response_digests), tuple(length_masked), removed


def extract_episode(
    connection: sqlite3.Connection,
    episode_id: str,
    *,
    contract: SFTEvidenceContract,
    artifact_root: Path,
) -> FullTrajectorySFTRecord:
    """Extract ALFWorld SFT targets from the recorded native provider transport."""

    if not isinstance(contract, AlfworldSFTContract):
        raise TypeError("ALFWorld native extractor requires AlfworldSFTContract")
    prepared = _payloads(connection, episode_id, "episode_prepared")
    evaluations = _payloads(connection, episode_id, "evaluation_completed")
    finished = _payloads(connection, episode_id, "agent_finished")
    if len(prepared) != 1 or len(evaluations) != 1 or len(finished) != 1:
        raise ValueError(f"ALFWorld episode {episode_id} is not durably complete")
    episode = prepared[0].get("episode")
    outcome = evaluations[0].get("outcome")
    if not isinstance(episode, dict) or not isinstance(episode.get("spec"), dict):
        raise ValueError("ALFWorld episode has malformed preparation evidence")
    if not isinstance(outcome, dict) or outcome.get("task_status") not in {"pass", "fail"}:
        raise ValueError("ALFWorld SFT requires a completed task outcome")
    results = outcome.get("per_case_results")
    if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
        raise ValueError("ALFWorld episode must contain exactly one case result")
    case_id = results[0].get("case_id")
    if not isinstance(case_id, str):
        raise ValueError("ALFWorld episode has no case identifier")
    contract.assert_training_case(case_id)
    spec = episode["spec"]
    contexts, digests, length_masked, removed = _native_decisions(
        connection, episode_id, artifact_root, contract
    )
    assistant_contents = tuple(context[-1].content or "" for context in contexts)
    semantic_masked = contract.masked_assistant_turn_indices(
        finish_reason=str(finished[0].get("finish_reason", "")),
        assistant_contents=assistant_contents,
    )
    masked = tuple(sorted(set(length_masked) | set(semantic_masked)))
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


def _is_executed_action_target(content: str) -> bool:
    """Keep raw responses whose action was eligible for environment execution.

    The runtime uses :func:`decode_react_action` at the same boundary.  Responses
    that fail it are executed only through the ``inventory`` fallback and must
    remain masked.  A decodable raw response may include Qwen's ``<think>``
    block; preserving that provider text is required by the SFT evidence path.
    """
    try:
        decode_react_action(content)
    except ALFWorldActionError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-db", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--episode-id", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    uri = f"file:{args.events_db.resolve()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        artifact_root = args.artifact_root or args.events_db.parent / "artifacts"
        contract = AlfworldSFTContract()
        records = [
            extract_episode(
                connection,
                episode_id,
                contract=contract,
                artifact_root=artifact_root,
            )
            for episode_id in args.episode_id
        ]
    finally:
        connection.close()
    digest = write_jsonl(args.output, records)
    print(f"wrote {len(records)} records to {args.output} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
