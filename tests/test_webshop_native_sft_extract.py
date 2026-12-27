from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from memdist.benchmarks.seed_event_store import to_sft_examples
from memdist.benchmarks.webshop.adapter import WebshopSFTContract
from memdist.benchmarks.webshop.sft_data import _message, extract_episode
from memrl.tasks.webshop_engine import WEBSHOP_SYSTEM_MEMORY_PREFIX


def test_null_assistant_content_is_empty_but_missing_content_is_malformed() -> None:
    assert _message(
        {"role": "assistant", "content": None},
        allow_null_assistant_content=True,
    ).content == ""
    for raw in (
        {"role": "assistant"},
        {"role": "assistant", "content": 0},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "tool"}]},
        {"role": "user", "content": None},
    ):
        with pytest.raises(ValueError, match="message is malformed"):
            _message(raw, allow_null_assistant_content=True)
    with pytest.raises(ValueError, match="message is malformed"):
        _message({"role": "assistant", "content": None})


def _store_artifact(root: Path, document: object) -> str:
    raw = json.dumps(document).encode()
    digest = hashlib.sha256(raw).hexdigest()
    path = root / "sha256" / digest[:2] / digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return digest


def test_native_extractor_removes_runtime_memory_and_preserves_raw_decisions(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE events(seq INTEGER PRIMARY KEY, episode_id TEXT, "
        "event_type TEXT, payload_json TEXT)"
    )
    episode_id = "e" * 64

    def event(event_type: str, payload: object) -> None:
        connection.execute(
            "INSERT INTO events(episode_id,event_type,payload_json) VALUES(?,?,?)",
            (episode_id, event_type, json.dumps(payload)),
        )

    prompts = (
        "Your task is to find a red mug.\nAction: search[<your query>]",
        "Search results for red mug.\nAction: click[item 1]",
    )
    targets = (
        "Thought: Search by attributes.\nAction: search[red mug]",
        "Thought: Open the matching item.\nAction: click[item 1]",
    )
    memory = WEBSHOP_SYSTEM_MEMORY_PREFIX + "\n\nHistorical action: search[blue cup]"
    response_digests = []
    for index, (prompt, target) in enumerate(zip(prompts, targets, strict=True), start=1):
        request_digest = _store_artifact(
            tmp_path,
            {
                "messages": [
                    {"role": "system", "content": memory},
                    {"role": "user", "content": prompt},
                ]
            },
        )
        provider_target = (
            "reason through the product constraints\n</think>\n\n" + target
            if index == 1
            else target
        )
        response_digest = _store_artifact(
            tmp_path,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": provider_target,
                            "reasoning_content": None,
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )
        response_digests.append(response_digest)
        request_id = f"request-{index}"
        event(
            "agent_request_raw",
            {
                "artifact_sha256": request_digest,
                "purpose": "provider_raw_request",
                "request_id": request_id,
                "attempt": 1,
                "call_kind": "agent",
            },
        )
        event(
            "agent_response_raw",
            {
                "artifact_sha256": response_digest,
                "request_id": request_id,
                "attempt": 1,
                "call_kind": "agent",
                "final": True,
            },
        )

    event(
        "episode_prepared",
        {"episode": {"spec": {"run_id": "a" * 64, "epoch_index": 0}}},
    )
    event("agent_finished", {"finish_reason": "success"})
    event(
        "evaluation_completed",
        {
            "outcome": {
                "task_status": "pass",
                "per_case_results": [{"case_id": "webshop:train:000500"}],
            }
        },
    )
    connection.commit()

    record = extract_episode(
        connection,
        episode_id,
        contract=WebshopSFTContract(),
        artifact_root=tmp_path,
    )

    assert record.source_memory_context_removed
    assert record.native_messages
    assert record.source_raw_response_sha256 == tuple(response_digests)
    assert tuple(context[0].content for context in record.decision_contexts) == prompts
    assert tuple(context[-1].content for context in record.decision_contexts) == targets
    assert all(
        tuple(message.role for message in context) == ("user", "assistant")
        for context in record.decision_contexts
    )
    assert "Historical action" not in record.model_dump_json()

    examples = to_sft_examples((record,))
    assert len(examples) == 2
    assert all(example.source_memory_context_removed for example in examples)
    assert tuple(example.target for example in examples) == targets
    connection.close()


@pytest.mark.parametrize(
    ("content", "finish_reason"),
    (("not an action", "invalid_action_format"), (None, "stop"), ("", "stop")),
)
def test_native_extractor_masks_invalid_or_empty_terminal_completion(
    tmp_path: Path,
    content: str | None,
    finish_reason: str,
) -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE events(seq INTEGER PRIMARY KEY, episode_id TEXT, "
        "event_type TEXT, payload_json TEXT)"
    )
    episode_id = "f" * 64

    def event(event_type: str, payload: object) -> None:
        connection.execute(
            "INSERT INTO events(episode_id,event_type,payload_json) VALUES(?,?,?)",
            (episode_id, event_type, json.dumps(payload)),
        )

    request_digest = _store_artifact(
        tmp_path,
        {"messages": [{"role": "user", "content": "Choose one WebShop action"}]},
    )
    response_digest = _store_artifact(
        tmp_path,
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish_reason,
                }
            ]
        },
    )
    request_id = "request-invalid"
    event(
        "agent_request_raw",
        {
            "artifact_sha256": request_digest,
            "purpose": "provider_raw_request",
            "request_id": request_id,
            "attempt": 1,
            "call_kind": "agent",
        },
    )
    event(
        "agent_response_raw",
        {
            "artifact_sha256": response_digest,
            "request_id": request_id,
            "attempt": 1,
            "call_kind": "agent",
            "final": True,
        },
    )
    event(
        "episode_prepared",
        {"episode": {"spec": {"run_id": "b" * 64, "epoch_index": 1}}},
    )
    event("agent_finished", {"finish_reason": finish_reason})
    event(
        "evaluation_completed",
        {
            "outcome": {
                "task_status": "fail",
                "per_case_results": [{"case_id": "webshop:train:000501"}],
            }
        },
    )
    connection.commit()

    record = extract_episode(
        connection,
        episode_id,
        contract=WebshopSFTContract(),
        artifact_root=tmp_path,
    )

    assert record.masked_assistant_turn_indices == (0,)
    assert not record.source_memory_context_removed
    if content is None:
        assert record.decision_contexts[0][-1].content == ""
    connection.close()
