from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from memdist.benchmarks.scienceworld.sft_data import (
    MEMORY_PREFIX,
    ScienceWorldSFTContract,
    extract_episode,
    scienceworld_to_sft_examples,
)
from memdist.benchmarks.scienceworld.thought_labels import (
    ThoughtArm,
    tokenize_trajectory_thought_conditioning,
)

RUN_ID = "1" * 64
EPISODE_ID = "2" * 64


def _artifact(root: Path, value: object, *, raw: bool = False) -> str:
    payload = value if raw else json.dumps(value, separators=(",", ":")).encode()
    assert isinstance(payload, bytes)
    digest = hashlib.sha256(payload).hexdigest()
    path = root / "sha256" / digest[:2] / digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return digest


def _event(connection: sqlite3.Connection, seq: int, kind: str, payload: object) -> None:
    connection.execute(
        "INSERT INTO events(seq, episode_id, event_type, payload_json) VALUES (?, ?, ?, ?)",
        (seq, EPISODE_ID, kind, json.dumps(payload, separators=(",", ":"))),
    )


def _fixture(
    tmp_path: Path, *, first_finish_reason: str = "stop",
    final_message: dict | None = None,
    injected: str = "Past trace with a misleading Goal: token.",
) -> tuple[sqlite3.Connection, Path]:
    artifacts = tmp_path / "artifacts"
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE events(seq INTEGER, episode_id TEXT, event_type TEXT, payload_json TEXT)"
    )
    injection_digest = _artifact(artifacts, injected.encode(), raw=True)
    prompt = (
        (MEMORY_PREFIX + injected + "\n\n" if injected else "")
        + "Goal: heat the water\nInitial observation:\nA kitchen."
        + "\n\nAuthoritative current observation:\nA kitchen."
    )
    request_digest = _artifact(
        artifacts,
        {"messages": [{"role": "user", "content": prompt}]},
    )
    response_digest = _artifact(
        artifacts,
        {
            "choices": [
                {
                    "finish_reason": first_finish_reason,
                    "message": {
                        "role": "assistant",
                        "content": "Thought: act\nAction: open cupboard",
                    },
                }
            ]
        },
    )
    bad_request_digest = _artifact(
        artifacts,
        {"messages": [{"role": "user", "content": prompt}]},
    )
    bad_response_digest = _artifact(
        artifacts,
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": final_message if final_message is not None else {
                        "role": "assistant", "content": "I cannot decide\nMaybe wait"
                    },
                }
            ]
        },
    )
    _event(
        connection,
        1,
        "episode_prepared",
        {"episode": {"spec": {"run_id": RUN_ID, "epoch_index": 0}}},
    )
    _event(
        connection, 2, "memory_context_rendered", {"record": {"artifact_sha256": injection_digest}}
    )
    # Real MemRL logs include assembled-request evidence without provider IDs.
    _event(
        connection,
        3,
        "agent_request_raw",
        {"purpose": "assembled_request", "artifact_sha256": request_digest},
    )
    _event(
        connection,
        4,
        "agent_request_raw",
        {
            "call_kind": "agent",
            "purpose": "provider_raw_request",
            "request_id": "r1",
            "attempt": 1,
            "artifact_sha256": request_digest,
        },
    )
    _event(
        connection,
        5,
        "agent_response_raw",
        {
            "call_kind": "agent",
            "request_id": "r1",
            "attempt": 1,
            "final": True,
            "artifact_sha256": response_digest,
        },
    )
    _event(
        connection,
        6,
        "tool_call",
        {"tool_name": "scienceworld_step", "arguments": {"action": "open cupboard"}},
    )
    _event(
        connection,
        7,
        "agent_request_raw",
        {
            "call_kind": "agent",
            "purpose": "provider_raw_request",
            "request_id": "r2",
            "attempt": 1,
            "artifact_sha256": bad_request_digest,
        },
    )
    _event(
        connection,
        8,
        "agent_response_raw",
        {
            "call_kind": "agent",
            "request_id": "r2",
            "attempt": 1,
            "final": True,
            "artifact_sha256": bad_response_digest,
        },
    )
    # Aligned runtime executes an empty native action for the unparseable response.
    _event(
        connection, 9, "tool_call", {"tool_name": "scienceworld_step", "arguments": {"action": ""}}
    )
    _event(connection, 11, "agent_finished", {"finish_reason": "terminal"})
    _event(
        connection,
        10,
        "evaluation_completed",
        {
            "outcome": {
                "task_status": "fail",
                "per_case_results": [{"case_id": "sciworld_1", "status": "fail"}],
            }
        },
    )
    connection.commit()
    return connection, artifacts


class _CharacterTokenizer:
    """Exercise the label adapters with Qwen chat boundaries and exact offsets."""

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not add_generation_prompt and not enable_thinking
        rendered = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
            for message in messages
        )
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered

    def __call__(self, rendered, *, add_special_tokens, return_offsets_mapping):
        assert return_offsets_mapping
        return {
            "input_ids": self.encode(rendered, add_special_tokens=add_special_tokens),
            "offset_mapping": [(index, index + 1) for index in range(len(rendered))],
        }


@pytest.mark.parametrize("arm", ["drop_thought", "keep_thought"])
def test_thought_labels_accept_native_no_memory_and_stripped_records(
    tmp_path: Path, arm: ThoughtArm
) -> None:
    contract = ScienceWorldSFTContract({"sciworld_1": "use-thermometer"})
    native_db, native_artifacts = _fixture(tmp_path / "native", injected="")
    stripped_db, stripped_artifacts = _fixture(tmp_path / "stripped")
    with closing(native_db), closing(stripped_db):
        native = extract_episode(
            native_db, EPISODE_ID, contract=contract, artifact_root=native_artifacts
        )
        stripped = extract_episode(
            stripped_db, EPISODE_ID, contract=contract, artifact_root=stripped_artifacts
        )
    assert native.source_memory_context_removed is False
    assert stripped.source_memory_context_removed is True
    assert native.masked_assistant_turn_indices == (1,)

    tokenizer = _CharacterTokenizer()
    result = tokenize_trajectory_thought_conditioning(tokenizer, native, 1024, arm=arm)
    assert result == tokenize_trajectory_thought_conditioning(tokenizer, stripped, 1024, arm=arm)
    (decision,) = result["decisions"]
    rendered = "".join(map(chr, decision["input_ids"]))
    assert ("Thought: act" in rendered) == (arm == "keep_thought")
    assert decision["thought_supervised_tokens"] == 0
    target = "".join(chr(label) for label in decision["labels"] if label != -100)
    assert target == "Action: open cupboard<|im_end|>\n"
    assert native.decision_contexts[0][-1].content == "Thought: act\nAction: open cupboard"


@pytest.mark.parametrize("removed", [False, True])
def test_thought_labels_reject_residual_memory_prefix(tmp_path: Path, removed: bool) -> None:
    connection, artifacts = _fixture(tmp_path, injected="")
    with closing(connection):
        record = extract_episode(
            connection,
            EPISODE_ID,
            contract=ScienceWorldSFTContract({"sciworld_1": "use-thermometer"}),
            artifact_root=artifacts,
        )
    prompt, target = record.decision_contexts[0]
    assert prompt.content is not None
    prefixed_prompt = MEMORY_PREFIX + "Past trace.\n\n" + prompt.content
    injected = prompt.model_copy(update={"content": prefixed_prompt})
    residual = record.model_copy(
        update={
            "decision_contexts": ((injected, target), *record.decision_contexts[1:]),
            "source_memory_context_removed": removed,
        }
    )

    with pytest.raises(ValueError, match="Memory"):
        tokenize_trajectory_thought_conditioning(
            _CharacterTokenizer(), residual, 1024, arm="drop_thought"
        )


def test_extracts_actual_provider_context_and_masks_nonexecuted_response(tmp_path: Path) -> None:
    connection, artifacts = _fixture(tmp_path)
    contract = ScienceWorldSFTContract({"sciworld_1": "use-thermometer"})
    record = extract_episode(connection, EPISODE_ID, contract=contract, artifact_root=artifacts)

    assert record.record_id == EPISODE_ID
    assert record.source_memory_context_removed is True
    assert record.task_family == "use-thermometer"
    assert record.masked_assistant_turn_indices == (1,)
    first_prompt = record.decision_contexts[0][0].content
    assert first_prompt is not None and first_prompt.startswith("Goal: heat the water")
    assert "Past trace" not in first_prompt
    examples = scienceworld_to_sft_examples((record,))
    assert len(examples) == 1
    assert examples[0].target.endswith("Action: open cupboard")
    assert examples[0].context[0].content == first_prompt


def test_train_whitelist_rejects_control_case(tmp_path: Path) -> None:
    connection, artifacts = _fixture(tmp_path)
    contract = ScienceWorldSFTContract({"sciworld_9": "other"})
    with pytest.raises(ValueError, match="selected ScienceWorld train set"):
        extract_episode(connection, EPISODE_ID, contract=contract, artifact_root=artifacts)


def test_length_finished_executed_action_is_retained_but_masked(tmp_path: Path) -> None:
    connection, artifacts = _fixture(tmp_path, first_finish_reason="length")
    record = extract_episode(
        connection,
        EPISODE_ID,
        contract=ScienceWorldSFTContract({"sciworld_1": "family"}),
        artifact_root=artifacts,
    )
    assert record.masked_assistant_turn_indices == (0, 1)
    assert scienceworld_to_sft_examples((record,)) == ()


@pytest.mark.parametrize("tool_calls", [None, []])
def test_null_assistant_response_preserved_empty_and_masked(tmp_path, tool_calls):
    connection, artifacts = _fixture(tmp_path, final_message={
        "role": "assistant", "content": None, "reasoning_content": "private reasoning",
        "tool_calls": tool_calls,
    })
    before = tuple(connection.execute("SELECT payload_json FROM events ORDER BY seq"))
    record = extract_episode(connection, EPISODE_ID,
        contract=ScienceWorldSFTContract({"sciworld_1": "family"}), artifact_root=artifacts)
    assert record.decision_contexts[-1][-1].content == ""
    assert record.masked_assistant_turn_indices == (1,)
    assert record.source_memory_context_removed is True
    assert len(record.source_raw_response_sha256) == 2
    examples = scienceworld_to_sft_examples((record,))
    assert len(examples) == 1 and examples[0].target.endswith("Action: open cupboard")
    assert "private reasoning" not in str(examples)
    assert tuple(connection.execute("SELECT payload_json FROM events ORDER BY seq")) == before
    raw = json.loads((artifacts / "sha256" / record.source_raw_response_sha256[-1][:2]
                      / record.source_raw_response_sha256[-1]).read_text())
    assert raw["choices"][0]["message"]["content"] is None


@pytest.mark.parametrize("message", [
    {"role": "assistant"}, {"role": "assistant", "content": 7},
    {"role": "assistant", "content": []}, {"role": "user", "content": None},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "unexpected"}]},
])
def test_other_malformed_response_shapes_still_fail(tmp_path, message):
    connection, artifacts = _fixture(tmp_path, final_message=message)
    with pytest.raises(ValueError, match="provider message is malformed"):
        extract_episode(connection, EPISODE_ID,
            contract=ScienceWorldSFTContract({"sciworld_1": "family"}), artifact_root=artifacts)


def test_null_request_message_stays_invalid():
    from memdist.benchmarks.scienceworld.sft_data import _message
    with pytest.raises(ValueError, match="provider message is malformed"):
        _message({"role": "assistant", "content": None})
