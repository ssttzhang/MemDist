"""ALFWorld catalog/action protocol tests without the optional package."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from memdist.benchmarks.alfworld.sft_data import AlfworldSFTContract, extract_episode
from memrl.tasks.alfworld import (
    ALFWORLD_TASK_TYPE_TO_FAMILY,
    ALFWorldActionError,
    ALFWorldAdapterError,
    _OfficialSession,
    _ProcessOfficialSession,
    catalog_digest,
    decode_react_action,
    make_case,
    retrieval_query,
    task_family_from_text,
    visible_reset_text,
)


def _fake_process_worker(connection, _config_path: str, locator: str) -> None:  # type: ignore[no-untyped-def]
    connection.send({"ok": True, "kind": "ready", "pid": 1})
    try:
        while True:
            request = connection.recv()
            request_id = request["request_id"]
            operation = request["operation"]
            if operation == "close":
                connection.send({"ok": True, "request_id": request_id, "result": None})
                return
            if operation == "reset":
                result = {
                    "observation": "You are in a room.\n\nYour task is to: look",
                    "goal": "look",
                    "admissible_commands": ["look"],
                }
            else:
                time.sleep(0.1)
                result = {
                    "observation": f"{locator}:{request['action']}",
                    "reward": 0.0,
                    "done": False,
                    "won": False,
                    "admissible_commands": ["look"],
                }
            connection.send({"ok": True, "request_id": request_id, "result": result})
    finally:
        connection.close()


def _failing_process_worker(connection, _config_path: str, _locator: str) -> None:  # type: ignore[no-untyped-def]
    connection.send(
        {
            "ok": False,
            "kind": "startup_error",
            "error_type": "FakeSetupError",
            "message": "setup failed",
        }
    )
    connection.close()


@pytest.mark.parametrize(
    ("path", "family"),
    [
        ("pick_and_place_simple-Apple-CounterTop-1", "pick_and_place"),
        ("pick_clean_then_place_in_recep-Sponge-Drawer-1", "pick_clean_then_place"),
        ("pick_heat_then_place_in_recep-Mug-Cabinet-1", "pick_heat_then_place"),
        ("pick_cool_then_place_in_recep-Tomato-Fridge-1", "pick_cool_then_place"),
        ("look_at_obj_in_light-Pillow-DeskLamp-1", "look_at_obj"),
        ("pick_two_obj_and_place-Apple-Bowl-1", "pick_two_obj"),
    ],
)
def test_six_official_task_families(path: str, family: str) -> None:
    assert task_family_from_text(path) == family


def test_legacy_official_task6_is_pick_two_objects() -> None:
    assert ALFWORLD_TASK_TYPE_TO_FAMILY[6] == "pick_two_obj"


def test_case_id_and_catalog_digest_are_order_stable_and_portable() -> None:
    first = make_case(
        "/private/data/pick_and_place_simple-Apple-CounterTop-1/trial-001/game.tw-pddl",
        "train",
    )
    second = make_case(
        "/other/root/look_at_obj_in_light-Pillow-DeskLamp-1/trial-002/game.tw-pddl",
        "valid_unseen",
    )

    assert first.case_id == ("alfworld:train:pick_and_place_simple-Apple-CounterTop-1/trial-001")
    relocated = make_case(
        "/different/mount/pick_and_place_simple-Apple-CounterTop-1/trial-001/game.tw-pddl",
        "train",
    )
    assert relocated.locator_digest == first.locator_digest
    assert "/private" not in json.dumps(first.model_dump(mode="json"))
    assert catalog_digest([first, second]) == catalog_digest([second, first])


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Thought: inspect first\nAction: go to cabinet 1", "go to cabinet 1"),
        ("thought\naction: inventory", "inventory"),
        ("```\nAction: take apple 1 from countertop 2\n```", "take apple 1 from countertop 2"),
        ("Action: look at pillow 3 under desklamp 1\nextra", "look at pillow 3 under desklamp 1"),
    ],
)
def test_react_decoder(response: str, expected: str) -> None:
    assert decode_react_action(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        "Thought only",
        "Action:",
        "Action: dance wildly",
        "Action: look\nAction: inventory",
        "Action: go to cabinet 1 and then open it",
    ],
)
def test_react_decoder_rejects_ambiguous_or_unsupported_output(response: str) -> None:
    with pytest.raises(ALFWorldActionError):
        decode_react_action(response)


def test_react_decoder_can_enforce_current_admissible_commands() -> None:
    assert (
        decode_react_action("Action: OPEN CABINET 1", admissible_commands=["open cabinet 1"])
        == "open cabinet 1"
    )
    with pytest.raises(ALFWorldActionError):
        decode_react_action("Action: open cabinet 2", admissible_commands=["open cabinet 1"])


def test_sft_masks_only_responses_that_used_the_runtime_fallback() -> None:
    contract = AlfworldSFTContract()
    raw_qwen_response = (
        "<think>\nI should inspect the counter.\n</think>\n\n"
        "Thought: Look for the target object.\n"
        "Action: go to countertop 1"
    )

    assert contract.masked_assistant_turn_indices(
        finish_reason="won",
        assistant_contents=(
            raw_qwen_response,
            "Thought: Pick it up.\nAction: take soapbar 1 from countertop 1",
            "<think>truncated before producing an action",
            "Thought: ambiguous\nAction: inventory\nAction: look",
        ),
    ) == (2, 3)


def test_sft_strips_production_memory_prompt_and_preserves_current_step() -> None:
    contract = AlfworldSFTContract()
    current_prompt = (
        "Observation: You are in a kitchen.\n"
        "Admissible actions: look, inventory, go to countertop 1"
    )
    content = (
        "Relevant retrieved Memory (historical experience only):\n"
        "The Memory below is historical.\n\n"
        "A previous agent found an apple in cabinet 2.\n\n"
        "CURRENT STEP (authoritative observation and admissible actions):\n"
        + current_prompt
    )

    stripped, removed = contract.strip_memory(content)

    assert removed
    assert stripped == current_prompt
    assert "previous agent" not in stripped


def test_sft_rejects_malformed_production_memory_prompt() -> None:
    contract = AlfworldSFTContract()

    with pytest.raises(ValueError, match="no authoritative current-step payload"):
        contract.strip_memory(
            "Relevant retrieved Memory (historical experience only):\n"
            "Memory without the runtime current-step boundary"
        )


def test_production_extractor_removes_runtime_memory_context(tmp_path: Path) -> None:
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

    current_prompt = "Observation: kitchen\nAdmissible actions: look, inventory"
    request = json.dumps(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Relevant retrieved Memory (historical experience only):\n"
                        "Historical action: open cabinet 1\n\n"
                        "CURRENT STEP (authoritative observation and admissible actions):\n"
                        + current_prompt
                    ),
                }
            ]
        }
    ).encode()
    response = json.dumps(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Thought: inspect\nAction: look",
                    }
                }
            ]
        }
    ).encode()
    request_digest = hashlib.sha256(request).hexdigest()
    response_digest = hashlib.sha256(response).hexdigest()
    for digest, raw in ((request_digest, request), (response_digest, response)):
        artifact = tmp_path / "sha256" / digest[:2] / digest
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(raw)
    event(
        "agent_request_raw",
        {
            "purpose": "provider_raw_request",
            "request_id": "request-1",
            "attempt": 0,
            "artifact_sha256": request_digest,
        },
    )
    event(
        "agent_response_raw",
        {
            "request_id": "request-1",
            "attempt": 0,
            "final": True,
            "artifact_sha256": response_digest,
        },
    )
    event(
        "episode_prepared",
        {"episode": {"spec": {"run_id": "a" * 64, "epoch_index": 0}}},
    )
    event("agent_finished", {"finish_reason": "won"})
    event(
        "evaluation_completed",
        {
            "outcome": {
                "task_status": "pass",
                "per_case_results": [
                    {
                        "case_id": (
                            "alfworld:train:pick_and_place_simple-Apple-CounterTop-1/trial-001"
                        )
                    }
                ],
            }
        },
    )
    connection.commit()

    record = extract_episode(
        connection,
        episode_id,
        contract=AlfworldSFTContract(),
        artifact_root=tmp_path,
    )

    assert record.source_memory_context_removed
    assert record.native_messages
    assert record.decision_contexts[0][0].content == current_prompt
    assert "Historical action" not in json.dumps(record.model_dump(mode="json"))
    connection.close()


def test_visible_reset_and_query_strip_welcome_and_private_state() -> None:
    visible, goal = visible_reset_text(
        "-= Welcome to TextWorld, ALFWorld! =-\n\n"
        "You are in a kitchen.\n\nYour task is to: put a clean sponge in the drawer"
    )
    query = retrieval_query("pick_clean_then_place", goal, visible)

    assert "Welcome" not in visible
    assert json.loads(query) == {
        "schema": "alfworld_retrieval_query/v2",
        "task_family": "pick_clean_then_place",
        "goal": "put a clean sponge in the drawer",
        "visible_observation": (
            "You are in a kitchen.\n\nYour task is to: put a clean sponge in the drawer"
        ),
    }


def test_retrieval_query_distinguishes_scenes_with_the_same_goal() -> None:
    goal = "put the apple in the bowl"
    kitchen = retrieval_query(
        "pick_and_place",
        goal,
        "You are in a kitchen. Your task is to: put the apple in the bowl",
    )
    bedroom = retrieval_query(
        "pick_and_place",
        goal,
        "You are in a bedroom. Your task is to: put the apple in the bowl",
    )

    assert kitchen != bedroom
    assert json.loads(kitchen)["visible_observation"].startswith("You are in a kitchen.")
    assert json.loads(bedroom)["visible_observation"].startswith("You are in a bedroom.")


def test_official_textworld_steps_are_process_serialized() -> None:
    guard = threading.Lock()
    active = 0
    max_active = 0

    class UnsafeEnvironment:
        def step(self, actions: list[str]):  # type: ignore[no-untyped-def]
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.02)
            with guard:
                active -= 1
            return (
                [f"did {actions[0]}"],
                [0.0],
                [False],
                {
                    "won": [False],
                    "admissible_commands": [[]],
                },
            )

    sessions = [_OfficialSession(UnsafeEnvironment()) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda item: item[0].step(f"look {item[1]}"),
                zip(sessions, range(4), strict=True),
            )
        )

    assert max_active == 1
    assert [result.observation for result in results] == [
        "did look 0",
        "did look 1",
        "did look 2",
        "did look 3",
    ]


def test_process_official_sessions_step_in_parallel_and_close() -> None:
    context = multiprocessing.get_context("fork")
    sessions = [
        _ProcessOfficialSession(
            Path("unused.yaml"),
            f"case-{index}",
            process_context=context,
            worker_target=_fake_process_worker,
        )
        for index in range(4)
    ]
    try:
        assert len({session.worker_pid for session in sessions}) == 4
        for session in sessions:
            session.reset()
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(lambda session: session.step("look"), sessions))
        elapsed = time.monotonic() - started
        assert elapsed < 0.3
        assert [result.observation for result in results] == [
            f"case-{index}:look" for index in range(4)
        ]
    finally:
        for session in sessions:
            session.close()
            session.close()
    assert all(session.worker_pid is None for session in sessions)


def test_process_official_session_reports_startup_failure_without_orphan() -> None:
    with pytest.raises(ALFWorldAdapterError, match="FakeSetupError"):
        _ProcessOfficialSession(
            Path("unused.yaml"),
            "case",
            process_context=multiprocessing.get_context("fork"),
            worker_target=_failing_process_worker,
        )


def test_process_official_session_uses_production_spawn_context() -> None:
    session = _ProcessOfficialSession(
        Path("unused.yaml"),
        "spawn-case",
        worker_target=_fake_process_worker,
    )
    try:
        assert session.reset().goal == "look"
        assert session.step("look").observation == "spawn-case:look"
    finally:
        session.close()
