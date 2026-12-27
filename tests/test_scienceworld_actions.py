from __future__ import annotations

import pytest

from memdist.benchmarks.scienceworld.actions import parse_scienceworld_action


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Thought: inspect the room\nAction: look around", "look around"),
        ("Action: open the door to the hallway", "open the door to the hallway"),
        ("Action: focus on thought experiment card", "focus on thought experiment card"),
        ("  Action :   take orange juice  ", "take orange juice"),
        ("look around", "look around"),
        ("INVENTORY", "INVENTORY"),
    ],
)
def test_parse_scienceworld_action_accepts_one_explicit_or_confirmed_bare_command(
    content: str, expected: str
) -> None:
    assert parse_scienceworld_action(content) == expected


@pytest.mark.parametrize(
    "content",
    [
        "",
        "Thought: I should inspect the room before deciding.",
        "I should inspect the room before deciding.",
        "Thought: inspect\nlook around",
        "Action:",
        "Action: look around\nAction: inventory",
        "Action: look around\ninventory",
        "Action: look around\nObservation: You move to the hallway.",
        "Action: Thought: I should inspect the room",
        "Action: <think>inspect the room</think>",
        "open the door to the hallway",
        "look around and then inventory",
    ],
)
def test_parse_scienceworld_action_rejects_ambiguous_or_thought_text(content: str) -> None:
    assert parse_scienceworld_action(content) is None


def test_parse_scienceworld_action_rejects_long_single_line_thought() -> None:
    content = "Thought: " + "reason about the task " * 200
    assert parse_scienceworld_action(content) is None
