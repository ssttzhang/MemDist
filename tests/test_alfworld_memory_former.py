"""Whole-Episode ALFWorld Memory and leakage tests."""

from __future__ import annotations

import json

import pytest

import memrl.tasks.alfworld as alfworld
from memrl.contracts.memory import MemoryReflectionResult, PipelineContext
from memrl.contracts.runtime import AgentResult, RuntimeEvent, RuntimeEventKind
from memrl.domain.outcome import FailureClass, OutcomeObservation, OutcomeRef, TaskStatus
from memrl.memory.alfworld_former import ALFWorldEvidenceFormer, ALFWorldHybridEvidenceFormer
from memrl.memory.errors import FormingError
from memrl.tasks.alfworld_engine import format_alfworld_user_message


def _prompt(observation: str, actions: list[str]) -> str:
    return format_alfworld_user_message(observation, actions, initial=True)


def _trajectory(observation: str = "The apple is now in the bowl.") -> list[RuntimeEvent]:
    return [
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={"message": {"role": "system", "content": "private prompt"}},
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": {
                    "role": "user",
                    "content": _prompt(
                        "You are in a room. Your task is to: put the apple in the bowl",
                        ["take apple 1 from countertop 1", "inventory"],
                    ),
                }
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": {
                    "role": "assistant",
                    "content": "Thought: take it.\nAction: take apple 1 from countertop 1",
                }
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.TOOL_REQUEST,
            payload={
                "call_id": "step-1",
                "tool_name": "alfworld_step",
                "arguments": {"action": "take apple 1 from countertop 1"},
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.TOOL_RESULT,
            payload={
                "call_id": "step-1",
                "output_text": json.dumps(
                    {
                        "schema": "alfworld_step_result/v1",
                        "accepted": True,
                        "action": "take apple 1 from countertop 1",
                        "observation": observation,
                        "reward": 1.0,
                        "done": True,
                        "won": True,
                    }
                ),
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": {
                    "role": "user",
                    "content": _prompt(observation, ["look", "inventory"]),
                }
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.FINISHED,
            payload={
                "result": AgentResult(
                    episode_id="episode-1",
                    final_text="{}",
                    num_turns=1,
                    finish_reason="won",
                ).model_dump(mode="json")
            },
        ),
    ]


def _outcome() -> OutcomeObservation:
    return OutcomeObservation(
        outcome_ref=OutcomeRef("outcome-1"),
        episode_id="episode-1",
        task_status=TaskStatus.PASS,
        failure_class=FailureClass.SUCCESS,
        task_metrics={"accuracy": 1.0},
        raw_artifact_hashes=["a" * 64],
    )


def _context() -> PipelineContext:
    return PipelineContext(
        run_id="run-1",
        episode_id="episode-1",
        namespace="alfworld:test",
        query_text=alfworld.retrieval_query(
            "pick_and_place",
            "put the apple in the bowl",
            "You are in a room. Your task is to: put the apple in the bowl",
        ),
    )


def test_former_builds_one_searchable_whole_episode_without_system_prompt() -> None:
    drafts = ALFWorldEvidenceFormer().form(_trajectory(), _outcome(), _context())

    assert len(drafts) == 1
    draft = drafts[0]
    payload = json.loads(draft.payload_text)
    assert draft.searchable_text == _context().query_text
    assert json.loads(draft.searchable_text)["visible_observation"] == (
        "You are in a room. Your task is to: put the apple in the bowl"
    )
    assert payload["query"] == {
        "schema": "alfworld_retrieval_query/v1",
        "task_family": "pick_and_place",
        "goal": "put the apple in the bowl",
    }
    assert "You are in a room" not in draft.renderable_text
    assert payload["transitions"][-1]["observation"] == "The apple is now in the bowl."
    assert payload["invalid_attempts"] == []
    assert not ({"reward", "done", "won"} & payload["transitions"][-1].keys())
    assert '"reward"' not in draft.payload_text
    assert '"done"' not in draft.payload_text
    assert '"reward"' not in draft.renderable_text
    assert '"done"' not in draft.renderable_text
    assert '"won"' not in draft.renderable_text
    assert "private prompt" not in draft.payload_text
    assert "private prompt" not in draft.renderable_text
    assert "SUCCESSFUL MEMORY" in draft.renderable_text
    assert "<think>" not in draft.renderable_text
    assert len(draft.renderable_text) <= 4_000


def test_hybrid_former_drops_assistant_parent_echo_from_child_memory() -> None:
    trajectory = _trajectory()
    parent_echo = (
        "Prior ALFWorld whole-episode experiences follow. Relevant retrieved Memory "
        "[memory 1] PARENT-UNIQUE SUCCESSFUL MEMORY"
    )
    trajectory[2] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={
            "message": {
                "role": "assistant",
                "content": f"Thought: {parent_echo}\nAction: take apple 1 from countertop 1",
            }
        },
    )

    draft = ALFWorldHybridEvidenceFormer().form(trajectory, _outcome(), _context())[0]
    payload = json.loads(draft.payload_text)

    assert payload["projection_policy"] == "no_raw_assistant_or_thought_v1"
    assert "assistant" not in payload["transitions"][0]
    assert parent_echo not in draft.payload_text
    assert parent_echo not in draft.renderable_text
    assert "PARENT-UNIQUE" not in draft.payload_text
    assert "<think>" not in draft.payload_text


def test_hybrid_success_keeps_reflection_as_evidence_but_does_not_inject_it() -> None:
    reflection = MemoryReflectionResult(
        final_text="REFLECTION-ONLY advice that must not enter the policy prompt",
        runtime_plugin_id="reflection-runtime",
        runtime_plugin_version="1",
        assembled_request_artifact="c" * 64,
        raw_request_artifacts=["d" * 64],
        raw_response_artifacts=["e" * 64],
        result_artifact="f" * 64,
    )

    draft = ALFWorldHybridEvidenceFormer().form_reflected(
        _trajectory(), _outcome(), _context(), reflection
    )[0]
    payload = json.loads(draft.payload_text)

    assert payload["reflection"]["text"] == reflection.final_text
    assert reflection.final_text not in draft.renderable_text
    assert "Model reflection" not in draft.renderable_text
    assert "Successful grounded trace" in draft.renderable_text


@pytest.mark.parametrize(
    ("assistant", "tool_action", "visible"),
    [
        ("Action: take apple 1 from countertop 1", "take apple 1 from countertop 1", True),
        (
            "Thought: take it.\nAction: take apple 1 from countertop 1\nAction: inventory",
            "take apple 1 from countertop 1",
            False,
        ),
        ("Thought: take it.\nAction: inventory", "take apple 1 from countertop 1", False),
        ("Thought: improvise.\nAction: dance wildly", "dance wildly", False),
        (
            "<think>take it.</think>\n<action>take apple 1 from countertop 1</action>",
            "take apple 1 from countertop 1",
            False,
        ),
    ],
)
def test_hybrid_former_renders_only_unique_legal_action_matching_tool_request(
    assistant: str,
    tool_action: str,
    visible: bool,
) -> None:
    trajectory = _trajectory()
    trajectory[2] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={"message": {"role": "assistant", "content": assistant}},
    )
    trajectory[3] = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_REQUEST,
        payload={
            "call_id": "step-1",
            "tool_name": "alfworld_step",
            "arguments": {"action": tool_action},
        },
    )

    draft = ALFWorldHybridEvidenceFormer().form(trajectory, _outcome(), _context())[0]
    transition = json.loads(draft.payload_text)["transitions"][0]

    assert transition["strict_projection"] is visible
    assert transition["action"] == (tool_action if visible else None)
    assert ("1. Action: take apple 1 from countertop 1" in draft.renderable_text) is visible


@pytest.mark.parametrize(
    "marker",
    [
        "Prior ALFWorld whole-episode experiences follow",
        "SUCCESSFUL MEMORY",
        "FAILED MEMORY",
        "Relevant retrieved Memory",
        "<think>copied parent</think>",
    ],
)
def test_hybrid_reflection_fails_closed_on_parent_scaffold(marker: str) -> None:
    reflection = MemoryReflectionResult(
        final_text=f"Task Pattern: {marker}",
        runtime_plugin_id="reflection-runtime",
        runtime_plugin_version="1",
        assembled_request_artifact="c" * 64,
        raw_request_artifacts=["d" * 64],
        raw_response_artifacts=["e" * 64],
        result_artifact="f" * 64,
    )

    with pytest.raises(FormingError):
        ALFWorldHybridEvidenceFormer().form_reflected(
            _trajectory(), _outcome(), _context(), reflection
        )


def test_former_reconstructs_committed_prefix_replayed_after_runtime_crash() -> None:
    trajectory = _trajectory()
    trajectory[2:5] = [
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": {
                    "role": "assistant",
                    "content": (
                        "Thought: replaying a committed pre-interruption action.\n"
                        "Action: go to countertop 1"
                    ),
                }
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": {
                    "role": "user",
                    "content": _prompt(
                        "An apple is on the countertop.",
                        ["take apple 1 from countertop 1"],
                    ),
                }
            },
        ),
    ]

    draft = ALFWorldEvidenceFormer().form(trajectory, _outcome(), _context())[0]
    transition = json.loads(draft.payload_text)["transitions"][0]

    assert transition == {
        "accepted": True,
        "action": "go to countertop 1",
        "assistant": (
            "Thought: replaying a committed pre-interruption action.\nAction: go to countertop 1"
        ),
        "observation": "An apple is on the countertop.",
        "replayed": True,
        "step": 1,
    }


def test_former_preserves_model_visible_invalid_attempt_and_feedback() -> None:
    trajectory = _trajectory()
    trajectory[2:2] = [
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": {
                    "role": "assistant",
                    "content": "Thought: I need to inspect the room before choosing.",
                }
            },
        ),
        RuntimeEvent(
            kind=RuntimeEventKind.MESSAGE,
            payload={
                "message": {
                    "role": "user",
                    "content": (
                        "Invalid action format: no Action field. Return exactly one supported "
                        "single-line `Action: <action>`."
                    ),
                }
            },
        ),
    ]

    draft = ALFWorldEvidenceFormer().form(trajectory, _outcome(), _context())[0]
    payload = json.loads(draft.payload_text)

    assert payload["invalid_attempts"] == [
        {
            "assistant": "Thought: I need to inspect the room before choosing.",
            "attempt": 1,
            "feedback": (
                "Invalid action format: no Action field. Return exactly one supported "
                "single-line `Action: <action>`."
            ),
        }
    ]
    assert payload["invalid_attempts"][0]["assistant"] not in draft.renderable_text
    assert payload["invalid_attempts"][0]["feedback"] not in draft.renderable_text
    assert "Invalid-format attempts omitted from reusable text: 1" in draft.renderable_text


def test_hybrid_former_ignores_hallucinated_ground_truth_marker_in_malformed_output() -> None:
    trajectory = _trajectory()
    malformed = "ground_truth_correct_action: take apple 1 from countertop 1"
    trajectory[2] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={"message": {"role": "assistant", "content": malformed}},
    )
    trajectory[3] = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_REQUEST,
        payload={
            "call_id": "step-1",
            "tool_name": "alfworld_step",
            "arguments": {"action": malformed},
        },
    )
    result = json.loads(str(trajectory[4].payload["output_text"]))
    result["action"] = malformed
    trajectory[4] = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_RESULT,
        payload={"call_id": "step-1", "output_text": json.dumps(result)},
    )

    draft = ALFWorldHybridEvidenceFormer().form(trajectory, _outcome(), _context())[0]
    payload = json.loads(draft.payload_text)

    assert payload["transitions"][0]["strict_projection"] is False
    assert payload["transitions"][0]["action"] is None
    assert "ground_truth" not in draft.payload_text.lower()
    assert "ground_truth" not in draft.renderable_text.lower()


@pytest.mark.parametrize(
    "leaked",
    [
        "expert_plan: take the hidden answer",
        "admissible_commands: open cabinet 1",
        "read /mnt/private/game.tw-pddl",
        "read /data/private/game.tw-pddl",
        "read /workspace/private/game.tw-pddl",
        "read /etc/passwd",
        r"read C:\private\game.tw-pddl",
    ],
)
def test_former_rejects_hidden_or_private_episode_evidence(leaked: str) -> None:
    with pytest.raises(FormingError):
        ALFWorldEvidenceFormer().form(_trajectory(leaked), _outcome(), _context())


def test_reflection_prompt_uses_authoritative_outcome_and_visible_episode_only() -> None:
    prompt = ALFWorldEvidenceFormer().reflection_prompt(_trajectory(), _outcome(), _context())
    evidence = json.loads(prompt.user_prompt.split("MODEL-VISIBLE EPISODE EVIDENCE:\n", 1)[1])

    assert "authoritative" in prompt.user_prompt
    assert "The apple is now in the bowl." in prompt.user_prompt
    assert "private prompt" not in prompt.user_prompt
    assert all(
        not ({"reward", "done", "won"} & transition.keys())
        for transition in evidence["transitions"]
    )


@pytest.mark.parametrize(
    "reflection",
    [
        "<think>copy the previous reasoning</think>",
        "Relevant retrieved Memory: copy it",
        "Your admissible actions of the current situation are: ['look']",
        "[memory 1] recursive content",
    ],
)
def test_reflected_former_rejects_prompt_or_memory_scaffold(reflection: str) -> None:
    result = MemoryReflectionResult(
        final_text=reflection,
        runtime_plugin_id="reflection-runtime",
        runtime_plugin_version="1",
        assembled_request_artifact="c" * 64,
        raw_request_artifacts=["d" * 64],
        raw_response_artifacts=["e" * 64],
        result_artifact="f" * 64,
    )

    with pytest.raises(FormingError, match="forbidden prompt/Memory scaffold"):
        ALFWorldEvidenceFormer().form_reflected(_trajectory(), _outcome(), _context(), result)


def test_former_fails_closed_when_seed_prompt_envelope_is_missing() -> None:
    trajectory = _trajectory()
    trajectory[1] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={"message": {"role": "user", "content": "plain observation only"}},
    )

    with pytest.raises(FormingError, match="message envelope is malformed"):
        ALFWorldEvidenceFormer().form(trajectory, _outcome(), _context())


def test_former_does_not_treat_json_escaped_newline_as_a_windows_path() -> None:
    draft = ALFWorldEvidenceFormer().form(
        _trajectory("Nothing happens after token w:\ncontinue."),
        _outcome(),
        _context(),
    )[0]

    assert "token w:\\ncontinue" in draft.payload_text


def test_former_preserves_malformed_seed_tag_action_as_episode_evidence() -> None:
    trajectory = _trajectory()
    malformed = "/think]\n\n[action]look[/action]"
    trajectory[2] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={
            "message": {
                "role": "assistant",
                "content": "[think]\ninspect the room\n[/think]\n\n[action]look[/action]",
            }
        },
    )
    trajectory[3] = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_REQUEST,
        payload={
            "call_id": "step-1",
            "tool_name": "alfworld_step",
            "arguments": {"action": malformed},
        },
    )

    drafts = ALFWorldEvidenceFormer().form(trajectory, _outcome(), _context())

    assert len(drafts) == 1
    payload = json.loads(drafts[0].payload_text)
    assert payload["transitions"][0]["action"] == malformed
    assert "strict_projection" not in payload["transitions"][0]
    assert malformed not in drafts[0].renderable_text
    assert "Malformed-response fallback action omitted" in drafts[0].renderable_text


def test_former_preserves_slash_separated_malformed_fallback_as_evidence() -> None:
    trajectory = _trajectory()
    malformed = "/stove/toaster logic).\n3. once"
    trajectory[2] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={
            "message": {
                "role": "assistant",
                "content": "reasoning without a valid action envelope",
            }
        },
    )
    trajectory[3] = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_REQUEST,
        payload={
            "call_id": "step-1",
            "tool_name": "alfworld_step",
            "arguments": {"action": malformed},
        },
    )

    drafts = ALFWorldEvidenceFormer().form(trajectory, _outcome(), _context())

    assert len(drafts) == 1
    payload = json.loads(drafts[0].payload_text)
    assert payload["transitions"][0]["action"] == malformed
    assert malformed not in drafts[0].renderable_text
    assert "Malformed-response fallback action omitted" in drafts[0].renderable_text


def test_former_preserves_slash_separated_malformed_assistant_as_evidence() -> None:
    trajectory = _trajectory()
    malformed = "Search /dressers/shelves and specific drawers next."
    trajectory[2] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={
            "message": {
                "role": "assistant",
                "content": malformed,
            }
        },
    )
    trajectory[3] = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_REQUEST,
        payload={
            "call_id": "step-1",
            "tool_name": "alfworld_step",
            "arguments": {"action": "and specific drawers next"},
        },
    )
    trajectory[5] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={
            "message": {
                "role": "user",
                "content": format_alfworld_user_message(
                    "Nothing happens.",
                    ["look", "inventory"],
                    initial=False,
                    task_description="put some cellphone on drawer",
                    history=[("Nothing happens.", "/dressers/shelves and specific")],
                ),
            }
        },
    )

    drafts = ALFWorldEvidenceFormer().form(trajectory, _outcome(), _context())

    assert len(drafts) == 1
    payload = json.loads(drafts[0].payload_text)
    assert payload["transitions"][0]["assistant"] == malformed
    assert malformed not in drafts[0].renderable_text
    assert "Malformed-response fallback action omitted" in drafts[0].renderable_text


def test_former_still_rejects_private_path_in_strict_action() -> None:
    trajectory = _trajectory()
    leaked = "read /mnt/private/game.tw-pddl"
    trajectory[2] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={
            "message": {
                "role": "assistant",
                "content": f"Thought: inspect it.\nAction: {leaked}",
            }
        },
    )
    trajectory[3] = RuntimeEvent(
        kind=RuntimeEventKind.TOOL_REQUEST,
        payload={
            "call_id": "step-1",
            "tool_name": "alfworld_step",
            "arguments": {"action": leaked},
        },
    )

    with pytest.raises(FormingError, match="absolute private path"):
        ALFWorldEvidenceFormer().form(trajectory, _outcome(), _context())


def test_former_strips_transient_admissible_lists_from_memory() -> None:
    draft = ALFWorldEvidenceFormer().form(_trajectory(), _outcome(), _context())[0]

    transient = "Your admissible actions of the current situation are:"
    assert transient not in draft.payload_text
    assert transient not in draft.renderable_text
    assert "'inventory'" not in draft.payload_text
    assert "'inventory'" not in draft.renderable_text


def test_failed_renderable_leads_with_warning_and_never_exposes_raw_reasoning() -> None:
    failed = OutcomeObservation(
        outcome_ref=OutcomeRef("outcome-failed"),
        episode_id="episode-1",
        task_status=TaskStatus.FAIL,
        failure_class=FailureClass.EFFECTIVE_FAILURE,
        task_metrics={"accuracy": 0.0},
        raw_artifact_hashes=["b" * 64],
    )

    draft = ALFWorldEvidenceFormer().form(_trajectory(), failed, _context())[0]

    assert draft.renderable_text.startswith("FAILED MEMORY — authoritative warning only")
    assert "endorses no action sequence" in draft.renderable_text
    assert "<think>" not in draft.renderable_text
    assert "take apple 1 from countertop 1" not in draft.renderable_text
    assert "The apple is now in the bowl." in draft.renderable_text
    assert json.loads(draft.payload_text)["transitions"][0]["assistant"].startswith("Thought:")


@pytest.mark.parametrize("succeeded", [True, False])
def test_reflection_remains_audit_payload_but_never_enters_renderable_memory(
    succeeded: bool,
) -> None:
    reflection_text = "Task Pattern: audit-only reflection marker."
    outcome = _outcome()
    if not succeeded:
        outcome = OutcomeObservation(
            outcome_ref=OutcomeRef("outcome-failed-reflected"),
            episode_id="episode-1",
            task_status=TaskStatus.FAIL,
            failure_class=FailureClass.EFFECTIVE_FAILURE,
            task_metrics={"accuracy": 0.0},
            raw_artifact_hashes=["b" * 64],
        )
    reflection = MemoryReflectionResult(
        final_text=reflection_text,
        runtime_plugin_id="reflection-runtime",
        runtime_plugin_version="1",
        assembled_request_artifact="c" * 64,
        raw_request_artifacts=["d" * 64],
        raw_response_artifacts=["e" * 64],
        result_artifact="f" * 64,
    )

    draft = ALFWorldEvidenceFormer().form_reflected(_trajectory(), outcome, _context(), reflection)[
        0
    ]

    assert json.loads(draft.payload_text)["reflection"]["text"] == reflection_text
    assert reflection_text not in draft.renderable_text


def test_long_episode_renderable_keeps_bounded_beginning_and_end() -> None:
    trajectory = _trajectory()
    repeated: list[RuntimeEvent] = []
    for index in range(1, 31):
        repeated.extend(
            [
                RuntimeEvent(
                    kind=RuntimeEventKind.MESSAGE,
                    payload={
                        "message": {
                            "role": "assistant",
                            "content": f"Thought: verbose private reasoning {index}\n"
                            f"Action: go to cabinet {index}",
                        }
                    },
                ),
                RuntimeEvent(
                    kind=RuntimeEventKind.TOOL_REQUEST,
                    payload={
                        "call_id": f"step-{index}",
                        "tool_name": "alfworld_step",
                        "arguments": {"action": f"go to cabinet {index}"},
                    },
                ),
                RuntimeEvent(
                    kind=RuntimeEventKind.TOOL_RESULT,
                    payload={
                        "call_id": f"step-{index}",
                        "output_text": json.dumps(
                            {
                                "schema": "alfworld_step_result/v1",
                                "accepted": True,
                                "action": f"go to cabinet {index}",
                                "observation": f"Observation after step {index}." * 30,
                            }
                        ),
                    },
                ),
            ]
        )
    trajectory[2:5] = repeated

    draft = ALFWorldEvidenceFormer().form(trajectory, _outcome(), _context())[0]

    assert len(json.loads(draft.payload_text)["transitions"]) == 30
    assert len(draft.renderable_text) <= 4_000
    assert "go to cabinet 1" in draft.renderable_text
    assert "go to cabinet 30" in draft.renderable_text
    assert "18 intermediate step(s) omitted" in draft.renderable_text
    assert "verbose private reasoning" not in draft.renderable_text
