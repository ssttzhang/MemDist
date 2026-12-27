"""Whole-episode WebShop Memory tests."""

from __future__ import annotations

import json

import pytest

from memrl.contracts.memory import MemoryReflectionResult, PipelineContext
from memrl.contracts.runtime import RuntimeEvent, RuntimeEventKind
from memrl.domain.outcome import FailureClass, OutcomeObservation, OutcomeRef, TaskStatus
from memrl.memory.errors import FormingError
from memrl.memory.webshop_former import WebShopEvidenceFormer
from memrl.tasks.webshop import retrieval_query


def _trajectory(*, finish_reason: str = "success") -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    for index, (action, observation, reward, done) in enumerate(
        [
            ("search[red mug]", "Results [SEP] item 1", 0.0, False),
            ("click[item 1]", "Your score: 1.0", 1.0, True),
        ],
        start=1,
    ):
        events.extend(
            [
                RuntimeEvent(
                    kind=RuntimeEventKind.MESSAGE,
                    payload={
                        "message": {
                            "role": "assistant",
                            "content": f"Thought: step {index}\nAction: {action}",
                        }
                    },
                ),
                RuntimeEvent(
                    kind=RuntimeEventKind.TOOL_REQUEST,
                    payload={
                        "call_id": f"step-{index}",
                        "tool_name": "webshop_step",
                        "arguments": {"action": action},
                    },
                ),
                RuntimeEvent(
                    kind=RuntimeEventKind.TOOL_RESULT,
                    payload={
                        "call_id": f"step-{index}",
                        "output_text": json.dumps(
                            {
                                "schema": "webshop_step_result/v1",
                                "observation": observation,
                                "reward": reward,
                                "task_score": reward,
                                "done": done,
                                "success": done and reward == 1.0,
                            }
                        ),
                    },
                ),
            ]
        )
    events.append(
        RuntimeEvent(
            kind=RuntimeEventKind.FINISHED,
            payload={
                "result": {
                    "episode_id": "episode-1",
                    "final_text": "done",
                    "num_turns": 2,
                    "finish_reason": finish_reason,
                }
            },
        )
    )
    return events


def _long_success_trajectory() -> list[RuntimeEvent]:
    events: list[RuntimeEvent] = []
    actions = [
        "search[men long sleeve machine wash big game field camo medium under 50]",
        "click[next >]",
        "click[next >]",
        "click[back to search]",
        "search[men long sleeve big game field camo medium under 50]",
        "click[next >]",
        "click[next >]",
        "click[back to search]",
        "search[machine wash men long sleeve big game field camo medium]",
        "click[next >]",
        "click[next >]",
        "click[next >]",
        "click[back to search]",
        "search[men t-shirt long sleeve big game field camo]",
        "click[next >]",
        "click[next >]",
        "click[back to search]",
        "search[men long sleeve field camo medium]",
        "click[next >]",
        "click[next >]",
        "click[back to search]",
        "search[mens long sleeve t-shirt]",
        "search[mens long sleeve t-shirt big game field camo]",
        "search[mens long sleeve t-shirt camo field]",
        "search[mens long sleeve t-shirt big game camo]",
        "click[b00o30jldk]",
        "click[big game field camo]",
        "click[medium]",
        "click[buy now]",
    ]
    for index, action in enumerate(actions, start=1):
        done = index == len(actions)
        if action.startswith("search["):
            observation = "Page 1 results [SEP] B00O30JLDK [SEP] Target shirt [SEP] $40.50"
        elif action == "click[next >]":
            observation = "Page 4 results without progress"
        elif action == "click[back to search]":
            observation = "WebShop Search"
        elif action == "click[b00o30jldk]":
            observation = (
                "color [SEP] big game field camo [SEP] size [SEP] medium [SEP] "
                "Target shirt [SEP] Price: $40.50 [SEP] Buy Now"
            )
        elif done:
            observation = "Your score: 1.0"
        else:
            observation = "Product option selected"
        events.extend(
            [
                RuntimeEvent(
                    kind=RuntimeEventKind.MESSAGE,
                    payload={
                        "message": {
                            "role": "assistant",
                            "content": f"Thought: step {index}\nAction: {action}",
                        }
                    },
                ),
                RuntimeEvent(
                    kind=RuntimeEventKind.TOOL_REQUEST,
                    payload={
                        "call_id": f"long-step-{index}",
                        "tool_name": "webshop_step",
                        "arguments": {"action": action},
                    },
                ),
                RuntimeEvent(
                    kind=RuntimeEventKind.TOOL_RESULT,
                    payload={
                        "call_id": f"long-step-{index}",
                        "output_text": json.dumps(
                            {
                                "schema": "webshop_step_result/v1",
                                "observation": observation,
                                "reward": 1.0 if done else 0.0,
                                "task_score": 1.0 if done else 0.0,
                                "done": done,
                                "success": done,
                            }
                        ),
                    },
                ),
            ]
        )
    events.append(
        RuntimeEvent(
            kind=RuntimeEventKind.FINISHED,
            payload={
                "result": {
                    "episode_id": "episode-1",
                    "final_text": "done",
                    "num_turns": len(actions),
                    "finish_reason": "success",
                }
            },
        )
    )
    return events


def _context() -> PipelineContext:
    observation = "WebShop [SEP] Instruction: [SEP] Find a red mug [SEP] Search"
    return PipelineContext(
        run_id="run-1",
        episode_id="episode-1",
        namespace="webshop:train",
        query_text=retrieval_query("Find a red mug", observation),
    )


def _outcome(success: bool = True) -> OutcomeObservation:
    return OutcomeObservation(
        outcome_ref=OutcomeRef("outcome-1"),
        episode_id="episode-1",
        task_status=TaskStatus.PASS if success else TaskStatus.FAIL,
        failure_class=FailureClass.SUCCESS if success else FailureClass.EFFECTIVE_FAILURE,
        task_metrics={"success": 1.0 if success else 0.0, "task_score": 1.0 if success else 0.7},
        raw_artifact_hashes=["a" * 64],
    )


def _reflection(text: str) -> MemoryReflectionResult:
    return MemoryReflectionResult(
        final_text=text,
        runtime_plugin_id="webshop-react-agent-runtime-v1",
        runtime_plugin_version="0.1.0",
        assembled_request_artifact="a" * 64,
        raw_request_artifacts=["b" * 64],
        raw_response_artifacts=["c" * 64],
        result_artifact="d" * 64,
    )


def test_former_keeps_complete_query_and_whole_grounded_episode() -> None:
    draft = WebShopEvidenceFormer().form(_trajectory(), _outcome(), _context())[0]
    payload = json.loads(draft.payload_text)
    assert draft.searchable_text == _context().query_text
    assert payload["query"]["goal"] == "Find a red mug"
    assert payload["query"]["visible_observation"].startswith("WebShop [SEP] Instruction")
    assert [item["action"] for item in payload["transitions"]] == [
        "search[red mug]",
        "click[item 1]",
    ]
    assert payload["transitions"][-1]["reward"] == 1.0
    assert payload["success"] is True
    assert "SUCCESSFUL WEBSHOP MEMORY" in draft.renderable_text
    assert "Action:" not in draft.renderable_text
    assert "Thought:" not in draft.renderable_text
    assert "Step 1 chose `search[red mug]`" in draft.renderable_text
    assert len(draft.renderable_text) <= 4_000


def test_long_success_memory_keeps_terminal_product_option_and_purchase_steps() -> None:
    draft = WebShopEvidenceFormer().form(_long_success_trajectory(), _outcome(), _context())[0]
    payload = json.loads(draft.payload_text)
    assert len(payload["transitions"]) == 29
    assert "Earliest sufficient search (step 1)" in draft.renderable_text
    assert "Immediate search (step 25)" in draft.renderable_text
    assert "7 alternative search(es)" in draft.renderable_text
    assert "11 next-page action(s)" in draft.renderable_text
    assert "5 return-to-search action(s)" in draft.renderable_text
    assert "maximum page 4" in draft.renderable_text
    assert "click[b00o30jldk]" in draft.renderable_text
    assert "click[big game field camo]" in draft.renderable_text
    assert "click[medium]" in draft.renderable_text
    assert "Step 29 chose `click[buy now]`; purchase succeeded" in draft.renderable_text
    assert "click[next >]`" not in draft.renderable_text
    assert "click[back to search]`" not in draft.renderable_text
    assert len(draft.renderable_text) <= 4_000


def test_failed_former_treats_partial_score_only_as_diagnostic() -> None:
    draft = WebShopEvidenceFormer().form(
        _trajectory(finish_reason="done"), _outcome(False), _context()
    )[0]
    payload = json.loads(draft.payload_text)
    assert payload["task_score"] == 0.7
    assert payload["success"] is False
    assert payload["termination_reason"] == "done"
    assert "observed episode facts only" in draft.renderable_text
    assert "endorses no action sequence or causal diagnosis" in draft.renderable_text
    assert "Historical search (step 1): `red mug`" in draft.renderable_text
    assert "Episode reflection" not in draft.renderable_text
    assert "Do not repeat a rejected product or an equivalent query" not in draft.renderable_text


def test_failed_former_excludes_model_reflection_and_keeps_observed_facts() -> None:
    former = WebShopEvidenceFormer()
    prompt = former.reflection_prompt(
        _trajectory(finish_reason="max_steps"), _outcome(False), _context()
    )
    assert "Failure Cause" in prompt.user_prompt
    draft = former.form_reflected(
        _trajectory(finish_reason="max_steps"),
        _outcome(False),
        _context(),
        _reflection(
            "Failure Cause:\nThe search was too broad.\n"
            "Thought: retry broadly\nAction: choose an exact-attribute operation\n"
            "Next Attempt:\nInclude color and size immediately."
        ),
    )[0]
    assert "The search was too broad" not in draft.renderable_text
    assert "Historical search (step 1): `red mug`" in draft.renderable_text
    assert "Historical selected click (step 2): `item 1`" in draft.renderable_text
    assert "Thought:" not in draft.renderable_text
    assert "Action:" not in draft.renderable_text
    assert "Episode reflection" not in draft.renderable_text


def test_invalid_action_format_skips_reflection_call() -> None:
    with pytest.raises(FormingError, match="do not form Memory"):
        WebShopEvidenceFormer().reflection_prompt(
            _trajectory(finish_reason="invalid_action_format"),
            _outcome(False),
            _context(),
        )


def test_invalid_action_format_creates_no_memory() -> None:
    assert (
        WebShopEvidenceFormer().form(
            _trajectory(finish_reason="invalid_action_format"),
            _outcome(False),
            _context(),
        )
        == []
    )


def test_former_does_not_render_non_strict_assistant_projection() -> None:
    trajectory = _trajectory()
    trajectory[0] = RuntimeEvent(
        kind=RuntimeEventKind.MESSAGE,
        payload={
            "message": {
                "role": "assistant",
                "content": "<think>search</think><action>search[red mug]</action>",
            }
        },
    )
    draft = WebShopEvidenceFormer().form(trajectory, _outcome(), _context())[0]
    payload = json.loads(draft.payload_text)
    assert payload["transitions"][0]["strict_projection"] is False
    assert "Malformed-response action omitted" in draft.renderable_text
