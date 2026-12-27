"""CPU adapter tests; scripted outcomes are not AutomationBench measurements."""

import copy
import json
from pathlib import Path

import pytest

from memdist.benchmarks.automationbench import AutomationBenchAdapter, load_split, rollout_batch, select_cases
from memdist.benchmarks.automationbench.sft_data import record_from_episode, to_sft_examples
from memdist.contracts import BenchmarkAdapter


SPLIT = Path(__file__).resolve().parents[1] / "configs/automationbench/task_split_seed42.json"
TASK = "simple.email_sf_contact_phone_update"
MEMORY = {"role": "system", "content": "Recorded injected experience only."}
TOOLS = [{"type": "function", "function": {"name": "api_fetch", "parameters": {"type": "object"}}}]
USER = {"role": "user", "content": "The string Recorded injected experience only. is user content."}
CALL = {"role": "assistant", "content": None, "tool_calls": [
    {"id": "call_1", "type": "function", "function": {"name": "api_fetch", "arguments": '{"body":null}'}}
]}


def episode():
    return {
        "task_id": TASK, "score": 0.5, "success": False,
        "injected_memory_message": MEMORY,
        "provider_exchanges": [
            {"request": {"messages": [MEMORY, USER], "tools": TOOLS},
             "response": {"choices": [{"message": CALL, "finish_reason": "tool_calls"}]}},
            {"request": {"messages": [MEMORY, USER, CALL,
                {"role": "tool", "tool_call_id": "call_1", "content": "Observed result"}], "tools": TOOLS},
             "response": {"choices": [{"message": {"role": "assistant", "content": "Done"}, "finish_reason": "stop"}]}},
        ],
    }


def record(row):
    return record_from_episode(row, train_case_ids={TASK}, source_run_id="a" * 64, source_episode_id="b" * 64)


def test_fixed_split_and_diagnostic_roles():
    split = load_split(SPLIT)
    assert tuple(map(len, (split.train, split.valid, split.test))) == (600, 100, 100)
    selection = select_cases(split, max_outers=5, train_per_outer=4, control_size=3)
    assert selection == select_cases(split, max_outers=5, train_per_outer=4, control_size=3)
    assert len(selection.discovery_batches) == 5
    assert all(set(batch) <= set(split.train) for batch in selection.discovery_batches)
    assert set(selection.control_panel) <= set(split.valid)
    assert selection.test_panel == split.test
    assert selection.discovery_batches[0] != selection.discovery_batches[1]
    with pytest.raises(IndexError):
        _ = selection.discovery_batches[5]


def test_split_rejects_overlap(tmp_path):
    document = json.loads(SPLIT.read_text())
    document["splits"]["test"][0]["task_id"] = document["splits"]["valid"][0]["task_id"]
    path = tmp_path / "split.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="overlap"):
        load_split(path)


def test_native_scores_are_ordered_without_affine_transformation():
    batch = rollout_batch([
        {"task_id": "b", "score": 1, "success": True},
        {"task_id": "a", "score": 0.25, "success": False},
    ], ("a", "b"))
    assert batch.outcomes.passed == (False, True)
    assert batch.metrics["task_scores"] == (0.25, 1)
    assert AutomationBenchAdapter.acquisition_rewards(batch) == (0.25, 1)


@pytest.mark.parametrize("change", [
    {"score": float("nan")}, {"score": 2}, {"success": True},
    {"score": True}, {"error": "provider unavailable"}, {"status": "infra_error"},
])
def test_invalid_native_result_is_not_a_task_zero(change):
    row = {"task_id": "a", "score": 0.5, "success": False, **change}
    with pytest.raises(ValueError):
        rollout_batch([row], ("a",))


def test_native_tool_sft_and_exact_memory_removal():
    row = episode()
    before = copy.deepcopy(row)
    result = record(row)
    examples = to_sft_examples([result])
    assert len(examples) == 2
    assert result.source_memory_context_removed
    assert examples[0].target == ""
    assert examples[0].target_tool_calls == tuple(CALL["tool_calls"])
    assert examples[0].context[0].content == USER["content"]
    assert examples[0].tools == tuple(TOOLS)
    assert examples[1].context[-1].tool_call_id == "call_1"
    assert examples[1].context[-1].content == "Observed result"
    assert row == before


def test_sft_uses_each_actual_context():
    row = episode()
    row["provider_exchanges"][1]["request"]["messages"][1] = {"role": "user", "content": "Later compressed context"}
    result = record(row)
    assert result.decision_contexts[0][0].content == USER["content"]
    assert result.decision_contexts[1][0].content == "Later compressed context"


def test_length_skip_preserves_valid_tool_only_decision():
    row = episode()
    row["provider_exchanges"][1]["response"]["choices"][0]["finish_reason"] = "length"
    result = record(row)
    assert result.masked_assistant_turn_indices == ()
    assert len(result.decision_contexts) == 1
    assert len(to_sft_examples([result])) == 1


def test_malformed_length_tool_call_skipped_before_interpreting_target():
    row = copy.deepcopy(episode())
    row["provider_exchanges"][1]["response"]["choices"][0] = {
        "finish_reason": "length",
        "message": {"role": "assistant", "tool_calls": ["malformed partial JSON"]},
    }
    result = record(row)
    assert len(result.decision_contexts) == 1
    assert len(to_sft_examples([result])) == 1
    assert row["provider_exchanges"][1]["response"]["choices"][0]["message"]["tool_calls"] == ["malformed partial JSON"]


def test_verified_context_budget_has_no_assistant_but_keeps_prior_targets():
    row = copy.deepcopy(episode())
    row.update(status="completed", budget_stop_reason="context_budget")
    row["provider_exchanges"].append({
        "request": {"messages": [MEMORY, USER], "tools": TOOLS},
        "response": {"error": {"message": "context overflow"}},
        "http_status": 400, "error_kind": "context_budget",
    })
    result = record(row)
    assert len(result.decision_contexts) == 2
    assert len(to_sft_examples([result])) == 2


def test_all_length_or_all_verified_context_failures_have_no_sft_record():
    row = copy.deepcopy(episode())
    for exchange in row["provider_exchanges"]:
        exchange["response"]["choices"][0] = {"finish_reason": "length"}
    assert record(row) is None
    row.update(status="completed", budget_stop_reason="context_budget")
    row["provider_exchanges"] = [{"http_status": 400, "error_kind": "context_budget"}]
    assert record(row) is None


@pytest.mark.parametrize("failure", [
    {"http_status": 500},
    {"error": "socket closed"},
    {"http_status": 400, "error_kind": "context_budget"},
])
def test_unexpected_provider_errors_still_reject_whole_record(failure):
    row = copy.deepcopy(episode())
    row["provider_exchanges"].append(failure)
    with pytest.raises(ValueError, match="unexpected transport"):
        record(row)


def test_exact_injection_and_train_membership_are_required():
    row = episode()
    row["injected_memory_message"] = {"role": "system", "content": "Different injection"}
    with pytest.raises(ValueError, match="exact injected"):
        record(row)
    row = episode()
    row["task_id"] = "valid.other"
    with pytest.raises(ValueError, match="train tasks"):
        record(row)


def test_missing_tool_id_is_rejected():
    row = copy.deepcopy(episode())
    row["provider_exchanges"][1]["request"]["messages"][-1]["tool_call_id"] = "wrong"
    with pytest.raises(ValueError, match="unresolved call"):
        record(row)


def test_unknown_policy_tool_is_not_supervised_but_later_history_is_unchanged():
    row = copy.deepcopy(episode())
    row["provider_exchanges"][0]["response"]["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "messages"
    row["provider_exchanges"][1]["request"]["messages"][2]["tool_calls"][0]["function"]["name"] = "messages"
    before = copy.deepcopy(row)
    result = record(row)
    examples = to_sft_examples([result])
    assert len(examples) == 1 and examples[0].target == "Done"
    assert examples[0].context[-2].tool_calls[0]["function"]["name"] == "messages"
    assert row == before


@pytest.mark.parametrize("malformed", [
    ["incomplete tool call"],
    [{"id": "call_2", "function": {"name": "api_fetch", "arguments": "{broken"}}],
])
def test_malformed_policy_target_does_not_discard_prior_complete_decisions(malformed):
    row = copy.deepcopy(episode())
    row["provider_exchanges"][1]["response"]["choices"][0]["message"] = {
        "role": "assistant", "content": None, "tool_calls": malformed,
    }
    result = record(row)
    assert len(to_sft_examples([result])) == 1


def test_bad_memory_evidence_still_fails_even_if_target_is_unknown():
    row = copy.deepcopy(episode())
    row["provider_exchanges"][0]["response"]["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = "messages"
    row["injected_memory_message"] = {"role": "system", "content": "Wrong recorded Memory"}
    with pytest.raises(ValueError, match="exact injected"):
        record(row)


def test_adapter_implements_shared_port():
    calls = []
    def execute(model, cases, memory, purpose):
        calls.append((model, cases, memory, purpose))
        return rollout_batch([{"task_id": cases[0], "score": 0, "success": False}], cases)
    adapter = AutomationBenchAdapter(((TASK,),), ("valid.a",), ("test.a",), execute,
                                     lambda *args: None, to_sft_examples, lambda carry: None)
    assert isinstance(adapter, BenchmarkAdapter)
    adapter.rollout(model_id="model", case_ids=[TASK], memory_access="none", purpose="discovery")
    assert calls == [("model", (TASK,), "none", "discovery")]


@pytest.mark.parametrize("teacher_has_memory", [False, True])
def test_awt_requires_real_memory_before_training_positive_teacher(teacher_has_memory):
    from memdist.core.paired_advantage import acquire_paired_advantage

    def acquire(model, cases, memory_access, attempt):
        row = copy.deepcopy(episode())
        row["score"] = 0.25 if memory_access == "none" else 0.75
        if memory_access == "none" or not teacher_has_memory:
            row["injected_memory_message"] = None
            for exchange in row["provider_exchanges"]:
                exchange["request"]["messages"] = [
                    message for message in exchange["request"]["messages"]
                    if message != MEMORY
                ]
        return rollout_batch([row], cases, trajectories=(record(row),))

    adapter = AutomationBenchAdapter(
        ((TASK,),), ("valid.a",), ("test.a",), lambda *args: None,
        acquire, to_sft_examples, lambda carry: None,
    )
    result = acquire_paired_advantage(adapter, model_id="model", data_index=0, teacher_max_attempts=1)
    assert result.receipt["positive_pairs_observed"] == 1
    assert result.receipt["excluded_without_memory"] == (0 if teacher_has_memory else 1)
    assert result.receipt["selected_trajectories"] == int(teacher_has_memory)
    assert len(result.examples) == (2 if teacher_has_memory else 0)


def test_split_reasoning_survives_tool_sft_and_example_roundtrip(tmp_path):
    row = episode()
    thought = 'Use current observations.\nLiteral <tool_call> in thought is not an action.'
    row['provider_exchanges'][0]['response']['choices'][0]['message'] = {
        **CALL, 'reasoning_content': thought}
    row['provider_exchanges'][1]['request']['messages'][2] = {
        **CALL, 'reasoning_content': thought}
    result = record(row)
    expected = '<think>\n' + thought + '\n</think>\n\n'
    assert result.decision_contexts[0][-1].content == expected
    assert result.decision_contexts[1][1].content == expected
    examples = to_sft_examples([result])
    assert examples[0].target == expected
    assert examples[0].target_tool_calls == tuple(CALL['tool_calls'])
    from memdist.sft.h20_trainer import write_training_examples
    from memdist.sft.records import FullTrajectorySFTRecord
    path = tmp_path / "sft.jsonl"
    write_training_examples(path, examples)
    rebuilt = [FullTrajectorySFTRecord.model_validate_json(line) for line in path.read_text().splitlines()]
    assert rebuilt[0].decision_contexts[0][-1].content == expected
