"""ScienceWorld quality floors only adapt native units to the existing AWT."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from memdist.benchmarks.scienceworld.acquisition import (
    acquire_scienceworld_paired_advantage,
    native_floor_to_reward,
)
from memdist.benchmarks.scienceworld.adapter import ScienceWorldAdapter
from memdist.benchmarks.scienceworld.sft_data import scienceworld_to_sft_examples
from memdist.contracts import CaseOutcomes, RolloutBatch
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord


def fixture(student=20, teachers=(30, 80), *, first_unusable=False):
    calls = []

    def execute(model, cases, access, attempt):
        del model
        calls.append((access, attempt))
        score = student if access == "none" else teachers[min(attempt, len(teachers) - 1)]
        records = ()
        if access != "none":
            records = (FullTrajectorySFTRecord(
                record_id="1" * 64, source_run_id="2" * 64, source_episode_id="3" * 64,
                suite_id="scienceworld-text", task_family="fixture", case_id=cases[0],
                source_epoch_index=0, outcome="pass" if score == 100 else "fail",
                source_memory_context_removed=not (first_unusable and attempt == 0),
                source_raw_response_sha256=("4" * 64,), native_messages=True,
                decision_contexts=((
                    ChatMessage(role="user", content="Current observation"),
                    ChatMessage(role="assistant", content=f"Action: step-{attempt}"),
                ),),
                decision_tools=((),),
            ),)
        return RolloutBatch(
            outcomes=CaseOutcomes(case_ids=cases, passed=(score == 100,)),
            metrics={"normalized_task_scores": (score / 100,)}, trajectories=records)

    adapter = ScienceWorldAdapter(
        discovery_batches=(("sciworld_1",),), control_panel=("sciworld_2",),
        test_panel=("sciworld_3",), execute=lambda *_args: None,
        execute_acquisition=execute, convert_to_sft=scienceworld_to_sft_examples,
        apply_memory_carry=lambda _carry: None)
    return adapter, calls


def test_floor_uses_native_over_100_not_gate_affine():
    assert native_floor_to_reward(None) is None
    assert native_floor_to_reward(0) == 0
    assert native_floor_to_reward(75) == 0.75
    assert native_floor_to_reward(100) == 1


@pytest.mark.parametrize("value", [-1, 101, float("nan"), float("inf"), True, "75"])
def test_invalid_floor_rejected(value):
    with pytest.raises(ValueError, match="native-score floor"):
        native_floor_to_reward(value)


def test_default_still_stops_at_first_usable_positive():
    adapter, calls = fixture()
    result = acquire_scienceworld_paired_advantage(adapter, model_id="base", data_index=0)
    assert calls == [("none", 0), ("read_only", 0)]
    assert result.receipt["minimum_teacher_reward"] is None
    assert result.examples[0].target == "Action: step-0"


def test_below_floor_positive_continues_and_floor_is_inclusive():
    adapter, calls = fixture(teachers=(30, 75))
    result = acquire_scienceworld_paired_advantage(
        adapter, model_id="base", data_index=0, minimum_teacher_native_score=75)
    assert calls == [("none", 0), ("read_only", 0), ("read_only", 1)]
    assert result.receipt["minimum_teacher_reward"] == 0.75
    assert result.receipt["positive_below_minimum_teacher_reward"] == 1
    assert result.examples[0].target == "Action: step-1"


def test_floor_does_not_replace_strict_advantage():
    adapter, calls = fixture(student=75, teachers=(75, 100))
    result = acquire_scienceworld_paired_advantage(
        adapter, model_id="base", data_index=0, minimum_teacher_native_score=75)
    assert len(calls) == 3
    assert result.examples[0].target == "Action: step-1"


def test_floor_still_requires_usable_memory_removed_decisions():
    adapter, calls = fixture(teachers=(100, 100), first_unusable=True)
    result = acquire_scienceworld_paired_advantage(
        adapter, model_id="base", data_index=0, minimum_teacher_native_score=100)
    assert len(calls) == 3
    assert result.examples[0].target == "Action: step-1"


def test_perfect_student_does_not_trigger_teacher_rollouts():
    adapter, calls = fixture(student=100)
    result = acquire_scienceworld_paired_advantage(
        adapter, model_id="base", data_index=0, minimum_teacher_native_score=100)
    assert calls == [("none", 0)]
    assert not result.examples
    assert result.receipt["teacher_skipped_student_at_reward_ceiling_cases"] == 1


@pytest.mark.parametrize("presentation", ["full", "compact"])
@pytest.mark.parametrize("native_floor", [None, 75, 100])
def test_cli_plan_records_units_without_starting_a_run(
    tmp_path, monkeypatch, capsys, native_floor, presentation
):
    path = Path(__file__).parents[1] / "python/memdist/benchmarks/scienceworld/campaign.py"
    spec = importlib.util.spec_from_file_location("scienceworld_floor_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config_path = tmp_path / "runtime.json"
    config_path.write_text("{}")
    monkeypatch.setattr(module.RunConfig, "model_validate_json", lambda _value: SimpleNamespace(
        benchmark="scienceworld", resolved_sft_acquisition="awt", model=Path("/base"),
        sft_max_length=4096,
        runtime=SimpleNamespace(episode_batch_size=64, action_max_output_tokens=512)))
    monkeypatch.setattr(module, "load_selection", lambda _path: SimpleNamespace(
        train=range(1931), control=range(128), test=range(200),
        discovery_batches=(("sciworld_1",),)))
    run_root = tmp_path / "never-started"
    argv = ["--runtime-config", str(config_path), "--selection-plan", "unused",
            "--run-root", str(run_root), "--memory-presentation", presentation]
    if native_floor is not None:
        argv.extend(["--awt-min-teacher-native-score", str(native_floor)])
    assert module.main(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["awt_min_teacher_native_score"] == native_floor
    assert plan["student_reward_ceiling"] == 1.0
    assert plan["awt_min_teacher_reward"] == native_floor_to_reward(native_floor)
    assert plan["memory_presentation"] == presentation
    assert plan["action_max_output_tokens"] == 512
    assert not run_root.exists()
