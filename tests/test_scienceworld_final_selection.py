"""Control SR selects evaluated candidates, including gate-rejected students."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

from memdist.benchmarks.scienceworld import final_selection
from memdist.config import MemoryConfig
from memdist.contracts import CaseOutcomes, RolloutBatch
from memdist.core import campaign as core_campaign
from memdist.core.campaign import OuterExecution
from memdist.core.outer_loop import CampaignStop, OuterResult, initial_state


def _batch(successes, *, task_score=0.5):
    return RolloutBatch(
        outcomes=CaseOutcomes(case_ids=("a", "b"), passed=(False, False)),
        metrics={
            "replicate_successes": successes,
            "mean_success_rate": sum(successes) / 6,
            "task_score": task_score,
        },
    )


def _stop(model="last"):
    return CampaignStop(
        outcome="HORIZON_EXHAUSTED", outers_run=1, accepted_updates=1,
        consecutive_no_improvement_outers=0, final_model_id=model,
        final_memory_entries=0,
    )


def test_control_sr_includes_rejected_candidates_and_earlier_ties(tmp_path):
    receipt = tmp_path / "final_selection.json"
    tracker = final_selection.ControlSuccessSelection(receipt, str(tmp_path / "base"), 2)
    initial = json.loads(receipt.read_text())
    assert initial["selected_model_id"] == str(tmp_path / "base")
    assert initial["control_successes"] is None
    assert initial["candidates"][0]["source"] == "base"

    tracker.observe(str(tmp_path / "base"), _batch((1, 1, 1), task_score=0.99), source="base")
    tracker.observe(str(tmp_path / "rejected-peak"), _batch((2, 2, 2), task_score=0.01), source="student")
    assert json.loads(receipt.read_text())["selected_model_id"] == str(tmp_path / "rejected-peak")
    tracker.observe(str(tmp_path / "accepted-tie"), _batch((2, 2, 2), task_score=1.0), source="student")
    tracker.observe(str(tmp_path / "last"), _batch((1, 2, 2), task_score=1.0), source="student")
    saved = json.loads(receipt.read_text())
    assert saved["selected_model_id"] == str(tmp_path / "rejected-peak")
    assert saved["control_successes"] == saved["control_episodes"] == 6
    assert saved["candidate_order"] == 1
    assert len(saved["candidates"]) == 4


def test_base_wins_tie_and_final_test_runs_once_after_selection(tmp_path, monkeypatch):
    receipt = tmp_path / "final_selection.json"
    tracker = final_selection.ControlSuccessSelection(receipt, str(tmp_path / "base"), 2)
    tracker.observe(str(tmp_path / "base"), _batch((2, 1, 1)), source="base")
    tracker.observe(str(tmp_path / "student"), _batch((2, 1, 1)), source="student")
    assert tracker.selected_model_id == str(tmp_path / "base")
    stop = _stop("last")
    outer = OuterExecution(
        discovery=(), teacher=(), acquisition=None, student=(),
        result=OuterResult(outcome="STOP_NO_STUDENT", promoted_model_id="last", memory_entries=0),
        next_state=stop,
    )
    events = []
    monkeypatch.setattr(final_selection, "run_campaign", lambda *args, **kwargs: iter((outer,)))
    monkeypatch.setattr(final_selection, "final_test", lambda adapter, *, model_id: (
        events.append(("test", model_id, json.loads(receipt.read_text())["training_final_model_id"]))
        or _batch((0, 0, 0))
    ))
    result = final_selection.execute_success_peak_campaign(
        initial_state(base_model_id=str(tmp_path / "base")), tracker=tracker,
        adapter=SimpleNamespace(), trainer=object(),
        on_outer=lambda execution: events.append(("outer", execution.result.outcome)),
        reuse_teacher_baseline=False,
        acquisition_strategy=object(), acceptance_evaluator=object(),
    )
    assert result.stop is stop
    assert events == [
        ("outer", "STOP_NO_STUDENT"),
        ("test", str(tmp_path / "base"), "last"),
    ]
    assert json.loads(receipt.read_text())["selected_model_id"] == str(tmp_path / "base")


def test_unmeasured_base_is_selected_if_no_student_is_evaluated(tmp_path, monkeypatch):
    tracker = final_selection.ControlSuccessSelection(tmp_path / "final_selection.json", "base", 2)
    stop = _stop("base")
    outer = OuterExecution(
        discovery=(), teacher=(), acquisition=None, student=(),
        result=OuterResult(outcome="STOP_NO_TEACHER", promoted_model_id="base", memory_entries=0),
        next_state=stop,
    )
    tested = []
    monkeypatch.setattr(final_selection, "run_campaign", lambda *args, **kwargs: iter((outer,)))
    monkeypatch.setattr(final_selection, "final_test", lambda adapter, *, model_id: tested.append(model_id) or _batch((0, 0, 0)))
    final_selection.execute_success_peak_campaign(
        initial_state(base_model_id="base"), tracker=tracker, adapter=SimpleNamespace(),
        trainer=object(), on_outer=lambda _: None,
        reuse_teacher_baseline=False,
        acquisition_strategy=object(), acceptance_evaluator=object(),
    )
    assert tested == [str(Path("base").resolve())]


def test_real_main_run_wires_both_selection_modes_to_one_terminal_test(tmp_path, monkeypatch):
    entry = Path(__file__).resolve().parents[1] / "python/memdist/benchmarks/scienceworld/campaign.py"
    namespace = runpy.run_path(str(entry))
    globals_ = namespace["main"].__globals__
    base = tmp_path / "base"
    accepted = tmp_path / "accepted"
    rejected = tmp_path / "higher-sr-rejected"
    runtime_path = tmp_path / "runtime.json"
    runtime_path.write_text("{}")
    config = SimpleNamespace(
        benchmark="scienceworld", resolved_sft_acquisition="awt", model=base,
        sft_max_length=4096, memory=MemoryConfig(), runtime_dir=tmp_path,
        runtime=SimpleNamespace(
            episode_batch_size=2, action_max_output_tokens=512,
            python="python", sft_python="python", policy_replica_count=1,
            replica_capacity=2, gpus=(0,), sft_learning_rate=4e-6,
            sft_master_port=29823, sft_parameter_storage_dtype="bf16",
        ),
    )
    selection = SimpleNamespace(
        train=(SimpleNamespace(case_id="train", task_name="task"),),
        control=(SimpleNamespace(case_id="a"), SimpleNamespace(case_id="b")),
        test=(SimpleNamespace(case_id="x"), SimpleNamespace(case_id="y")),
        discovery_batches=(("train",),),
    )
    monkeypatch.setattr(globals_["RunConfig"], "model_validate_json", lambda _: config)
    globals_["load_selection"] = lambda _: selection
    globals_["ShellModelPool"] = lambda *args: SimpleNamespace(ensure=lambda _: None, stop=lambda: None)
    globals_["H20TrainingBlock"] = lambda **kwargs: object()
    globals_["SequentialModelTrainer"] = lambda block: object()
    calls = []

    class Session:
        def carry_memory(self, carry):
            pass

        def execute(self, _, model_id, cases, memory_access, purpose):
            calls.append((purpose, str(model_id)))
            run = SimpleNamespace(model_id=str(model_id), purpose=purpose)
            return SimpleNamespace(
                all_runs=(run,), run=run,
                trajectories=(), memory_entries=0, metrics={},
            )

    globals_["MemRLCommandSession"] = lambda **kwargs: Session()

    def normalized(run, cases, **kwargs):
        successes = (2, 2, 2) if run.model_id == str(rejected) else (1, 1, 1)
        return RolloutBatch(
            outcomes=CaseOutcomes(case_ids=cases, passed=(False,) * len(cases)),
            metrics={"replicate_successes": successes, "task_score": 0.1},
        )

    globals_["rollout_batch"] = normalized
    stop = _stop(str(accepted))
    outer = OuterExecution(
        discovery=(), teacher=(), acquisition=None, student=(),
        result=OuterResult(
            outcome="STUDENT_ACCEPTED", promoted_model_id=str(accepted), memory_entries=0,
            control_outcomes=CaseOutcomes(case_ids=("a", "b"), passed=(True, False)),
        ),
        next_state=stop,
    )

    def fake_run_campaign(state, *, adapter, **kwargs):
        adapter.rollout(model_id=str(base), case_ids=("a", "b"), memory_access="none", purpose="teacher")
        adapter.rollout(model_id=str(rejected), case_ids=("a", "b"), memory_access="none", purpose="student")
        adapter.rollout(model_id=str(accepted), case_ids=("a", "b"), memory_access="none", purpose="student")
        yield outer

    monkeypatch.setattr(final_selection, "run_campaign", fake_run_campaign)
    monkeypatch.setattr(core_campaign, "run_campaign", fake_run_campaign)
    for mode, expected in (("valid_success_peak", rejected), ("last_accepted", accepted)):
        calls.clear()
        root = tmp_path / mode
        assert globals_["main"]([
            "--runtime-config", str(runtime_path), "--selection-plan", "unused",
            "--run-root", str(root), "--final-model-selection", mode, "--run",
        ]) == 0
        result = json.loads((root / "result.json").read_text())
        assert result["selected_model_id"] == str(expected)
        assert result["final_model_selection"] == mode
        assert result["final_model_source"] == "student"
        assert [model for purpose, model in calls if purpose == "test"] == [str(expected)]
        if mode == "valid_success_peak":
            receipt = json.loads((root / "final_selection.json").read_text())
            assert receipt["selected_model_id"] == str(expected)
            assert receipt["control_successes"] == receipt["control_episodes"] == 6
        else:
            assert result["final_selection"] is None
            assert not (root / "final_selection.json").exists()
