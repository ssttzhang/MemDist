"""AutomationBench config and generated service commands; no processes launched."""

from pathlib import Path
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from memdist.config import load_config
from memdist.runtime.pool import service_commands
from memdist.runtime.registry import prepare_runtime, resource_registry


def configuration(tmp_path, benchmark="automationbench", **settings):
    document = {
        "benchmark": benchmark,
        "model": str(tmp_path / "Qwen3.5-9B"),
        "embedding_model": str(tmp_path / "embedding"),
        "data_root": str(tmp_path / "native-source"),
        "output_dir": str(tmp_path / "run"),
        "runtime": {"gpus": [0], "episode_batch_size": 1},
    }
    if benchmark == "automationbench":
        document["automationbench"] = {
            "split_manifest": str(tmp_path / "task_split_seed42.json"),
            "chat_template": str(tmp_path / "private/chat_template.jinja"),
            "worker_command": ["/native/python3.13", "/source/native_worker.py"],
            "train_per_outer": 2, "control_size": 2, "max_outers": 1,
            **settings,
        }
    path = tmp_path / f"{benchmark}.yaml"
    path.write_text(yaml.safe_dump(document))
    return load_config(path)


def test_native_config_loads_and_reports_actual_method(tmp_path):
    config = configuration(tmp_path)
    assert config.sft_max_length == 65536
    assert config.resolved_sft_acquisition == "awt"
    assert config.memory.max_count == 3
    assert config.memory.min_similarity is None
    summary = config.method_summary()
    assert summary["benchmark"] == "automationbench"
    assert summary["acceptance"] == "paired_mean_task_score"
    assert summary["outers"] == 1
    assert summary["recipe_status"] == "experimental_native_integration"
    assert summary["automationbench"]["worker_command"] == ["/native/python3.13", "/source/native_worker.py"]
    assert summary["automationbench"]["context_length"] == 65536
    assert summary["automationbench"]["control_size"] == 2
    assert summary["acceptance_headroom"]["metric"] == "native_partial_credit"


@pytest.mark.parametrize("policy", ["none", "api_search_compact", "api_search_dedup"])
def test_context_policy_is_explicit_and_preserved(tmp_path, policy):
    config = configuration(tmp_path, context_management=policy)
    assert config.automationbench.context_management == policy


@pytest.mark.parametrize("limit", [1, 3])
def test_no_tool_turn_limit_is_explicit_and_reported(tmp_path, limit):
    config = configuration(tmp_path, no_tool_turn_limit=limit)
    assert config.automationbench.no_tool_turn_limit == limit
    assert config.method_summary()["automationbench"]["no_tool_turn_limit"] == limit


def test_legacy_configs_keep_three_no_tool_turns(tmp_path):
    assert configuration(tmp_path).automationbench.no_tool_turn_limit == 3


def test_unsupported_no_tool_turn_limit_rejected(tmp_path):
    with pytest.raises(ValueError):
        configuration(tmp_path, no_tool_turn_limit=2)


def test_native_paths_expand_against_callers_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTOMATIONBENCH_TEST_TEMPLATE", "private/template.jinja")
    config = configuration(tmp_path, split_manifest="manifest.json", chat_template="$AUTOMATIONBENCH_TEST_TEMPLATE")
    assert config.automationbench.split_manifest == tmp_path / "manifest.json"
    assert config.automationbench.chat_template == tmp_path / "private/template.jinja"


def test_native_pool_and_registry_agree_on_context_and_private_template(tmp_path):
    config = configuration(tmp_path, max_output_tokens=2048)
    prepare_runtime(config)
    services = service_commands(config, config.model)
    command = services[0]["command"]
    assert command[command.index("--context-length") + 1] == "65536"
    assert command[command.index("--chat-template") + 1] == str(config.automationbench.chat_template)
    assert command[command.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert "--chat-template" not in services[-1]["command"]
    registry = resource_registry(config)
    deployment = registry["deployments"]["policy_gpu_0_v1"]
    assert deployment["context_length"] == 65536
    assert deployment["default_max_tokens"] == 2048
    assert deployment["tool_call_parser"] == "qwen3_coder"


@pytest.mark.parametrize("benchmark,context,sft_length,parser", [
    ("alfworld", 32768, 4096, False),
])
def test_existing_benchmarks_keep_runtime_settings(tmp_path, benchmark, context, sft_length, parser):
    config = configuration(tmp_path, benchmark)
    assert config.automationbench is None
    assert config.sft_max_length == sft_length
    assert config.resolved_sft_acquisition == "awt"
    assert config.method_summary()["acceptance"] == "paired_binary_success_headroom"
    prepare_runtime(config)
    command = service_commands(config, config.model)[0]["command"]
    assert command[command.index("--context-length") + 1] == str(context)
    assert "--chat-template" not in command
    assert ("--tool-call-parser" in command) is parser
    assert resource_registry(config)["deployments"]["policy_gpu_0_v1"]["context_length"] == context


@pytest.mark.parametrize("seeds", [(1, 1, 2), (-1, 2, 3)])
def test_invalid_evaluation_seeds_rejected(tmp_path, seeds):
    with pytest.raises(ValueError, match="three distinct non-negative"):
        configuration(tmp_path, evaluation_seeds=seeds)


@pytest.mark.parametrize("floor", [None, 0.0, 0.75, 1.0])
def test_awt_teacher_floor_is_optional_and_reported(tmp_path, floor):
    settings = {} if floor is None else {"awt_min_teacher_score": floor}
    config = configuration(tmp_path, **settings)
    assert config.automationbench.awt_min_teacher_score == floor
    summary = config.method_summary()
    assert summary["automationbench"]["awt_min_teacher_score"] == floor
    assert summary["acquisition"]["minimum_teacher_reward"] == floor


@pytest.mark.parametrize("floor", [-0.01, 1.01, float("nan"), float("inf")])
def test_awt_teacher_floor_rejects_invalid_values(tmp_path, floor):
    with pytest.raises(ValueError):
        configuration(tmp_path, awt_min_teacher_score=floor)


@pytest.mark.parametrize("floor", [None, 0.75, 1.0])
def test_campaign_passes_teacher_floor_to_existing_acquisition(tmp_path, monkeypatch, floor):
    from memdist.benchmarks.automationbench import campaign

    config = configuration(tmp_path, awt_min_teacher_score=floor, terminal_test=False)
    selection = SimpleNamespace(discovery_batches=(("train.a",),),
                                control_panel=("valid.a",), test_panel=("test.a",),
                                train_case_ids=("train.a",))
    monkeypatch.setattr(campaign, "load_split", MagicMock())
    monkeypatch.setattr(campaign, "select_cases", lambda *args, **kwargs: selection)
    monkeypatch.setattr(campaign, "prepare_runtime", lambda config: tmp_path / "runtime.json")
    monkeypatch.setattr(campaign, "prepare_recovery", lambda *args: None)
    for name in ("ShellModelPool", "AutomationBenchSession", "H20TrainingBlock",
                 "SequentialModelTrainer", "AutomationBenchAdapter"):
        monkeypatch.setattr(campaign, name, MagicMock())
    acquire = MagicMock()
    monkeypatch.setattr(campaign, "acquire_paired_advantage", acquire)

    def run_campaign(state, **kwargs):
        kwargs["acquisition_strategy"]("adapter", model_id="parent", data_index=0)
        return iter(())

    monkeypatch.setattr(campaign, "run_campaign", run_campaign)
    monkeypatch.setenv("MEMDIST_RUNTIME_CONFIG", "previous")
    monkeypatch.setenv("MEMDIST_RUNTIME_PYTHON", "previous")
    assert campaign.run(config)["status"] == "complete"
    acquire.assert_called_once_with("adapter", model_id="parent", data_index=0,
                                    student_reward_ceiling=1.0,
                                    minimum_teacher_reward=floor, teacher_max_attempts=10)
    assert config.method_summary()["acquisition"]["student_reward_ceiling"] == 1.0


@pytest.mark.parametrize("outers, accepted_updates", [(4, 2), (2, 0), (1, 0)])
def test_campaign_tests_last_accepted_once_and_preserves_it(
    tmp_path, monkeypatch, outers, accepted_updates
):
    from memdist.benchmarks.automationbench import campaign
    from memdist.contracts import CaseOutcomes, RolloutBatch
    from memdist.core import campaign as core
    from memdist.core.outer_loop import OuterResult, advance

    config = configuration(tmp_path, max_outers=outers, terminal_test=True)
    assert config.final_model_selection == "last_accepted"
    panel = ("test.a", "test.b")
    control_outcomes = CaseOutcomes(case_ids=("valid.a", "valid.b"), passed=(True, False))
    selection = SimpleNamespace(
        discovery_batches=(("train.a",),), control_panel=control_outcomes.case_ids,
        test_panel=panel, train_case_ids=("train.a",),
    )
    monkeypatch.setattr(campaign, "load_split", MagicMock())
    monkeypatch.setattr(campaign, "select_cases", lambda *args, **kwargs: selection)
    monkeypatch.setattr(campaign, "prepare_runtime", lambda config: tmp_path / "runtime.json")
    monkeypatch.setattr(campaign, "prepare_recovery", lambda *args: None)
    monkeypatch.setattr(campaign, "ShellModelPool", MagicMock())
    monkeypatch.setenv("MEMDIST_RUNTIME_CONFIG", "previous")
    monkeypatch.setenv("MEMDIST_RUNTIME_PYTHON", "previous")

    native = MagicMock()
    native.execute.return_value = RolloutBatch(
        outcomes=CaseOutcomes(case_ids=panel, passed=(True, False)),
        metrics={"validation_replicates": 3, "replicate_successes": (1, 0, 2)},
    )
    monkeypatch.setattr(campaign, "AutomationBenchSession", lambda *args: native)
    checkpoints = []

    class TrainingBlock:
        def __init__(self, *, root, **kwargs):
            self.root = root
            self._training_state = None

        def __call__(self, model_id, examples, completed_epoch, target_epoch):
            assert model_id == str(config.model) or Path(model_id).is_dir()
            block = self.root / f"block-{len(checkpoints) + 1:02d}-epoch-{target_epoch:02d}"
            checkpoint = block / "training/checkpoint-final"
            checkpoint.mkdir(parents=True)
            checkpoint.with_name("checkpoint-sglang").mkdir()
            self._training_state = block / "training-state"
            self._training_state.mkdir()
            (self._training_state / "training-state-receipt.json").write_text("{}")
            checkpoints.append(checkpoint)
            return str(checkpoint)

    monkeypatch.setattr(campaign, "H20TrainingBlock", TrainingBlock)

    def run_outer(state, *, adapter, trainer, **kwargs):
        accepted = state.outer_iteration < accepted_updates
        model_id = state.model_id
        if accepted_updates and state.outer_iteration < 3:
            epochs = ((5,), (5, 7), (5, 7, 9, 11))[state.outer_iteration]
            for checkpoint in trainer.train(
                base_model_id=state.model_id, examples=(), checkpoint_epochs=epochs,
            ):
                assert Path(checkpoint.model_id).is_dir()
            if accepted:
                model_id = checkpoint.model_id
        result = OuterResult(
            outcome="STUDENT_ACCEPTED" if accepted else "STOP_NO_STUDENT",
            promoted_model_id=model_id, memory_entries=0,
            control_outcomes=control_outcomes if accepted else None,
        )
        return core.OuterExecution(
            discovery=(), teacher=(), acquisition=None, student=(), result=result,
            next_state=advance(state, result, prune_fraction=adapter.memory_prune_fraction),
        )

    monkeypatch.setattr(core, "run_outer", run_outer)
    result = campaign.run(config)

    assert result["stop"]["accepted_updates"] == accepted_updates
    model_id = str(checkpoints[2]) if accepted_updates else str(config.model)
    assert result["stop"]["final_model_id"] == model_id
    if outers > 1:
        native.execute.assert_called_once_with(model_id, panel, "none", "test")
        assert result["final_test"]["metrics"]["replicate_successes"] == (1, 0, 2)
    else:
        native.execute.assert_not_called()
        assert result["final_test"] is None
    if accepted_updates:
        assert [path for path in checkpoints if path.is_dir()] == [
            checkpoints[2], checkpoints[-1],
        ]
        assert all(path.with_name("checkpoint-sglang").exists() == path.exists()
                   for path in checkpoints)
        report = json.loads((config.output_dir / "retention.json").read_text())
        assert set(report["protected_model_ids"]) == {model_id, str(checkpoints[-1])}


@pytest.mark.parametrize("terminal_test", [False, True])
@pytest.mark.parametrize("base_wins", [False, True])
def test_campaign_valid_peak_tracks_all_candidates_and_tests_once(
    tmp_path, monkeypatch, terminal_test, base_wins
):
    from memdist.benchmarks.automationbench import campaign
    from memdist.contracts import CaseOutcomes, RolloutBatch
    from memdist.core.campaign import OuterExecution
    from memdist.core.outer_loop import CampaignStop, OuterResult

    config = configuration(tmp_path, terminal_test=terminal_test)
    config = config.model_copy(update={"final_model_selection": "valid_peak"})
    panel = ("valid.a", "valid.b")
    selection = SimpleNamespace(discovery_batches=(("train.a",),),
        control_panel=panel, test_panel=("test.a",), train_case_ids=("train.a",))
    monkeypatch.setattr(campaign, "load_split", MagicMock())
    monkeypatch.setattr(campaign, "select_cases", lambda *a, **k: selection)
    monkeypatch.setattr(campaign, "prepare_runtime", lambda c: tmp_path / "runtime.json")
    monkeypatch.setattr(campaign, "prepare_recovery", lambda *a: None)
    for name in ("ShellModelPool", "H20TrainingBlock", "SequentialModelTrainer"):
        monkeypatch.setattr(campaign, name, MagicMock())
    monkeypatch.setattr(campaign, "H20TrainingBlock", lambda **kwargs: SimpleNamespace(_training_state=None))

    def batch(counts, score):
        return RolloutBatch(outcomes=CaseOutcomes(case_ids=panel, passed=(False, False)),
            metrics={"replicate_successes": counts, "validation_replicates": 3,
                     "task_score": score})

    models = {name: str(tmp_path / name) for name in ("peak", "tie", "last")}
    base = str(config.model)
    batches = {base: batch((2, 2, 2) if base_wins else (0, 0, 0), 0.9),
               models["peak"]: batch((2, 2, 2), 0.1),
               models["tie"]: batch((2, 2, 2), 0.95),
               models["last"]: batch((1, 1, 1), 0.99)}
    native = MagicMock()
    native.execute.side_effect = lambda model_id, *a: batches[model_id]
    monkeypatch.setattr(campaign, "AutomationBenchSession", lambda *a: native)
    monkeypatch.setattr(campaign, "outer_summary", lambda e: {"outer": 1})
    stopped = CampaignStop(outcome="HORIZON_EXHAUSTED", outers_run=1,
        accepted_updates=0, consecutive_no_improvement_outers=1,
        final_model_id=models["last"], final_memory_entries=0)

    def run_campaign(state, **kwargs):
        adapter = kwargs["adapter"]
        assert kwargs["acceptance_evaluator"] is campaign.paired_task_score_acceptance
        adapter.rollout(model_id=base, case_ids=panel, memory_access="none", purpose="teacher")
        # Even the gate-rejected first candidate must be eligible for selection.
        for name in ("peak", "tie", "last"):
            adapter.rollout(model_id=models[name], case_ids=panel,
                            memory_access="none", purpose="student")
        yield OuterExecution(discovery=(), teacher=(), acquisition=None, student=(),
            result=OuterResult(outcome="STOP_NO_STUDENT", promoted_model_id=models["last"],
                               memory_entries=0), next_state=stopped)

    monkeypatch.setattr(campaign, "run_campaign", run_campaign)
    tested = []

    def test_selected(adapter, *, model_id):
        saved = json.loads((config.output_dir / "selection.json").read_text())
        assert saved["training_final_model_id"] == models["last"]
        assert saved["selected_model_id"] == model_id
        tested.append(model_id)
        return None

    monkeypatch.setattr(campaign, "final_test", test_selected)
    result = campaign.run(config)
    expected = base if base_wins else models["peak"]
    assert tested == ([expected] if terminal_test else [])
    report = result["selection"]
    assert report["selected_model_id"] == expected
    assert report["selection_metric"] == "control_sr"
    assert report["latest_model_id"] == models["last"]
    assert set(report["protected_model_ids"]) == {expected, models["last"]}
    assert len(report["candidates"]) == 4


def test_valid_peak_rejects_incomplete_validation(tmp_path):
    from memdist.benchmarks.automationbench.campaign import _selection_executor
    from memdist.benchmarks.scienceworld.final_selection import ControlSuccessSelection
    from memdist.contracts import CaseOutcomes, RolloutBatch

    tracker = ControlSuccessSelection(tmp_path / "selection.json", "base", 1)
    incomplete = RolloutBatch(outcomes=CaseOutcomes(case_ids=("v",), passed=(False,)),
        metrics={"replicate_successes": (1, 1, 1), "validation_replicates": 2})
    measured = _selection_executor(lambda *args: incomplete, tracker, ("v",), MagicMock())
    with pytest.raises(ValueError, match="complete three-seed Valid"):
        measured("student", ("v",), "none", "student")


@pytest.mark.parametrize("attempts", [1, 5, 10])
def test_awt_attempt_budget_is_benchmark_local_and_reported(tmp_path, attempts):
    config = configuration(tmp_path, awt_teacher_max_attempts=attempts)
    assert config.automationbench.awt_teacher_max_attempts == attempts
    assert config.method_summary()["acquisition"]["teacher_max_attempts_per_case"] == attempts


@pytest.mark.parametrize("attempts", [0, 11])
def test_awt_attempt_budget_rejects_out_of_core_range(tmp_path, attempts):
    with pytest.raises(ValueError):
        configuration(tmp_path, awt_teacher_max_attempts=attempts)


@pytest.mark.parametrize("size,prefix_cap,offload", [
    ("9b", "2048", None), ("27b", "2048", "1"), ("35b-a3b", "512", "100000"),
])
def test_formal_profile_runtime_options_reach_plan_check_and_trainer(
    tmp_path, monkeypatch, capsys, size, prefix_cap, offload,
):
    from memdist import cli
    from memdist.runtime.automationbench import SFT_OPTION_NAMES
    from memdist.runtime.train import training_environment

    service_names = [
        "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM",
        "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT",
    ]
    for name in (*SFT_OPTION_NAMES, *service_names):
        monkeypatch.delenv(name, raising=False)
    for name in (
        "MEMDIST_ROOT", "MEMDIST_PYTHON", "MEMDIST_SFT_PYTHON",
        "AUTOMATIONBENCH_SOURCE", "AUTOMATIONBENCH_PYTHON", "AUTOMATIONBENCH_MODEL_VIEW",
        "AUTOMATIONBENCH_RUN_ROOT", "MEMDIST_EMBEDDING_MODEL",
    ):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("MEMDIST_SFT_PREFIX_REUSE", "0")
    path = Path(f"configs/automationbench/qwen35-{size}.yaml")
    assert cli.main(["plan", "--config", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["automationbench"]["paper_runtime"] == size
    expected = result["automationbench_runtime_options"]
    assert expected["sft"]["MEMDIST_SFT_PREFIX_REUSE_MAX_TARGET_TOKENS"] == prefix_cap
    assert expected["sft"]["MEMDIST_SFT_PREFIX_REUSE"] == "0"
    assert expected["sft"]["MEMDIST_SFT_DISABLE_CUDNN_SDPA"] == "1"
    assert expected["sft"].get("MEMDIST_SFT_ADAM_OFFLOAD_MIN_INPUT_TOKENS") == offload
    assert expected["services"] == (dict.fromkeys(service_names, "0") if size == "27b" else {})
    for expected_option in ("MEMDIST_SFT_FSDP_BACKWARD_PREFETCH", "PYTORCH_ALLOC_CONF",
                            "MEMDIST_SFT_EMPTY_CACHE_AFTER_DECISION"):
        assert (expected_option in expected["sft"]) is (size != "9b")
    assert ("MEMDIST_SFT_EMPTY_CACHE_BEFORE_BACKWARD" in expected["sft"]) is (size == "27b")

    config = load_config(path)
    runtime_path = prepare_runtime(config)
    assert training_environment({
        "MEMDIST_RUNTIME_CONFIG": str(runtime_path), "MEMDIST_SFT_PREFIX_REUSE": "0",
    }) == {**expected["sft"], "MEMDIST_RUNTIME_CONFIG": str(runtime_path)}

    for model in (config.model, config.embedding_model):
        model.mkdir()
        (model / "config.json").write_text("{}")
    environments = []
    monkeypatch.setattr(
        cli.subprocess, "run",
        lambda *args, env, **kwargs: (
            environments.append(env) or SimpleNamespace(stdout="{}")
        ),
    )
    checked = cli.check(config)
    assert checked["automationbench_runtime_options"] == expected
    assert checked["catalog_cases"] == 800
    for env, scope in zip(environments, ("services", "sft"), strict=True):
        assert {key: env[key] for key in expected[scope]} == expected[scope]
