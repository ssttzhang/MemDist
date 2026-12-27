"""Exercise the real CLI, shipped profiles and first two SFT blocks on CPU."""

import json
import os
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from memdist import campaign_api, cli
from memdist.benchmarks import memrl_campaign
from memdist.benchmarks.automationbench import campaign as automation
from memdist.benchmarks.scienceworld import campaign as science
from memdist.benchmarks.scienceworld.batch_entry import default_stock_runner
from memdist.config import RunConfig, load_config
from memdist.contracts import SFTExample, SFTMessage
from memdist.recipes import BENCHMARKS, profile_path
from memdist.runtime.model_pool import ShellModelPool
from memdist.sft import h20_trainer


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with patch.dict(os.environ):
        for key in list(os.environ):
            if key.startswith(("MEMDIST_", "AUTOMATIONBENCH_")):
                del os.environ[key]
        os.environ.pop("SEED", None)
        os.environ.pop("RESUME_TRAINING_STATE", None)
        yield


@pytest.mark.parametrize("benchmark", BENCHMARKS)
@pytest.mark.parametrize("size", ["9b", "moe", "27b"])
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_profile_to_two_real_sft_commands(tmp_path, monkeypatch, capsys, benchmark, size, dtype):
    flags = ["--benchmark", benchmark, "--size", size, "--precision", dtype]
    assert cli.main(["plan", *flags]) == 0
    plan = json.loads(capsys.readouterr().out)
    default = load_config(profile_path(benchmark, size))
    assert plan["benchmark"] == benchmark
    assert plan["runtime"] == {
        **default.method_summary()["runtime"],
        "sft_parameter_storage_dtype": dtype,
    }
    assert plan["final_model_selection"] == "last_accepted"
    assert plan["acquisition"]["student_reward_ceiling"] == 1.0
    assert plan["output_dir"].endswith("-" + dtype)
    assert not Path(plan["output_dir"]).exists()
    assert "$" not in json.dumps(plan)
    if benchmark == "automationbench":
        assert plan["acquisition"]["teacher_max_attempts_per_case"] == 5
        assert plan["acquisition"]["minimum_teacher_reward"] == 0.75
        assert Path(plan["automationbench"]["worker_command"][1]).is_file()
        assert Path(plan["automationbench"]["split_manifest"]).is_file()
    if benchmark == "scienceworld":
        assert default_stock_runner().is_file()
        assert plan["acquisition"]["minimum_teacher_reward"] == 0.75
        assert plan["memory"]["max_count"] == 2

    for model in (default.model, default.embedding_model):
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}")
    # Keep the actual profile loading, runtime JSON, trainer setup, bash and torchrun
    # command construction. Replace data access, services and the optimizer itself.
    monkeypatch.setattr(cli, "_start_artifact_archive", lambda *a, **kw: None)
    monkeypatch.setattr(cli, "prepare_benchmark", lambda *a: {})
    monkeypatch.setattr(ShellModelPool, "stop", lambda self: None)
    monkeypatch.setattr(automation, "AutomationBenchSession", MagicMock())
    monkeypatch.setattr(memrl_campaign, "_adapter", MagicMock())
    monkeypatch.setattr(memrl_campaign, "_acquisition_strategy", MagicMock())
    monkeypatch.setattr(
        campaign_api, "run_campaign", partial(memrl_campaign.run, session_factory=MagicMock())
    )
    captured = []

    class EndProbe(Exception):
        pass

    def capture_block(**kwargs):
        block = h20_trainer.H20TrainingBlock(**kwargs)
        example = SFTExample(
            context=(SFTMessage(role="user", content="What do you see?"),),
            target="look around",
            trajectory_id="dry-run",
        )
        model = str(default.model)
        for start, end in ((0, 5), (5, 7)):
            model = block(model, [example], start, end)
        raise EndProbe

    def launch(argv, *, env, check):
        assert argv[-1] == "run"
        result = subprocess.run(
            [*argv[:-1], "dry-run"], env=env, check=check, capture_output=True, text=True
        )
        captured.append(json.loads(result.stdout)["sft_command"])

    monkeypatch.setattr(h20_trainer, "subprocess", SimpleNamespace(run=launch))
    for module in (memrl_campaign, science, automation):
        monkeypatch.setattr(module, "H20TrainingBlock", capture_block)
    with pytest.raises(EndProbe):
        cli.main(["run", *flags])

    resolved = Path(plan["output_dir"] + "-runtime") / "config.json"
    config = RunConfig.model_validate_json(resolved.read_text())
    assert config.runtime.sft_parameter_storage_dtype == dtype
    first, second = captured
    for command in captured:
        assert command[command.index("--parameter-storage-dtype") + 1] == dtype
        assert command[command.index("--seed") + 1] == "42"
        assert "--dry-run" in command
    assert "--resume-training-state" not in first
    assert (
        second[second.index("--resume-training-state") + 1]
        == (first[first.index("--training-state-output") + 1])
    )
    if benchmark == "scienceworld":
        assert os.environ["SCIENCEWORLD_SFT_SUPERVISION"] == "drop_current_thought"
        assert any(arg.endswith("/scienceworld/trainer_entry.py") for arg in first)


def test_webshop_floor_is_independent_of_storage_and_config(tmp_path, capsys):
    path = profile_path("webshop", "moe")
    cli.main(
        [
            "plan",
            "--config",
            str(path),
            "--precision",
            "fp32",
            "--webshop-floor",
            "0.9",
            "--output-dir",
            "abc",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["output_dir"] == str(tmp_path / "abc")
    assert plan["acquisition"]["minimum_teacher_reward"] == 0.9
    assert plan["runtime"]["sft_parameter_storage_dtype"] == "fp32"
    assert load_config(path).webshop_awt_min_teacher_score == 0.75
    assert load_config(path).runtime.sft_parameter_storage_dtype == "bf16"


def test_no_full_campaign_for_smoke_or_misapplied_overrides():
    with pytest.raises(SystemExit):
        cli.main(["smoke", "--benchmark", "scienceworld", "--size", "9b"])
    with pytest.raises(SystemExit):
        cli.main(["plan", "--benchmark", "scienceworld"])
    with pytest.raises(ValueError, match="only to benchmark: webshop"):
        cli.main(["plan", "--benchmark", "alfworld", "--size", "moe", "--webshop-floor", "0.75"])


def test_scienceworld_check_uses_scienceworld_catalog(tmp_path, monkeypatch):
    config = load_config(profile_path("scienceworld", "27b"))
    for model in (config.model, config.embedding_model):
        model.mkdir(parents=True)
        (model / "config.json").write_text("{}")
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="{}"))
    result = cli.check(config)
    assert result["catalog_cases"] == 1931 + 128 + 200
    assert result["gpu_execution"] == "not performed"


def test_bundled_native_worker_and_model_follow_explicit_paths(tmp_path, capsys):
    model = tmp_path / "new-view"
    data = tmp_path / "automation-source"
    cli.main(
        [
            "plan",
            "--benchmark",
            "automationbench",
            "--size",
            "27b",
            "--model",
            str(model),
            "--data-root",
            str(data),
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    settings = plan["automationbench"]
    assert settings["chat_template"] == str(model / "chat_template.jinja")
    assert settings["worker_command"][0] == str(data / ".venv/bin/python")
    assert Path(settings["worker_command"][1]).is_file()


def test_copied_profiles_keep_bundled_manifests(tmp_path, capsys):
    for benchmark in ("scienceworld", "automationbench"):
        profile = tmp_path / f"{benchmark}.yaml"
        profile.write_bytes(profile_path(benchmark, "27b").read_bytes())
        cli.main(["plan", "--config", str(profile), "--precision", "fp32"])
        plan = json.loads(capsys.readouterr().out)
        if benchmark == "scienceworld":
            assert Path(plan["selection_plan"]).is_file()
            assert plan["memory_settings"]["selection"]["top_k2"] == 2
            assert plan["seeds"] == {"training": 42, "evaluation": 42, "sft": 42}
        else:
            assert Path(plan["automationbench"]["split_manifest"]).is_file()
        assert plan["runtime"]["sft_parameter_storage_dtype"] == "fp32"


def test_stop_uses_the_selected_runtime_directory_only(monkeypatch, tmp_path):
    from memdist.runtime import pool

    stopped = []
    monkeypatch.setattr(pool, "stop", lambda config: stopped.append(config.runtime_dir))
    cli.main(
        [
            "stop",
            "--benchmark",
            "scienceworld",
            "--size",
            "moe",
            "--precision",
            "fp32",
            "--output-dir",
            "study",
        ]
    )
    assert stopped == [tmp_path / "study-runtime"]
