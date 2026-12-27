"""Optional adapter settings must reach the real CLI plan without model calls."""
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from memdist.config import MemoryConfig


@pytest.mark.parametrize("apply", [False, True])
def test_real_plan_keeps_legacy_or_applies_calibrated_threshold(
    tmp_path, monkeypatch, capsys, apply
):
    entry = Path(__file__).resolve().parents[1] / "python/memdist/benchmarks/scienceworld/campaign.py"
    namespace = runpy.run_path(str(entry))
    config = SimpleNamespace(
        benchmark="scienceworld", resolved_sft_acquisition="awt", model=Path("base"),
        sft_max_length=4096, memory=MemoryConfig(max_count=2, min_similarity=.8123),
        runtime=SimpleNamespace(episode_batch_size=64, action_max_output_tokens=512),
    )
    selection = SimpleNamespace(train=tuple(range(1931)), control=tuple(range(128)),
                                test=tuple(range(200)),
                                discovery_batches=(tuple(f"train-{i}" for i in range(512)),) * 10)
    monkeypatch.setattr(namespace["RunConfig"], "model_validate_json", lambda _text: config)
    namespace["main"].__globals__["load_selection"] = lambda _path: selection
    runtime = tmp_path / "runtime.json"
    runtime.write_text("{}")
    argv = ["--runtime-config", str(runtime), "--selection-plan", "unused.json",
            "--run-root", str(tmp_path / "not-created"),
            "--memory-presentation", "outcome_evidence", "--awt-min-teacher-native-score", "75"]
    if apply:
        argv.append("--apply-memory-config")
    assert namespace["main"](argv) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["memory_presentation"] == "outcome_evidence"
    assert plan["awt_min_teacher_reward"] == .75
    assert plan["same_outer_cases_reused_for_every_discovery_pass"] is True
    assert plan["student_checkpoint_epochs"] == [5, 7, 9, 11]
    assert plan["control_and_test_replicates"] == 3
    assert plan["action_max_output_tokens"] == 512
    assert plan["seeds"] == {
        "training": 42, "evaluation": 42, "sft": 42,
        "selection_schedule": "unchanged selection-plan per_epoch_case_ids",
    }
    if apply:
        actual = plan["memory_settings"]
        assert actual["recall"] == {"top_k": None, "min_similarity": .8123}
        assert actual["selection"]["top_k1"] == 4
        assert actual["selection"]["top_k2"] == 2
        assert actual["utility"] == {"alpha": .1, "initial_value": .5}
    else:
        assert plan["memory_settings"]["mode"] == "legacy_profile_defaults"
    assert not (tmp_path / "not-created").exists()


def test_explicit_seeds_change_plan_but_keep_declared_batches(tmp_path, monkeypatch, capsys):
    entry = Path(__file__).resolve().parents[1] / "python/memdist/benchmarks/scienceworld/campaign.py"
    namespace = runpy.run_path(str(entry))
    config = SimpleNamespace(
        benchmark="scienceworld", resolved_sft_acquisition="awt", model=Path("base"),
        sft_max_length=4096, memory=MemoryConfig(),
        runtime=SimpleNamespace(episode_batch_size=64, action_max_output_tokens=512),
    )
    batches = (tuple(f"train-{i}" for i in range(512)),) * 10
    selection = SimpleNamespace(train=tuple(range(1931)), control=tuple(range(128)),
                                test=tuple(range(200)), discovery_batches=batches)
    monkeypatch.setattr(namespace["RunConfig"], "model_validate_json", lambda _text: config)
    namespace["main"].__globals__["load_selection"] = lambda _path: selection
    runtime = tmp_path / "runtime.json"
    runtime.write_text("{}")
    argv = ["--runtime-config", str(runtime), "--selection-plan", "unused.json",
            "--run-root", str(tmp_path / "not-created"), "--training-seed", "43",
            "--evaluation-seed", "42"]
    assert namespace["main"](argv) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["seeds"]["training"] == plan["seeds"]["sft"] == 43
    assert plan["seeds"]["evaluation"] == 42
    assert plan["outer_batches"] == [list(batch) for batch in batches]
    assert namespace["main"]([*argv, "--sft-seed", "44"]) == 0
    assert json.loads(capsys.readouterr().out)["seeds"]["sft"] == 44
