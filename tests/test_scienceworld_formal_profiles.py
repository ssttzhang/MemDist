"""CPU checks for the public ScienceWorld profiles."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import memdist

REPO = Path(__file__).resolve().parents[1]
ENTRY = REPO / "scripts/scienceworld/run_formal.py"


@pytest.mark.parametrize(
    ("size", "seed", "topology", "memory_count"),
    [
        ("9b", 42, (1, 8, 64), 2),
        ("27b", 43, (4, 16, 32), 2),
        ("moe", 44, (2, 8, 32), 2),
    ],
)
def test_formal_plan_uses_public_selection_and_separate_seeds(
    tmp_path: Path, size: str, seed: int, topology: tuple[int, int, int], memory_count: int
) -> None:
    run_root = tmp_path / "run"
    result = subprocess.run(
        [
            sys.executable,
            str(ENTRY),
            "--size",
            size,
            "--seed",
            str(seed),
            "--model",
            str(tmp_path / "base"),
            "--embedding-model",
            str(tmp_path / "embedding"),
            "--run-root",
            str(run_root),
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(result.stdout)
    selection = json.loads((REPO / "configs/scienceworld/selection.json").read_text())
    assert plan["outer_batches"] == selection["discovery_schedule"]["per_epoch_case_ids"]
    assert plan["data_roles"] == {"train_pool": 1931, "control": 128, "test": 200}
    assert plan["seeds"]["training"] == plan["seeds"]["sft"] == seed
    assert plan["seeds"]["evaluation"] == 42
    assert plan["final_model_selection"] == "last_accepted"
    assert plan["history_mode"] == "full"
    assert plan["memory_presentation"] == "evidence_full"
    assert plan["memory_settings"]["recall"]["min_similarity"] == 0.7740756394585467
    assert plan["memory_settings"]["selection"]["top_k1"] == 4
    assert plan["memory_settings"]["selection"]["top_k2"] == memory_count
    assert plan["native_headroom_equivalence"] == "gain >= (100 - base_mean) / 20"
    assert plan["control_and_test_replicates"] == 3
    assert plan["awt_min_teacher_native_score"] == 75
    assert plan["teacher_stops_after_first_usable_pair_meeting_floor"]
    assert plan["sft_max_length"] == 16384
    assert plan["action_max_output_tokens"] == 512
    assert not run_root.exists()
    from memdist.config import load_config

    suffix = "35b-a3b" if size == "moe" else size
    config = load_config(REPO / f"configs/scienceworld/qwen35-{suffix}.yaml")
    assert (
        config.runtime.policy_tensor_parallel_size,
        config.runtime.replica_capacity,
        config.runtime.episode_batch_size,
    ) == topology
    assert config.final_model_selection == "last_accepted"
    assert config.runtime.sft_learning_rate == 4e-6
    assert config.runtime.policy_random_seed == 42
    assert config.memory.min_similarity == 0.7740756394585467


@pytest.mark.parametrize(("java_options", "expected_options"), [
    ("-Xmx1g", "-Xmx1g -XX:-UsePerfData"),
    ("-XX:+UsePerfData", "-XX:+UsePerfData"),
])
def test_run_assembles_child_python_and_formal_environment(
    tmp_path, monkeypatch, java_options, expected_options
) -> None:
    monkeypatch.syspath_prepend(str(ENTRY.parent))
    spec = importlib.util.spec_from_file_location("scienceworld_formal_test", ENTRY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured = {}
    monkeypatch.setenv("PYTHONPATH", "previous_packages")
    monkeypatch.setenv("JAVA_TOOL_OPTIONS", java_options)
    for name in (
        "PYTORCH_ALLOC_CONF",
        "MEMDIST_SFT_EMPTY_CACHE_AFTER_DECISION",
        "MEMDIST_SFT_FSDP_BACKWARD_PREFETCH",
        "SCIENCEWORLD_SFT_SUPERVISION",
        "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM",
        "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT",
    ):
        monkeypatch.setenv(name, "test_previous_value")
    monkeypatch.setattr(module, "prepare_runtime", lambda config: tmp_path / "config.json")

    def fake_run_memdist(command):
        captured["command"] = command
        captured["pythonpath"] = os.environ["PYTHONPATH"]
        captured["supervision"] = os.environ["SCIENCEWORLD_SFT_SUPERVISION"]
        captured["java_options"] = os.environ["JAVA_TOOL_OPTIONS"]
        return 0

    monkeypatch.setattr(module, "run_memdist", fake_run_memdist)
    assert (
        module.main(
            [
                "--size",
                "27b",
                "--seed",
                "44",
                "--model",
                str(tmp_path / "base"),
                "--embedding-model",
                str(tmp_path / "embedding"),
                "--run-root",
                str(tmp_path / "new-run"),
                "--extra-pythonpath",
                str(tmp_path / "external-packages"),
                "--run",
            ]
        )
        == 0
    )
    # A wheel is already importable. Only a checkout needs its source on PYTHONPATH.
    from_checkout = Path(memdist.__file__).resolve().parent.parent == REPO / "python"
    expected_source = [str(REPO / "python")] if from_checkout else []
    assert captured["pythonpath"].split(os.pathsep) == [
        *expected_source,
        str(tmp_path / "external-packages"),
        "previous_packages",
    ]
    assert captured["supervision"] == "drop_current_thought"
    assert captured["java_options"] == expected_options
    assert captured["command"][-1] == "--run"
    assert captured["command"][captured["command"].index("--training-seed") + 1] == "44"
    assert captured["command"][captured["command"].index("--sft-seed") + 1] == "44"
    assert captured["command"][captured["command"].index("--evaluation-seed") + 1] == "42"
    assert captured["command"][captured["command"].index("--final-model-selection") + 1] == "last_accepted"
