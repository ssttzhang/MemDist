"""ScienceWorld run seeds and SFT subprocess seed propagation."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from memdist.benchmarks.scienceworld.experiment import ScienceWorldExperimentBuilder
from memdist.sft import h20_trainer
from memrl.experiment.config import ScheduleMode
from memrl.experiment.scheduler import build_schedule


@pytest.mark.parametrize("purpose,expected,replicates", [
    ("discovery", 43, 1), ("acquisition", 43, 1),
    ("teacher", 42, 3), ("student", 42, 3), ("test", 42, 3),
])
def test_batch_seed_follows_purpose(purpose, expected, replicates):
    document = ScienceWorldExperimentBuilder(training_seed=43, evaluation_seed=42)(
        "model", ("sciworld_1",), "read_only", purpose, f"batch-{purpose}"
    )
    assert document["experiment"]["seed"] == expected
    assert document["experiment"]["replicates"] == replicates


def test_default_batch_seed_remains_42():
    builder = ScienceWorldExperimentBuilder()
    for purpose in ("discovery", "acquisition", "teacher", "student", "test"):
        assert builder("model", ("sciworld_1",), "none", purpose, purpose)["experiment"]["seed"] == 42


def test_case_paired_eval_seed_matches_across_batch_ids_and_training_seed_differs():
    builder = ScienceWorldExperimentBuilder(training_seed=43, evaluation_seed=42)

    def episode(purpose, batch_id):
        document = builder("model", ("sciworld_1",), "none", purpose, batch_id)
        experiment = document["experiment"]
        resolved = SimpleNamespace(
            experiment_id=experiment["experiment_id"], seed=experiment["seed"],
            epochs=1, replicates=experiment["replicates"],
            random_tape_contract="case_paired_v1", instance_ids=["sciworld_1"],
            arms=[SimpleNamespace(arm_id="A")], schedule_mode=ScheduleMode.INTERLEAVED,
            rollout_sampling_seed=None,
        )
        return build_schedule(resolved)

    first = episode("student", "01-student")
    second = episode("student", "02-student")
    training = episode("discovery", "01-discovery")
    for left, right in zip(first, second):
        assert left.stream_seeds["agent_rng"] == right.stream_seeds["agent_rng"]
        assert left.stream_seeds["task_data_rng"] == right.stream_seeds["task_data_rng"]
    assert training[0].stream_seeds["agent_rng"] != first[0].stream_seeds["agent_rng"]
    assert training[0].stream_seeds["task_data_rng"] != first[0].stream_seeds["task_data_rng"]


@pytest.mark.parametrize("seed,expected", [(None, "999"), (43, "43")])
def test_sft_seed_overrides_parent_environment_only_when_explicit(
    tmp_path, monkeypatch, seed, expected
):
    calls = []
    monkeypatch.setenv("SEED", "999")
    monkeypatch.setattr(h20_trainer, "write_training_examples", lambda path, examples: 8)
    monkeypatch.setattr(h20_trainer.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    block = h20_trainer.H20TrainingBlock(
        script=Path("train.sh"), root=tmp_path, python=Path("python"),
        stop_inference=lambda: None, seed=seed,
    )
    block("model", [], 0, 1)
    block("model", [], 1, 2)
    assert len(calls) == 2
    assert all(kwargs["env"]["SEED"] == expected for _, kwargs in calls)
    assert calls[1][1]["env"]["RESUME_TRAINING_STATE"].endswith("block-01-epoch-01/training-state")
    assert all(kwargs["check"] for _, kwargs in calls)
