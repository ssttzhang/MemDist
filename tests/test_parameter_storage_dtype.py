import json
import os
import subprocess
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from scripts.scienceworld import run_formal

from memdist.benchmarks.scienceworld import campaign as run_memdist
from memdist.contracts import SFTExample, SFTMessage
from memdist.runtime.model_pool import ShellModelPool
from memdist.runtime.train import training_command
from memdist.sft import h20_trainer
from memdist.sft.probe import _parameter_storage_dtype, _parameter_storage_torch_dtype


@pytest.mark.parametrize("value", ["bf16", "fp32"])
def test_parameter_dtype_reaches_torchrun(value):
    command = training_command({
        "MODEL_PATH": "/model", "TRAIN_DATA": "/data.jsonl", "OUTPUT_DIR": "/output",
        "MAX_STEPS": "5", "TRAINING_EPOCHS": "5", "PARAMETER_STORAGE_DTYPE": value,
    })
    assert command[command.index("--parameter-storage-dtype") + 1] == value


def test_parameter_dtype_default_is_unchanged():
    assert _parameter_storage_dtype(Namespace()) == "bf16"


def test_fp32_means_master_parameters_not_autocast_change():
    torch = SimpleNamespace(bfloat16=object(), float32=object())
    assert _parameter_storage_torch_dtype(Namespace(parameter_storage_dtype="fp32"),
                                          torch=torch) is torch.float32
    assert _parameter_storage_torch_dtype(Namespace(parameter_storage_dtype="bf16"),
                                          torch=torch) is torch.bfloat16


def test_unknown_parameter_dtype_is_rejected():
    with pytest.raises(ValueError, match="parameter_storage_dtype"):
        _parameter_storage_dtype(Namespace(parameter_storage_dtype="fp16"))


@pytest.mark.parametrize("storage_dtype", ["bf16", "fp32"])
def test_scienceworld_storage_dtype_reaches_initial_and_resumed_trainer(
    tmp_path, monkeypatch, storage_dtype
):
    root = tmp_path / "formal"
    load_config = run_formal.load_config

    def load_profile(path):
        config = load_config(path)
        assert config.runtime.sft_parameter_storage_dtype == "fp32"
        if storage_dtype == "fp32":
            return config
        runtime = config.runtime.model_copy(update={"sft_parameter_storage_dtype": storage_dtype})
        return config.model_copy(update={"runtime": runtime})

    monkeypatch.setattr(run_formal, "load_config", load_profile)
    monkeypatch.setattr(ShellModelPool, "stop", lambda self: None)
    commands = []

    def dry_run(argv, *, env, check):
        assert argv[-1] == "run"
        result = subprocess.run(
            [*argv[:-1], "dry-run"], env=env, check=check, capture_output=True, text=True
        )
        commands.append(json.loads(result.stdout)["sft_command"])

    class CheckedTrainer(Exception):
        pass

    def drive_training(state, *, trainer, **kwargs):
        example = SFTExample(
            context=(SFTMessage(role="user", content="What do you see?"),),
            target="look around", trajectory_id="cpu-command-probe",
        )
        list(trainer.train(
            base_model_id=state.model_id, examples=[example], checkpoint_epochs=(5, 7)
        ))
        raise CheckedTrainer

    monkeypatch.setattr(h20_trainer, "subprocess", SimpleNamespace(run=dry_run))
    monkeypatch.setattr(
        run_memdist, "execute_campaign", drive_training
    )
    model, embedding = tmp_path / "model", tmp_path / "embedding"
    args = ["--run-root", str(root), "--run"]
    args += [
        "--size", "9b", "--seed", "42", "--model", str(model),
        "--embedding-model", str(embedding),
    ]

    with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(run_formal.REPO / "python")):
        os.environ.pop("RESUME_TRAINING_STATE", None)
        with pytest.raises(CheckedTrainer):
            run_formal.main(args)

    initial, resumed = commands

    def argument(command, flag):
        return command[command.index(flag) + 1]

    for command in commands:
        assert any(arg.endswith("/scienceworld/trainer_entry.py") for arg in command)
        assert argument(command, "--parameter-storage-dtype") == storage_dtype
        assert "--dry-run" in command
    assert argument(initial, "--start-epoch") == "0"
    assert argument(initial, "--training-epochs") == "5"
    assert "--resume-training-state" not in initial
    assert argument(resumed, "--start-epoch") == "5"
    assert argument(resumed, "--training-epochs") == "2"
    assert argument(resumed, "--resume-training-state") == argument(initial, "--training-state-output")
    assert argument(resumed, "--model-path") == str(Path(argument(initial, "--output-dir")) / "checkpoint-final")
