"""Portable torchrun launcher for the existing full-trajectory FSDP trainer."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from memdist.runtime.automationbench import SFT_OPTION_NAMES, sft_options

_DEFAULT_TRAINER_MODULE = "memdist.sft.trainer"
_QWEN35_MOE_RESUME_MODULE = "memdist.sft.qwen35_moe_dcp_resume"


def training_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """Resolve run-specific defaults at each new SFT launch.

    The runtime config is read here so an existing campaign controller's next
    subprocess sees the current launcher behavior without changing its active
    trainer. Explicit environment settings always take precedence.
    """

    selected = dict(environment)
    runtime_config = selected.get("MEMDIST_RUNTIME_CONFIG")
    if runtime_config:
        document = json.loads(Path(runtime_config).read_text(encoding="utf-8"))
        if (settings := document.get("automationbench")) is not None:
            selected.update(sft_options(settings.get("paper_runtime"), selected))
    return selected


def _local_model_type(model: Path) -> str | None:
    config = model / "config.json"
    if not config.is_file():
        return None
    document = json.loads(config.read_text(encoding="utf-8"))
    value = document.get("model_type")
    if not isinstance(value, str):
        raise ValueError(f"model config has no string model_type: {model}")
    return value


def _trainer_module(environment: Mapping[str, str]) -> str:
    """Select the validated DCP adapter only at a Qwen3.5 MoE resume boundary."""

    if not environment.get("RESUME_TRAINING_STATE"):
        return _DEFAULT_TRAINER_MODULE
    model_type = _local_model_type(Path(environment["MODEL_PATH"]))
    if model_type == "qwen3_5_moe_text":
        return _QWEN35_MOE_RESUME_MODULE
    return _DEFAULT_TRAINER_MODULE


def training_command(environment: Mapping[str, str], *, dry_run: bool = False) -> list[str]:
    python = environment.get("PYBIN", sys.executable)
    gpus = environment.get("SFT_GPUS", "0,1,2,3,4,5,6,7").split(",")
    command = [python]
    if not dry_run:
        command += [
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            f"--nproc-per-node={len(gpus)}",
            "--node-rank=0",
            "--master-addr=127.0.0.1",
            f"--master-port={environment.get('MASTER_PORT', '29823')}",
        ]
    command += [
        "-m",
        _trainer_module(environment),
        "--model-path",
        environment["MODEL_PATH"],
        "--train-data",
        environment["TRAIN_DATA"],
        "--output-dir",
        environment["OUTPUT_DIR"],
        "--max-length",
        environment.get("MAX_LENGTH", "4096"),
        "--max-steps",
        environment["MAX_STEPS"],
        "--decision-microbatch-size",
        environment.get("DECISION_MICROBATCH_SIZE", "1"),
        "--parameter-storage-dtype",
        environment.get("PARAMETER_STORAGE_DTYPE", "bf16"),
        "--causal-conv-backend",
        environment.get("SFT_CAUSAL_CONV_BACKEND", "auto"),
        "--learning-rate",
        environment.get("LEARNING_RATE", "4e-6"),
        "--max-grad-norm",
        "5.0",
        "--lr-scheduler",
        "cosine",
        "--warmup-ratio",
        environment.get("WARMUP_RATIO", "0.05"),
        "--seed",
        environment.get("SEED", "42"),
        "--training-epochs",
        environment["TRAINING_EPOCHS"],
        "--start-epoch",
        environment.get("START_EPOCH", "0"),
        "--global-total-epochs",
        environment.get("GLOBAL_TOTAL_EPOCHS", "11"),
    ]
    for name, flag in (
        ("RESUME_TRAINING_STATE", "--resume-training-state"),
        ("TRAINING_STATE_OUTPUT", "--training-state-output"),
    ):
        if environment.get(name):
            command += [flag, environment[name]]
    if dry_run:
        command.append("--dry-run")
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "dry-run"))
    args = parser.parse_args(argv)
    environment = training_environment(os.environ)
    command = training_command(environment, dry_run=args.mode == "dry-run")
    print(
        json.dumps(
            {
                "sft_command": command,
                "sft_runtime_options": {
                    name: environment[name]
                    for name in SFT_OPTION_NAMES
                    if name in environment
                },
            }
        ),
        flush=True,
    )
    if args.mode == "dry-run":
        return 0
    from memdist.runtime.pool import require_idle_gpus

    gpu_list = [int(value) for value in environment.get("SFT_GPUS", "0,1,2,3,4,5,6,7").split(",")]
    require_idle_gpus(gpu_list)
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_list))
    environment["MEMDIST_EXPECTED_WORLD_SIZE"] = str(len(gpu_list))
    environment["PYTHONUNBUFFERED"] = "1"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment.setdefault("MASTER_ADDR", "127.0.0.1")
    environment.setdefault("GLOO_SOCKET_IFNAME", "lo")
    environment.setdefault("NCCL_SOCKET_IFNAME", "lo")
    output = Path(environment["OUTPUT_DIR"])
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True, env=environment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
