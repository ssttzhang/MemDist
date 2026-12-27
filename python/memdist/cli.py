"""Plan, check and run the four MemDist paper profiles."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from memdist.config import RunConfig, asset_root
from memdist.contracts.base import atomic_write_json
from memdist.recipes import add_recipe_arguments, resolve_recipe
from memdist.runtime.registry import policy_ids, prepare_runtime

_ARCHIVE_ROOT_ENV = "MEMDIST_ARCHIVE_ROOT"
_ARCHIVE_INTERVAL_SECONDS = 300


def _campaign_archive_root(environment: dict[str, str] | None = None) -> Path:
    values = os.environ if environment is None else environment
    configured = values.get(_ARCHIVE_ROOT_ENV)
    if not configured:
        raise RuntimeError(
            "formal run requires an explicit shared artifact archive root; set "
            f"{_ARCHIVE_ROOT_ENV}"
        )
    root = Path(configured).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(prefix=".memdist-write-probe-", dir=root):
            pass
    except OSError as error:
        raise RuntimeError(f"campaign archive root is not writable: {root}") from error
    return root


def _start_artifact_archive(
    config: RunConfig, *, campaign_started_at: str, config_path: Path
) -> dict[str, object]:
    node = socket.gethostname()
    raw_job_id = os.environ.get("MEMDIST_ARCHIVE_JOB_ID") or (
        config.output_dir.parent.name
        if config.output_dir.name in {"run", "output"}
        else config.output_dir.name
    )
    job_id = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_job_id).strip("._-")
    if not job_id:
        raise RuntimeError("could not derive a safe artifact archive job id")
    archive_dir = _campaign_archive_root() / node / job_id
    archive_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.runtime_dir / "artifact-archive-manifest.json"
    launch_receipt_path = config.runtime_dir / "artifact-archive-launch.json"
    log_path = config.runtime_dir / "artifact-archive-sidecar.log"
    repository = Path(__file__).resolve().parents[2]
    source = repository / "python"
    source_files = [{"path": str(source), "kind": "source", "label": "source-python"}]
    if Path(__file__).parent.parent.name != "python":
        repository = asset_root()
        # A wheel shares site-packages with unrelated code. Only archive our two packages.
        source_files = [
            {"path": str(Path(__file__).parent.parent / name), "kind": "source",
             "label": f"source-{name}"} for name in ("memdist", "memrl")
        ]
    manifest = {
        "archive_dir": str(archive_dir),
        "job_id": job_id,
        "node": node,
        "started_at": campaign_started_at,
        "sqlite_backup_timeout_seconds": 120,
        "max_record_file_bytes": 32 * 1024 * 1024,
        "sources": [
            {"path": str(config.output_dir), "kind": "records", "label": "campaign"},
            {
                "path": str(config.runtime_dir / "logs"),
                "kind": "records",
                "label": "runtime-logs",
            },
            *source_files,
            {"path": str(repository / "configs"), "kind": "source", "label": "configs"},
            {"path": str(config_path.resolve()), "kind": "file", "label": "launch-config"},
            {"path": str(manifest_path), "kind": "file", "label": "archive-manifest"},
            {
                "path": str(launch_receipt_path),
                "kind": "file",
                "label": "archive-launch",
            },
            {"path": str(log_path), "kind": "file", "label": "archive-log"},
        ],
    }
    atomic_write_json(manifest_path, manifest)
    command = [
        sys.executable,
        "-m",
        "memdist.ops.artifact_archive",
        "--manifest",
        str(manifest_path),
        "--interval-seconds",
        str(_ARCHIVE_INTERVAL_SECONDS),
    ]
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    else:
        raise RuntimeError(
            f"artifact archive sidecar exited during launch; inspect {log_path}"
        )
    receipt = {
        "schema": "memdist_artifact_archive_launch/v1",
        "status": "sidecar_started_only",
        "startup_check": "process_alive_after_1_second",
        "pid": process.pid,
        "campaign_started_at": campaign_started_at,
        "manifest": str(manifest_path),
        "log": str(log_path),
        "archive_success": False,
        "storage_scope": "essential_records_source_configs_logs_no_large_artifacts",
    }
    atomic_write_json(launch_receipt_path, receipt)
    return receipt


def prepare_benchmark(config: RunConfig, destination: Path) -> dict[str, Path]:
    """Bind official data to portable case IDs; no external source checkout."""
    destination.mkdir(parents=True, exist_ok=True)
    environments = Path(__file__).parent / "benchmarks"
    if config.benchmark == "scienceworld":
        return {"scienceworld_selection": config.data_root / "selection.json"}
    if config.benchmark == "automationbench":
        from memdist.benchmarks.automationbench.data import load_split

        assert config.automationbench is not None
        load_split(config.automationbench.split_manifest)
        return {"automationbench_split": config.automationbench.split_manifest}
    if config.benchmark == "webshop":
        from memdist.benchmarks.webshop.environment import WebShopAssets

        WebShopAssets.from_root(config.data_root)
        return {
            "webshop_data_root": config.data_root,
            "webshop_split": (
                environments / "webshop/environment/webshop_product_split_seed42_v1.json"
            ),
        }
    from memrl.tasks.alfworld import OfficialALFWorldBackend

    os.environ["ALFWORLD_DATA"] = str(config.data_root)
    template = environments / "alfworld/environment/config.yaml"
    alfworld_config = destination / "alfworld.yaml"
    shutil.copyfile(template, alfworld_config)
    backend = OfficialALFWorldBackend(alfworld_config)
    roles = {"train": "train", "valid_seen": "development_control", "valid_unseen": "sealed_unseen"}
    assignments = [
        {"case_id": case.case_id, "task_family": case.task_family, "role": roles[case.split]}
        for case in backend.list_cases()
    ]
    counts = Counter(item["role"] for item in assignments)
    if counts["train"] < 512 or not counts["development_control"] or not counts["sealed_unseen"]:
        raise ValueError(
            f"ALFWorld data lacks required train/valid_seen/valid_unseen cases: {counts}"
        )
    manifest = destination / "alfworld-splits.json"
    manifest.write_text(json.dumps({"assignments": assignments}, indent=2) + "\n")
    return {"alfworld_config": alfworld_config, "alfworld_manifest": manifest}


def campaign_arguments(config: RunConfig, benchmark_paths: dict[str, Path]) -> argparse.Namespace:
    package = Path(__file__).parent
    runtime = config.runtime
    import memrl

    return argparse.Namespace(
        benchmark=config.benchmark,
        base_model=config.model,
        run_root=config.output_dir,
        rollout_python=Path(runtime.python),
        sft_python=Path(runtime.sft_python),
        memrl_runner=Path(memrl.__file__).parent
        / "runners"
        / f"{config.benchmark}.py",
        resource_registry=config.runtime_dir / "resources.json",
        credential_source_dir=config.runtime_dir / "credentials",
        pool_script=package / "runtime/pool.sh",
        trainer_script=package / "runtime/train.sh",
        pool_prestarted=False,
        sft_max_length=config.sft_max_length,
        sft_acquisition=config.resolved_sft_acquisition,
        final_model_selection=config.final_model_selection,
        sft_gpus=",".join(map(str, runtime.gpus)),
        sft_master_port=runtime.sft_master_port,
        sft_learning_rate=runtime.sft_learning_rate,
        sft_parameter_storage_dtype=runtime.sft_parameter_storage_dtype,
        sft_causal_conv_backend=runtime.sft_causal_conv_backend,
        policy_deployments=policy_ids(runtime.policy_replica_count),
        replica_capacity=runtime.replica_capacity,
        episode_batch_size=runtime.episode_batch_size,
        alfworld_fresh_teacher_a=True,
        alfworld_dynamic_memory=config.benchmark == "alfworld",
        alfworld_memory_min_similarity=config.memory.min_similarity,
        alfworld_memory_score_margin=config.memory.score_margin,
        alfworld_teacher_headroom_denominator=(
            config.alfworld.teacher_headroom_denominator if config.alfworld else 20
        ),
        alfworld_student_headroom_denominator=(
            config.alfworld.student_headroom_denominator if config.alfworld else 20
        ),
        alfworld_memory_injection_deduplicate=(
            config.alfworld.memory_injection_deduplicate if config.alfworld else False
        ),
        alfworld_awt_teacher_stop_policy=(
            config.alfworld.awt_teacher_stop_policy
            if config.alfworld
            else "usable_positive"
        ),
        webshop_dynamic_memory=config.benchmark == "webshop",
        webshop_score_acceptance=config.benchmark == "webshop",
        # The default matches the formal GRPO/SEED product-disjoint protocol.
        # A campaign may explicitly select the historical index split while
        # still reserving the same sealed, ASIN-disjoint 109-case test set.
        webshop_development_source=config.webshop_development_source,
        webshop_awt_min_teacher_score=config.webshop_awt_min_teacher_score,
        webshop_memory_view=config.webshop_memory_view,
        webshop_prompt_contract=config.webshop_prompt_contract,
        # Use the same interaction horizon as the formal GRPO/SEED WebShop
        # validation and test protocol.  Discovery, gates and terminal test
        # must not silently use different action budgets.
        webshop_max_steps=15,
        webshop_thinking_enabled=(
            runtime.thinking_enabled if config.benchmark == "webshop" else False
        ),
        reflection_thinking_enabled=runtime.reflection_thinking_enabled,
        webshop_action_max_output_tokens=(
            runtime.action_max_output_tokens if config.benchmark == "webshop" else 512
        ),
        webshop_memory_max_count=config.memory.max_count,
        webshop_memory_min_similarity=config.memory.min_similarity,
        webshop_memory_score_margin=config.memory.score_margin,
        webshop_memory_min_selected_count=config.memory.min_selected_count,
        boundary_export_root=None,
        **benchmark_paths,
    )


def check(config: RunConfig) -> dict[str, object]:
    for name, path in (("policy", config.model), ("embedding", config.embedding_model)):
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"{name} model is missing config.json: {path}")
    versions: dict[str, object] = {}
    automationbench_options = (
        config.automationbench.resolved_runtime_options()
        if config.automationbench is not None else None
    )
    rollout_packages = ["memdist", "memrl", "sglang"]
    if config.benchmark == "scienceworld":
        rollout_packages.extend(["scienceworld", "py4j"])
    for name, python, packages in (
        ("rollout", config.runtime.python, rollout_packages),
        ("sft", config.runtime.sft_python, ["memdist", "torch", "transformers"]),
    ):
        code = (
            "import importlib,json; "
            f"packages={packages!r}; "
            "print(json.dumps({p: getattr(importlib.import_module(p), '__version__', 'installed') "
            "for p in packages}))"
        )
        if config.benchmark == "scienceworld" and name == "rollout":
            code = (
                "from memdist.benchmarks.scienceworld.dependencies import prepare_runtime; "
                "prepare_runtime(); " + code
            )
        environment = None
        if automationbench_options is not None:
            scope = "services" if name == "rollout" else "sft"
            environment = {**os.environ, **automationbench_options[scope]}
        try:
            result = subprocess.run(
                [python, "-c", code], check=True, capture_output=True, text=True, env=environment
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{name} dependency check failed ({python}): {error.stderr}") from error
        versions[name] = json.loads(result.stdout.splitlines()[-1])
    with tempfile.TemporaryDirectory(prefix="memdist-check-") as temporary:
        paths = prepare_benchmark(config, Path(temporary))
        if config.benchmark == "scienceworld":
            from memdist.benchmarks.scienceworld.selection import load_selection

            selection = load_selection(paths["scienceworld_selection"])
            cases = len(selection.cases_by_id)
        elif config.benchmark == "automationbench":
            from memdist.benchmarks.automationbench.data import load_split

            split = load_split(paths["automationbench_split"])
            cases = len(split.train) + len(split.valid) + len(split.test)
        elif config.benchmark == "webshop":
            from memrl.tasks.webshop import OfficialWebShopBackend

            cases = len(
                OfficialWebShopBackend(config.data_root, case_indices=[0], seed=42).catalog_goals()
            )
        else:
            cases = len(json.loads(paths["alfworld_manifest"].read_text())["assignments"])
    report: dict[str, object] = {
        "packages": versions, "catalog_cases": cases, "gpu_execution": "not performed",
        "sft_parameter_storage_dtype": config.runtime.sft_parameter_storage_dtype,
    }
    if automationbench_options is not None:
        report["automationbench_runtime_options"] = automationbench_options
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "check", "smoke", "run", "stop"))
    add_recipe_arguments(parser)
    args = parser.parse_args(argv)
    if bool(args.benchmark) != bool(args.size):
        parser.error("use --benchmark and --size together, or --config alone")
    config = resolve_recipe(args)
    if args.command == "plan":
        # A plan is usable immediately after the lightweight CPU installation.
        result = config.method_summary()
    elif args.command == "check":
        result = check(config)
    elif args.command == "stop":
        from memdist.runtime.pool import stop

        stop(config)
        result = {"stopped": "only processes recorded in this run's runtime directory"}
    elif config.benchmark == "scienceworld":
        from memdist.benchmarks.scienceworld import campaign, formal

        if args.command == "smoke":
            parser.error("ScienceWorld has no reduced smoke campaign. Use check or run.")
        if config.output_dir.exists():
            raise FileExistsError(f"Choose a new output_dir: {config.output_dir}")
        if (config.runtime_dir / "pool.json").exists():
            raise RuntimeError("This run has an existing pool; use memdist stop with its config first")
        for model in (config.model, config.embedding_model):
            if not (model / "config.json").is_file():
                raise FileNotFoundError(f"Model config.json is missing: {model}")
        formal.configure_environment()
        runtime_path = prepare_runtime(config)
        os.environ["MEMDIST_RUNTIME_PYTHON"] = config.runtime.python
        return campaign.main(formal.formal_arguments(
            config, runtime_path, run_root=config.output_dir,
        ))
    elif config.benchmark == "automationbench":
        from memdist.benchmarks.automationbench.campaign import run

        if args.command == "smoke":
            raise ValueError("Use an explicit small AutomationBench config with terminal_test=false and memdist run")
        if (config.runtime_dir / "pool.json").exists():
            raise RuntimeError("This run has an existing pool; use memdist stop with its config first")
        result = run(config)
    else:
        if config.output_dir.exists():
            raise FileExistsError(
                f"Choose a new output_dir; existing runs are not overwritten: {config.output_dir}"
            )
        if (config.runtime_dir / "pool.json").exists():
            raise RuntimeError(
                "This run has an existing pool; use memdist stop with its config first"
            )
        for model in (config.model, config.embedding_model):
            if not (model / "config.json").is_file():
                raise FileNotFoundError(f"Model config.json is missing: {model}")
        runtime_config = prepare_runtime(config)
        os.environ["MEMDIST_RUNTIME_CONFIG"] = str(runtime_config)
        os.environ["MEMDIST_RUNTIME_PYTHON"] = config.runtime.python
        paths = prepare_benchmark(config, config.runtime_dir)
        from memdist.campaign_api import run_campaign, smoke_campaign

        run = run_campaign
        smoke = smoke_campaign

        operation = run if args.command == "run" else smoke
        archive_launch = None
        if args.command == "run":
            campaign_started_at = datetime.now(UTC).isoformat()
            archive_launch = _start_artifact_archive(
                config,
                campaign_started_at=campaign_started_at,
                config_path=runtime_config,
            )
        result = operation(campaign_arguments(config, paths))
        if archive_launch is not None:
            result["artifact_archive"] = archive_launch
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
