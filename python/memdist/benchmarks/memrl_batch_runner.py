"""Run a MemRL batch with the requested memory access and initial snapshot."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

from memdist.benchmarks.memory_mode import MemoryModeEnvironment, memory_mode_environment

MemoryAccess = Literal["none", "read_only", "read_write"]


def _load_runner(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_memdist_memrl_runner", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load MemRL runner: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _force_memory_access(runner: ModuleType, memory_access: MemoryAccess) -> None:
    suite_name = next(
        (
            name
            for name in (
                "ALFWorldTaskSuite",
                "WebShopTaskSuite",
                "ScienceWorldTaskSuite",
            )
            if hasattr(runner, name)
        ),
        None,
    )
    if suite_name is None:
        raise ValueError("MemRL runner exposes no supported benchmark suite")
    original_suite = getattr(runner, suite_name)
    mode = {
        "none": "disabled",
        "read_only": "read_only",
        "read_write": "mutable",
    }[memory_access]

    class MemoryModeTaskSuite(original_suite):  # type: ignore[misc, valid-type]
        def create_environment(self, instance: Any, episode: Any) -> MemoryModeEnvironment:
            environment = super().create_environment(instance, episode)
            return memory_mode_environment(environment, mode)

    setattr(runner, suite_name, MemoryModeTaskSuite)


def _inject_memory_seed(
    runner: ModuleType,
    *,
    checkpoint_dir: Path,
    artifact_root: Path,
    manifest_hash: str,
    prune_fraction: float | None,
) -> None:
    from memrl.experiment import memory_seed

    checkpoint_seed_type = memory_seed.CheckpointMemorySeed
    prune_type = getattr(memory_seed, "PrunedMemorySeedConfig", None)
    if prune_fraction is not None and prune_type is None:
        raise RuntimeError("the selected MemRL checkout does not support cross-outer pruning")

    original_deps = runner.ExperimentDeps
    seed = checkpoint_seed_type(
        checkpoint_dir=checkpoint_dir,
        source_artifact_root=artifact_root,
        expected_manifest_hash=manifest_hash,
        pruned_memory=(
            None
            if prune_fraction is None
            else prune_type(
                prune_fraction=prune_fraction,
                utility_mode="reset",
                reset_value=0.0,
                missing_value=0.0,
            )
        ),
    )

    def campaign_deps(*positional: Any, **keywords: Any) -> Any:
        if keywords.get("memory_seed_factory") is not None:
            raise ValueError("MemRL runner already supplied a Memory seed")

        def memory_seed_factory(arm: Any, run: Any) -> Any:
            del run
            return None if arm.arm_id == "A" else seed

        keywords["memory_seed_factory"] = memory_seed_factory
        return original_deps(*positional, **keywords)

    runner.ExperimentDeps = campaign_deps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memrl-runner", type=Path, required=True)
    parser.add_argument(
        "--memory-access",
        choices=("none", "read_only", "read_write"),
        required=True,
    )
    parser.add_argument("--memory-checkpoint", type=Path)
    parser.add_argument("--memory-artifacts", type=Path)
    parser.add_argument("--memory-manifest-hash")
    parser.add_argument("--prune-fraction", type=float)
    dynamic_memory = parser.add_mutually_exclusive_group()
    dynamic_memory.add_argument("--alfworld-dynamic-memory-score-margin", type=float)
    dynamic_memory.add_argument("--webshop-dynamic-memory-score-margin", type=float)
    parser.add_argument("--webshop-dynamic-memory-min-selected-count", type=int, default=1)
    args, runner_args = parser.parse_known_args(argv)

    seed_values = (
        args.memory_checkpoint,
        args.memory_artifacts,
        args.memory_manifest_hash,
    )
    has_seed = all(value is not None for value in seed_values)
    if any(value is not None for value in seed_values) and not has_seed:
        parser.error("Memory seed requires checkpoint, artifacts and manifest hash together")
    if args.memory_access == "none" and has_seed:
        parser.error("no-Memory rollout cannot consume a Memory seed")
    if args.prune_fraction is not None and not has_seed:
        parser.error("Memory pruning requires a source Memory seed")

    runner = _load_runner(args.memrl_runner)
    if args.alfworld_dynamic_memory_score_margin is not None:
        from memdist.benchmarks.alfworld.dynamic_memory import enable_dynamic_memory

        enable_dynamic_memory(
            runner,
            score_margin=args.alfworld_dynamic_memory_score_margin,
        )
    if args.webshop_dynamic_memory_score_margin is not None:
        from memdist.benchmarks.webshop.dynamic_memory import enable_dynamic_memory

        enable_dynamic_memory(
            runner,
            score_margin=args.webshop_dynamic_memory_score_margin,
            min_selected_count=args.webshop_dynamic_memory_min_selected_count,
        )
    _force_memory_access(runner, args.memory_access)
    if has_seed:
        assert args.memory_checkpoint is not None
        assert args.memory_artifacts is not None
        assert args.memory_manifest_hash is not None
        _inject_memory_seed(
            runner,
            checkpoint_dir=args.memory_checkpoint,
            artifact_root=args.memory_artifacts,
            manifest_hash=args.memory_manifest_hash,
            prune_fraction=args.prune_fraction,
        )
    return int(runner.main(runner_args))


if __name__ == "__main__":
    raise SystemExit(main())
