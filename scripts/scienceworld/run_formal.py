#!/usr/bin/env python3
"""Run one public ScienceWorld formal profile through the existing MemDist entry."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "python"))

from memdist.benchmarks.scienceworld.formal import configure_environment, formal_arguments  # noqa: E402
from memdist.benchmarks.scienceworld.campaign import main as run_memdist  # noqa: E402

from memdist.config import RunConfig, load_config  # noqa: E402
from memdist.recipes import SIZES, profile_path  # noqa: E402
from memdist.runtime.registry import prepare_runtime  # noqa: E402


def formal_config(
    size: str,
    *,
    model: Path,
    embedding_model: Path,
    run_root: Path,
    python: Path | None = None,
    sft_python: Path | None = None,
    policy_base_port: int | None = None,
    nccl_base_port: int | None = None,
    embedding_port: int | None = None,
    sft_master_port: int | None = None,
) -> RunConfig:
    """Overlay node paths and ports; retain the reviewed algorithm profile."""
    config = load_config(profile_path("scienceworld", size))
    runtime = config.runtime.model_dump()
    for name, value in (
        ("python", python),
        ("sft_python", sft_python),
        ("policy_base_port", policy_base_port),
        ("nccl_base_port", nccl_base_port),
        ("embedding_port", embedding_port),
        ("sft_master_port", sft_master_port),
    ):
        if value is not None:
            runtime[name] = str(value) if isinstance(value, Path) else value
    document = config.model_dump()
    document.update(
        model=model.expanduser().resolve(),
        embedding_model=embedding_model.expanduser().resolve(),
        data_root=(REPO / "configs/scienceworld").resolve(),
        output_dir=run_root.with_name(run_root.name + "-transport"),
        runtime=runtime,
    )
    return RunConfig.model_validate(document)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True, choices=SIZES)
    parser.add_argument("--seed", required=True, type=int, choices=(42, 43, 44))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--embedding-model", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument(
        "--python", type=Path, help="policy and MemRL Python; defaults to this Python"
    )
    parser.add_argument("--sft-python", type=Path, help="SFT Python; defaults to the policy Python")
    parser.add_argument("--extra-pythonpath", type=Path, action="append", default=[])
    parser.add_argument("--java-home", type=Path)
    for name in ("policy-base-port", "nccl-base-port", "embedding-port", "sft-master-port"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--scienceworld-jar", type=Path)
    parser.add_argument(
        "--run", action="store_true", help="execute; omitted prints the real plan only"
    )
    args = parser.parse_args(argv)
    run_root = args.run_root.expanduser().resolve()
    python = args.python.expanduser().absolute() if args.python else Path(sys.executable)
    sft_python = args.sft_python.expanduser().absolute() if args.sft_python else python
    config = formal_config(
        args.size,
        model=args.model,
        embedding_model=args.embedding_model,
        run_root=run_root,
        python=python,
        sft_python=sft_python,
        policy_base_port=args.policy_base_port,
        nccl_base_port=args.nccl_base_port,
        embedding_port=args.embedding_port,
        sft_master_port=args.sft_master_port,
    )

    def execute(runtime_config: Path) -> int:
        return run_memdist(formal_arguments(
            config, runtime_config, run_root=run_root, seed=args.seed,
            jar=args.scienceworld_jar, run=args.run,
        ))

    if args.run:
        if run_root.exists():
            parser.error(f"run root already exists: {run_root}")
        configure_environment(extra_pythonpath=tuple(args.extra_pythonpath), java_home=args.java_home)
        return execute(prepare_runtime(config))
    with TemporaryDirectory(prefix="scienceworld-formal-plan-") as temporary:
        path = Path(temporary) / "config.json"
        path.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return execute(path)


if __name__ == "__main__":
    raise SystemExit(main())
