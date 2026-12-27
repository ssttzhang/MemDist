"""Resolve paper recipes in a source checkout or a wheel installation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from memdist.config import RunConfig, asset_root, load_config

BENCHMARKS = ("alfworld", "webshop", "scienceworld", "automationbench")
SIZES = ("9b", "moe", "35b-a3b", "27b")


def profile_path(benchmark: str, size: str) -> Path:
    if benchmark not in BENCHMARKS or size not in SIZES:
        raise ValueError(f"Unknown benchmark or size: {benchmark}, {size}")
    configs = asset_root() / "configs"
    size = "35b-a3b" if size == "moe" else size
    return configs / benchmark / f"qwen35-{size}.yaml"


def add_recipe_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="YAML profile or resolved runtime JSON")
    source.add_argument("--benchmark", choices=BENCHMARKS, help="bundled recipe (requires --size)")
    parser.add_argument("--size", choices=SIZES, help="moe is an alias for 35b-a3b")
    parser.add_argument(
        "--precision",
        choices=("bf16", "fp32"),
        help="SFT parameter storage only. Omit to retain the profile setting.",
    )
    parser.add_argument("--webshop-floor", type=float, help="WebShop AWT teacher score floor")
    for name in ("model", "embedding-model", "data-root", "output-dir", "sft-python"):
        parser.add_argument("--" + name, type=Path)


def resolve_recipe(args: argparse.Namespace) -> RunConfig:
    """Apply only explicit overrides. Revalidate the same config for all CLI actions."""
    path = args.config or profile_path(args.benchmark, args.size)
    config = load_config(path)
    if args.config and not any(
        getattr(args, name) is not None
        for name in (
            "precision",
            "model",
            "embedding_model",
            "data_root",
            "output_dir",
            "sft_python",
            "webshop_floor",
        )
    ):
        return config
    doc = config.model_dump()
    for key in ("model", "embedding_model", "data_root", "output_dir"):
        value = getattr(args, key)
        if value is not None:
            doc[key] = value.expanduser().resolve()
    if args.model is not None and config.automationbench is not None:
        doc["automationbench"]["chat_template"] = doc["model"] / "chat_template.jinja"
    if args.data_root and config.automationbench and not os.environ.get("AUTOMATIONBENCH_PYTHON"):
        worker = doc["automationbench"]["worker_command"]
        if worker[0] == str(config.data_root / ".venv/bin/python"):
            worker[0] = str(doc["data_root"] / ".venv/bin/python")
    if args.sft_python is not None:
        doc["runtime"]["sft_python"] = str(args.sft_python.expanduser().absolute())
    if args.precision:
        doc["runtime"]["sft_parameter_storage_dtype"] = args.precision
    if args.webshop_floor is not None:
        doc["webshop_awt_min_teacher_score"] = args.webshop_floor
    if (
        args.benchmark
        and not args.output_dir
        and not (config.automationbench and os.environ.get("AUTOMATIONBENCH_RUN_ROOT"))
    ):
        dtype = doc["runtime"]["sft_parameter_storage_dtype"]
        out = config.output_dir
        doc["output_dir"] = out.with_name(f"{out.name}-{dtype}")
    return RunConfig.model_validate(doc)
