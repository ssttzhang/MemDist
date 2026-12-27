#!/usr/bin/env python3
"""Native batch entry with one private prompt/sampling adapter, no SFT hook."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memdist.benchmarks.scienceworld.adaptation import install_inference, purpose_from_args


def __getattr__(name):
    if name == "ScienceWorldTaskSuite":
        from memdist.benchmarks.scienceworld.runtime import ScienceWorldTextSuite
        return ScienceWorldTextSuite
    if name == "ExperimentDeps":
        from memrl.experiment.runner import ExperimentDeps
        return ExperimentDeps
    raise AttributeError(name)


def default_stock_runner():
    from memdist.config import asset_root
    return asset_root() / "scripts/scienceworld/run_memrl_batch.py"


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--stock-runner", type=Path)
    own, forwarded = parser.parse_known_args(argv)
    target = own.stock_runner if own.stock_runner is not None else default_stock_runner()
    if target.resolve() == Path(__file__).resolve():
        raise ValueError("stock batch entry cannot point to its adapter")
    spec = importlib.util.spec_from_file_location("_thought_temp04_stock_batch", target)
    if spec is None or spec.loader is None:
        raise ImportError(target)
    stock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stock)
    # Preserve the standard read-only none-Memory patch applied by the native
    # command-session loader, instead of bypassing it in the nested module.
    for name in ("ScienceWorldTaskSuite", "ExperimentDeps"):
        setattr(stock, name, globals().get(name) or __getattr__(name))
    install_inference(stock, purpose_from_args(forwarded))
    return stock.main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
