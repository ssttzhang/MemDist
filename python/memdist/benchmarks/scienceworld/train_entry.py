#!/usr/bin/env python3
"""Run the production launcher with only its trainer entry replaced."""
from __future__ import annotations
from collections.abc import Callable, Mapping
from pathlib import Path

_PRODUCTION_TRAINERS = {"memdist.sft.trainer", "memdist.sft.qwen35_moe_dcp_resume"}

def replace_trainer_entry(command: list[str], trainer: Path) -> list[str]:
    matches = [i for i, value in enumerate(command) if value in _PRODUCTION_TRAINERS]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one production trainer entry, found {len(matches)}")
    index = matches[0]
    if index < 1 or command[index - 1] != "-m":
        raise ValueError("production trainer was not a Python module entry")
    return [*command[:index - 1], str(trainer), *command[index + 1:]]

def private_training_command(production: Callable[..., list[str]], environment: Mapping[str, str], *, dry_run: bool = False) -> list[str]:
    return replace_trainer_entry(production(environment, dry_run=dry_run), Path(__file__).with_name("trainer_entry.py"))

def main() -> int:
    from memdist.runtime import train
    production = train.training_command
    train.training_command = lambda environment, dry_run=False: private_training_command(production, environment, dry_run=dry_run)
    result = train.main()
    return 0 if result is None else int(result)

if __name__ == "__main__":
    raise SystemExit(main())
