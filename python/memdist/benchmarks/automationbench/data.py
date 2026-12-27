"""Load the existing task-name split and select explicit diagnostic panels."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AutomationBenchSplit:
    train: tuple[str, ...]
    valid: tuple[str, ...]
    test: tuple[str, ...]


@dataclass(frozen=True)
class AutomationBenchSelection:
    discovery_batches: tuple[tuple[str, ...], ...]
    control_panel: tuple[str, ...]
    test_panel: tuple[str, ...]
    train_case_ids: tuple[str, ...]


def load_split(path: Path) -> AutomationBenchSplit:
    """Keep native task names; example_id is not unique in the upstream data."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("split_unit") != "task_name":
        raise ValueError("AutomationBench split must use task_name")
    panels = []
    for role, size in (("train", 600), ("valid", 100), ("test", 100)):
        rows = document["splits"][role]
        values = tuple(row["task_id"] for row in rows)
        if len(values) != size or any(not isinstance(v, str) or not v for v in values):
            raise ValueError(f"AutomationBench {role} must contain {size} task names")
        if len(set(values)) != len(values):
            raise ValueError(f"AutomationBench {role} repeats task names")
        panels.append(values)
    if len(set().union(*map(set, panels))) != sum(map(len, panels)):
        raise ValueError("AutomationBench split roles overlap")
    if sum(name.startswith("simple.") for name in panels[0]) != 200 or any(
        name.startswith("simple.") for name in (*panels[1], *panels[2])
    ):
        raise ValueError("all 200 simple tasks must occur in train only")
    return AutomationBenchSplit(*panels)


def select_cases(
    split: AutomationBenchSplit,
    *,
    max_outers: int,
    train_per_outer: int,
    control_size: int | None = None,
    seed: int = 42,
) -> AutomationBenchSelection:
    """Resample train per outer; choose one fixed Valid subset, never touch Test."""
    if max_outers < 1 or not 1 <= train_per_outer <= len(split.train):
        raise ValueError("discovery requires positive outers and a train-sized batch")
    control_size = len(split.valid) if control_size is None else control_size
    if not 1 <= control_size <= len(split.valid):
        raise ValueError("control_size must be between one and the Valid pool size")
    batches = tuple(
        tuple(random.Random(seed + outer).sample(split.train, train_per_outer))
        for outer in range(max_outers)
    )
    control = (
        split.valid if control_size == len(split.valid)
        else tuple(random.Random(seed).sample(split.valid, control_size))
    )
    return AutomationBenchSelection(batches, control, split.test, split.train)
