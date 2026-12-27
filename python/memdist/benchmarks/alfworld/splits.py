"""ALFWorld case selection owned by the ALFWorld wrapper."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AlfworldCaseSelection:
    discovery_batches: tuple[tuple[str, ...], ...]
    training_pool: tuple[str, ...]
    development_panel: tuple[str, ...]
    test_cases: tuple[str, ...]


def load_case_selection(
    manifest_path: Path,
    *,
    seed: int = 42,
    outer_count: int = 10,
    discovery_batch_size: int = 512,
) -> AlfworldCaseSelection:
    """Read the official train/valid_seen/valid_unseen case roles.

    Discovery uses proportional per-family sampling.  The core only
    sees the resulting case batches and does not know ALFWorld split names.
    """

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assignments = manifest["assignments"]
    train_by_family: dict[str, list[str]] = defaultdict(list)
    development: list[str] = []
    test: list[str] = []
    for item in assignments:
        role = item["role"]
        case_id = item["case_id"]
        if role == "train":
            train_by_family[item["task_family"]].append(case_id)
        elif role == "development_control":
            development.append(case_id)
        elif role == "sealed_unseen":
            test.append(case_id)

    total = sum(len(cases) for cases in train_by_family.values())
    raw = {
        family: discovery_batch_size * len(cases) / total
        for family, cases in train_by_family.items()
    }
    quotas = {family: math.floor(count) for family, count in raw.items()}
    for family in sorted(raw, key=lambda name: (-(raw[name] - quotas[name]), name))[
        : discovery_batch_size - sum(quotas.values())
    ]:
        quotas[family] += 1

    batches: list[tuple[str, ...]] = []
    for outer in range(outer_count):
        selected: list[str] = []
        for family in sorted(train_by_family):
            ordered = sorted(
                train_by_family[family],
                key=lambda case_id: (
                    hashlib.sha256(f"{seed}:{outer}:{family}:{case_id}".encode()).hexdigest(),
                    case_id,
                ),
            )
            selected.extend(ordered[: quotas[family]])
        batches.append(tuple(sorted(selected)))

    return AlfworldCaseSelection(
        discovery_batches=tuple(batches),
        training_pool=tuple(
            sorted(case_id for cases in train_by_family.values() for case_id in cases)
        ),
        development_panel=tuple(sorted(development)),
        test_cases=tuple(sorted(test)),
    )
