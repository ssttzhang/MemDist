"""Reuse the declared ScienceWorld data roles as MemDist outer batches.

An outer batch is sampled once and stays fixed for every inner discovery call.
The input is an ordinary catalogue/selection document, not a new hash contract.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from memdist.benchmarks.scienceworld.environment import resolve_case
from memdist.benchmarks.scienceworld.runtime import ScienceWorldTaskCase


@dataclass(frozen=True)
class ScienceWorldSelection:
    train: tuple[ScienceWorldTaskCase, ...]
    control: tuple[ScienceWorldTaskCase, ...]
    test: tuple[ScienceWorldTaskCase, ...]
    discovery_batches: tuple[tuple[str, ...], ...]

    @property
    def cases_by_id(self) -> dict[str, ScienceWorldTaskCase]:
        return {case.case_id: case for case in (*self.train, *self.control, *self.test)}


def load_selection(path: Path) -> ScienceWorldSelection:
    document = json.loads(path.read_text())
    identities = document["identities"]

    def cases(key: str, role: str) -> tuple[ScienceWorldTaskCase, ...]:
        result = []
        for row in identities[key]:
            real = resolve_case(row["case_id"])
            if row["task_name"] != real.task_name or row["variation_id"] != real.variation_id:
                raise ValueError("ScienceWorld selected identity differs from real catalogue")
            result.append(ScienceWorldTaskCase(**vars(real), split=role))
        if len({case.case_id for case in result}) != len(result):
            raise ValueError("duplicate ScienceWorld identity within data role")
        return tuple(result)

    train = cases("discovery", "train")
    control = cases("control", "control")
    test = cases("official_test", "test")
    if (len(train), len(control), len(test)) != (1931, 128, 200):
        raise ValueError("ScienceWorld selection must retain train1931/control128/test200")
    ids = [{case.case_id for case in group} for group in (train, control, test)]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError("ScienceWorld case leaked across data roles")
    matrix = tuple(tuple(row) for row in document["discovery_schedule"]["per_epoch_case_ids"])
    if len(matrix) != 10:
        raise ValueError("ScienceWorld requires ten declared outer batches")
    for row in matrix:
        if len(row) != 512 or len(set(row)) != 512 or not set(row) <= ids[0]:
            raise ValueError("each ScienceWorld outer must have 512 unique train-only cases")
    return ScienceWorldSelection(train, control, test, matrix)
