"""Shared fixtures for the environment-independent MemDist core tests.

The core must be testable without ALFWorld, WebShop, MemRL, a GPU or any
network access, so these fixtures provide a fully synthetic benchmark whose
sizes and families are configurable per test.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from memdist.contracts import CaseOutcomes, RolloutBatch

_ALFWORLD_FAMILY_PREFIXES = {
    "look_at_obj": "look_at_obj_in_light-",
    "pick_and_place": "pick_and_place_simple-",
    "pick_clean_then_place": "pick_clean_then_place_in_recep-",
    "pick_cool_then_place": "pick_cool_then_place_in_recep-",
    "pick_heat_then_place": "pick_heat_then_place_in_recep-",
    "pick_two_obj": "pick_two_obj_and_place-",
}

_ALFWORLD_ROLE_COUNTS = {
    "train": {
        "look_at_obj": 308,
        "pick_and_place": 790,
        "pick_clean_then_place": 650,
        "pick_cool_then_place": 533,
        "pick_heat_then_place": 459,
        "pick_two_obj": 813,
    },
    "development_control": {
        "look_at_obj": 13,
        "pick_and_place": 35,
        "pick_clean_then_place": 27,
        "pick_cool_then_place": 25,
        "pick_heat_then_place": 16,
        "pick_two_obj": 24,
    },
    "sealed_unseen": {
        "look_at_obj": 18,
        "pick_and_place": 24,
        "pick_clean_then_place": 31,
        "pick_cool_then_place": 21,
        "pick_heat_then_place": 23,
        "pick_two_obj": 17,
    },
}

_ALFWORLD_ROLE_SPLITS = {
    "train": "train",
    "development_control": "valid_seen",
    "sealed_unseen": "valid_unseen",
}


@dataclass(frozen=True)
class FakeBenchmarkAdapter:
    """A synthetic benchmark that satisfies :class:`BenchmarkAdapter`.

    Defaults mirror the ALFWorld shape so that a test can exercise the real
    140/134 arithmetic without importing anything ALFWorld-specific, but every
    size is overridable to prove the core does not depend on those numbers.
    """

    suite_id: str = "fake"
    teacher_headroom_denominator: int = 10
    student_headroom_denominator: int = 20
    memory_prune_fraction: float = 0.2
    discovery_size: int = 16
    control_size: int = 8

    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        return tuple(
            f"fake:train:{data_index:02d}:{index:04d}" for index in range(self.discovery_size)
        )

    def development_cases(self) -> tuple[str, ...]:
        return tuple(f"fake:valid:{index:04d}" for index in range(self.control_size))

    def test_cases(self) -> tuple[str, ...]:
        return tuple(f"fake:test:{index:04d}" for index in range(5))

    def rollout(self, *, model_id, case_ids, memory_access, purpose) -> RolloutBatch:
        outcomes = CaseOutcomes(case_ids=tuple(case_ids), passed=(True,) * len(case_ids))
        return RolloutBatch(outcomes=outcomes, metrics={"purpose": purpose})

    def to_sft_examples(self, trajectories):
        return tuple(trajectories)

    def carry_memory(self, carry):
        return None


def make_outcomes(
    passed: Sequence[bool],
    *,
    prefix: str = "fake:development_control",
) -> CaseOutcomes:
    """Build an ordered panel of per-case outcomes."""

    case_ids = tuple(f"{prefix}:{index:04d}" for index in range(len(passed)))
    return CaseOutcomes(
        case_ids=case_ids,
        passed=tuple(passed),
    )


def paired_panels(
    *,
    cases: int,
    both_success: int,
    base_only: int,
    candidate_only: int,
) -> tuple[CaseOutcomes, CaseOutcomes]:
    """Build two panels realising an exact paired contingency table."""

    both_fail = cases - both_success - base_only - candidate_only
    if both_fail < 0:
        raise ValueError("paired cells exceed the panel size")
    base_flags = [True] * both_success + [True] * base_only
    base_flags += [False] * candidate_only + [False] * both_fail
    candidate_flags = [True] * both_success + [False] * base_only
    candidate_flags += [True] * candidate_only + [False] * both_fail
    base = make_outcomes(base_flags)
    candidate = CaseOutcomes(case_ids=base.case_ids, passed=tuple(candidate_flags))
    return base, candidate


@pytest.fixture
def fake_adapter() -> FakeBenchmarkAdapter:
    return FakeBenchmarkAdapter()


@pytest.fixture
def alfworld_manifest(tmp_path: Path) -> Path:
    """Build a portable manifest with the official split and family sizes."""

    assignments: list[dict[str, str]] = []
    for role, family_counts in _ALFWORLD_ROLE_COUNTS.items():
        split = _ALFWORLD_ROLE_SPLITS[role]
        for family, count in family_counts.items():
            prefix = _ALFWORLD_FAMILY_PREFIXES[family]
            assignments.extend(
                {
                    "case_id": (
                        f"alfworld:{split}:{prefix}object-receptacle-{index:04d}/"
                        f"trial_T{index:04d}"
                    ),
                    "role": role,
                    "task_family": family,
                }
                for index in range(count)
            )
    path = tmp_path / "alfworld-control-manifest.json"
    path.write_text(json.dumps({"assignments": assignments}), encoding="utf-8")
    return path
