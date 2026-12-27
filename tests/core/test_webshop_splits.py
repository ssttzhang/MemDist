from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

from memdist.benchmarks.webshop.splits import load_case_selection

MANIFEST = Path(
    str(files("memdist.benchmarks.webshop.environment").joinpath("webshop_product_split_seed42_v1.json"))
)


def _catalog() -> list[dict[str, str]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    goals: list[dict[str, str]] = []
    for split in ("train", "valid", "test"):
        spec = manifest["splits"][split]
        asins = spec["asins"]
        goals.extend({"asin": asin} for asin in asins)
        goals.extend({"asin": asins[0]} for _ in range(spec["goal_count"] - len(asins)))
    assert len(goals) == manifest["catalog"]["goal_count"]
    return goals


def _legacy_catalog() -> list[dict[str, str]]:
    """Place 10 sealed-test goals below index 500, matching the real catalog."""

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    test_asins = set(manifest["splits"]["test"]["asins"])
    goals = _catalog()
    test_goals = [goal for goal in goals if goal["asin"] in test_asins]
    other_goals = [goal for goal in goals if goal["asin"] not in test_asins]
    reordered = other_goals[:490] + test_goals[:10] + other_goals[490:] + test_goals[10:]
    assert len(reordered) == len(goals)
    return reordered


def test_fixed_split_feeds_ten_discovery_batches_valid_panel_and_full_test() -> None:
    selection = load_case_selection(MANIFEST, _catalog())

    assert len(selection.discovery_batches) == 10
    assert all(len(batch) == 512 for batch in selection.discovery_batches)
    assert len({case for batch in selection.discovery_batches for case in batch}) == 5120
    assert len(selection.development_panel) == 128
    assert len(set(selection.development_panel)) == 128
    assert len(selection.validation_cases) == 1360
    assert len(set(selection.validation_cases)) == 1360
    assert len(selection.test_cases) == 109
    assert len(set(selection.test_cases)) == 109
    assert all(
        case.startswith("webshop:train:") for batch in selection.discovery_batches for case in batch
    )
    assert all(case.startswith("webshop:valid:") for case in selection.development_panel)
    assert all(case.startswith("webshop:valid:") for case in selection.validation_cases)
    assert all(case.startswith("webshop:test:") for case in selection.test_cases)
    assert selection.development_product_asins == ()
    assert selection.excluded_train_product_asins == ()
    assert all(
        len(case.rsplit(":", maxsplit=1)[1]) == 6
        for batch in selection.discovery_batches
        for case in batch
    )


def test_fixed_selection_is_deterministic() -> None:
    first = load_case_selection(MANIFEST, _catalog())
    second = load_case_selection(MANIFEST, _catalog())
    assert first == second


def test_train_control_is_case_and_product_disjoint_and_never_uses_valid() -> None:
    goals = _catalog()
    selection = load_case_selection(
        MANIFEST,
        goals,
        development_source="train_product_disjoint",
    )

    discovery = {
        case for batch in selection.discovery_batches for case in batch
    }
    control = set(selection.development_panel)
    validation = set(selection.validation_cases)
    test = set(selection.test_cases)
    assert len(discovery) == 5120
    assert len(control) == 128
    assert len(validation) == 1360
    assert len(test) == 109
    assert not discovery & control
    assert not discovery & validation
    assert not control & validation
    assert not test & (discovery | control | validation)
    assert all(case.startswith("webshop:train:") for case in control)
    assert all(case.startswith("webshop:valid:") for case in validation)

    def asin(case_id: str) -> str:
        return goals[int(case_id.rsplit(":", maxsplit=1)[1])]["asin"]

    discovery_asins = {asin(case) for case in discovery}
    control_asins = {asin(case) for case in control}
    assert control_asins == set(selection.development_product_asins)
    excluded_asins = set(selection.excluded_train_product_asins)
    assert control_asins <= excluded_asins
    assert not discovery_asins & excluded_asins


def test_train_control_selection_is_deterministic() -> None:
    goals = _catalog()
    first = load_case_selection(
        MANIFEST,
        goals,
        development_source="train_product_disjoint",
    )
    second = load_case_selection(
        MANIFEST,
        goals,
        development_source="train_product_disjoint",
    )
    assert first == second


def test_legacy_index_split_reserves_sealed_test109() -> None:
    goals = _legacy_catalog()
    selection = load_case_selection(
        MANIFEST,
        goals,
        development_source="legacy_index_test109",
    )

    discovery = {case for batch in selection.discovery_batches for case in batch}
    validation = set(selection.validation_cases)
    test = set(selection.test_cases)
    assert len(discovery) == 5120
    assert len(validation) == 490
    assert len(selection.development_panel) == 128
    assert len(test) == 109
    assert not discovery & validation
    assert not test & (discovery | validation)
    assert all(int(case.rsplit(":", 1)[1]) >= 500 for case in discovery)
    assert all(int(case.rsplit(":", 1)[1]) < 500 for case in validation)

    def asins(cases: set[str]) -> set[str]:
        return {goals[int(case.rsplit(":", 1)[1])]["asin"] for case in cases}

    assert not asins(test) & asins(discovery)
    assert not asins(test) & asins(validation)
