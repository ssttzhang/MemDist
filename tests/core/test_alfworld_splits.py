from collections import Counter
from pathlib import Path

from memdist.benchmarks.alfworld.families import task_family
from memdist.benchmarks.alfworld.passk import stratified_training_sample
from memdist.benchmarks.alfworld.splits import load_case_selection


def test_alfworld_wrapper_owns_all_three_case_roles(alfworld_manifest: Path) -> None:
    selection = load_case_selection(alfworld_manifest)

    assert len(selection.discovery_batches) == 10
    assert all(len(batch) == 512 for batch in selection.discovery_batches)
    assert len(selection.training_pool) == 3553
    assert len(selection.development_panel) == 140
    assert len(selection.test_cases) == 134
    assert len(set(selection.training_pool)) == len(selection.training_pool)
    assert all(case.startswith("alfworld:train:") for case in selection.training_pool)
    assert all(case.startswith("alfworld:train:") for case in selection.discovery_batches[0])
    assert all(case.startswith("alfworld:valid_seen:") for case in selection.development_panel)
    assert all(case.startswith("alfworld:valid_unseen:") for case in selection.test_cases)


def test_alfworld_discovery_batches_are_deterministic_and_family_proportional(
    alfworld_manifest: Path,
) -> None:
    selection = load_case_selection(alfworld_manifest)
    assert selection == load_case_selection(alfworld_manifest)
    assert Counter(map(task_family, selection.discovery_batches[0])) == {
        "look_at_obj": 44,
        "pick_and_place": 114,
        "pick_clean_then_place": 94,
        "pick_cool_then_place": 77,
        "pick_heat_then_place": 66,
        "pick_two_obj": 117,
    }


def test_passk_canary_is_train_only_deterministic_and_family_proportional(
    alfworld_manifest: Path,
) -> None:
    selection = load_case_selection(alfworld_manifest)
    first = stratified_training_sample(selection.training_pool, limit=128, seed=42)
    second = stratified_training_sample(selection.training_pool, limit=128, seed=42)

    assert first == second
    assert len(first) == len(set(first)) == 128
    assert set(first) <= set(selection.training_pool)
    assert Counter(map(task_family, first)) == {
        "look_at_obj": 11,
        "pick_and_place": 29,
        "pick_clean_then_place": 23,
        "pick_cool_then_place": 19,
        "pick_heat_then_place": 17,
        "pick_two_obj": 29,
    }
