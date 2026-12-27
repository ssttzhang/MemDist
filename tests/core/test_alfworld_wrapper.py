"""Tests for the benchmark-owned ALFWorld constants and adapter boundary."""

from __future__ import annotations

import pytest

from memdist.benchmarks.alfworld.adapter import (
    CATALOG_SIZE,
    DEVELOPMENT_CASES,
    OFFICIAL_SPLIT_ROLES,
    SUITE_ID,
    TEST_CASES,
    TRAIN_CASES,
    AlfworldAdapter,
)
from memdist.benchmarks.alfworld.execution_binding import (
    HYBRID_COMPONENT_SETS,
    SYSTEM_MEMORY_PREFIX,
    EmbeddingBinding,
    HybridExecutionBinding,
)
from memdist.benchmarks.alfworld.families import (
    CASE_FAMILY_PREFIXES,
    SEALED_TASK_FAMILY_ORDER,
    TASK_FAMILIES,
    task_family,
)
from memdist.contracts import BenchmarkAdapter


def test_adapter_satisfies_the_benchmark_contract() -> None:
    adapter = AlfworldAdapter(
        discovery_batches=(),
        control_panel=(),
        execute=lambda model_id, case_ids, memory_access, purpose: None,  # type: ignore[arg-type,return-value]
        convert_to_sft=tuple,
        apply_memory_carry=lambda carry: None,
    )
    assert isinstance(adapter, BenchmarkAdapter)
    assert adapter.suite_id == SUITE_ID == "alfworld"
    assert adapter.teacher_headroom_denominator == 20
    assert adapter.student_headroom_denominator == 20


def test_wrapper_keeps_its_environment_sizes_outside_the_core() -> None:
    assert (TRAIN_CASES, DEVELOPMENT_CASES, TEST_CASES) == (3553, 140, 134)
    assert CATALOG_SIZE == 3827


def test_wrapper_carries_all_six_task_families() -> None:
    assert len(TASK_FAMILIES) == 6
    assert tuple(sorted(TASK_FAMILIES)) == TASK_FAMILIES
    assert {family for _, family in CASE_FAMILY_PREFIXES} == set(TASK_FAMILIES)


def test_family_order_is_preserved_separately_from_the_sorted_set() -> None:
    assert SEALED_TASK_FAMILY_ORDER == (
        "pick_and_place",
        "look_at_obj",
        "pick_clean_then_place",
        "pick_heat_then_place",
        "pick_cool_then_place",
        "pick_two_obj",
    )
    assert SEALED_TASK_FAMILY_ORDER != TASK_FAMILIES
    assert sorted(SEALED_TASK_FAMILY_ORDER) == list(TASK_FAMILIES)


def test_official_split_roles_cover_every_control_role() -> None:
    assert set(OFFICIAL_SPLIT_ROLES.values()) == {"train", "development_control", "sealed_unseen"}
    assert OFFICIAL_SPLIT_ROLES["valid_seen"] == "development_control"
    assert OFFICIAL_SPLIT_ROLES["valid_unseen"] == "sealed_unseen"


@pytest.mark.parametrize(
    ("case_id", "expected"),
    [
        ("alfworld:valid_seen:look_at_obj_in_light-a/trial_T1", "look_at_obj"),
        ("alfworld:valid_seen:pick_and_place_simple-a/trial_T1", "pick_and_place"),
        (
            "alfworld:valid_seen:pick_clean_then_place_in_recep-a/trial_T1",
            "pick_clean_then_place",
        ),
        (
            "alfworld:valid_seen:pick_cool_then_place_in_recep-a/trial_T1",
            "pick_cool_then_place",
        ),
        (
            "alfworld:valid_seen:pick_heat_then_place_in_recep-a/trial_T1",
            "pick_heat_then_place",
        ),
        ("alfworld:valid_seen:pick_two_obj_and_place-a/trial_T1", "pick_two_obj"),
    ],
)
def test_family_classifier_covers_every_supported_family(case_id: str, expected: str) -> None:
    assert AlfworldAdapter.case_task_family(case_id) == expected
    assert task_family(case_id) == expected


def test_family_classifier_refuses_malformed_or_unknown_cases() -> None:
    with pytest.raises(ValueError, match="malformed ALFWorld case ID"):
        task_family("alfworld:valid_seen")
    with pytest.raises(ValueError, match="unsupported ALFWorld task family"):
        task_family("alfworld:valid_seen:unheard_of_task-Thing/trial_T1")


def test_system_memory_prefix_is_byte_identical_to_the_sealed_literal() -> None:
    """The prefix is prompt identity, so its wording cannot drift."""

    binding = HybridExecutionBinding()
    assert binding.system_memory_prefix == SYSTEM_MEMORY_PREFIX
    assert SYSTEM_MEMORY_PREFIX.endswith("authoritative.\n\n")
    assert "Prior ALFWorld whole-episode experiences follow." in SYSTEM_MEMORY_PREFIX


def test_hybrid_binding_accepts_each_coherent_component_set() -> None:
    for schema, components in HYBRID_COMPONENT_SETS.items():
        bundle, runtime, former, reasoning, grounding = components
        binding = HybridExecutionBinding(
            binding_schema=schema,
            execution_bundle_id=bundle,
            runtime_component_id=runtime,
            former_component_id=former,
            private_reasoning_policy=reasoning,
            transition_grounding=grounding,
        )
        assert binding.binding_schema == schema
        assert binding.random_tape_contract == "case_paired_v1"


def test_hybrid_binding_rejects_components_from_different_versions() -> None:
    with pytest.raises(ValueError, match="belong to different versions"):
        HybridExecutionBinding(
            binding_schema="memdist_hybrid_execution/v1",
            execution_bundle_id="memrl-alfworld-hybrid-react-system-memory-v2",
        )


def test_embedding_binding_rejects_a_mismatched_dimension() -> None:
    digest = "a" * 64
    ok = EmbeddingBinding(registry_entry_sha256=digest, checkpoint_digest=digest)
    assert ok.dimension == 4096

    with pytest.raises(ValueError, match="embedding deployment/model/dimension"):
        EmbeddingBinding(
            deployment_id="qwen3_embedding_06b_h20_local_v1",
            model_id="Qwen3-0.6B-Embedding",
            dimension=4096,
            registry_entry_sha256=digest,
            checkpoint_digest=digest,
        )
