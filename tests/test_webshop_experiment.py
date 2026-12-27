"""WebShop formal pilot configuration and A/C factor tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from memrl.memory.profiles import PROFILE_A_ID, PROFILE_B_ID, PROFILE_C_ID
from memrl.tasks.webshop_experiment import (
    WEBSHOP_ALLOWED_ARM_DIFFERENCES,
    WebShopDatasetSpec,
    WebShopRuntimeSpec,
    webshop_memory_config,
)


def test_webshop_b_and_c_share_former_recall_and_injector() -> None:
    arm_b = webshop_memory_config(PROFILE_B_ID)
    arm_c = webshop_memory_config(PROFILE_C_ID)
    assert arm_b["former"] == arm_c["former"]
    assert arm_b["recall"] == arm_c["recall"]
    assert arm_b["injector"] == arm_c["injector"]
    assert arm_c["former"] == {
        "component_id": "webshop_episode_memory_reflection_v1",
        "prompt_contract": "plain_thought_action_v1",
        "reflection": {
            "mode": "llm",
            "model_source": "experiment_model",
            "prompt_id": "webshop_post_episode_reflection_v1",
            "thinking_enabled": False,
        },
    }
    assert set(WEBSHOP_ALLOWED_ARM_DIFFERENCES) == {
        "memory.profile_id",
        "memory.recall.*",
        "memory.selection.*",
        "memory.injector.*",
        "memory.credit.*",
        "memory.utility.*",
    }


def test_webshop_arm_a_uses_the_same_contract_but_discards_memory() -> None:
    arm_a = webshop_memory_config(PROFILE_A_ID)
    assert arm_a == {
        "profile_id": "no_memory_v1",
        "former": {
            "component_id": "webshop_episode_memory_reflection_v1",
            "prompt_contract": "plain_thought_action_v1",
            "reflection": {
                "mode": "llm",
                "model_source": "experiment_model",
                "prompt_id": "webshop_post_episode_reflection_v1",
                "thinking_enabled": False,
            },
        },
    }


def test_split_indices_are_explicit_and_train_first() -> None:
    dataset = WebShopDatasetSpec(train_case_indices=[500, 501], test_case_indices=[0, 1])
    assert dataset.ordered_indices() == [500, 501, 0, 1]
    fixed = WebShopDatasetSpec(train_case_indices=[499], test_case_indices=[500])
    assert fixed.case_splits() == {499: "train", 500: "test"}
    assert WebShopDatasetSpec(train_case_indices=[], test_case_indices=[0]).ordered_indices() == [0]
    assert WebShopDatasetSpec(train_case_indices=[], valid_case_indices=[12]).ordered_indices() == [
        12
    ]
    with pytest.raises(ValidationError, match="at least one case"):
        WebShopDatasetSpec(train_case_indices=[])


def test_fixed_product_split_supports_train_valid_and_test() -> None:
    dataset = WebShopDatasetSpec(
        train_case_indices=[42, 43],
        valid_case_indices=[3],
        test_case_indices=[700],
    )
    assert dataset.ordered_indices() == [42, 43, 3, 700]
    assert dataset.case_splits() == {
        42: "train",
        43: "train",
        3: "valid",
        700: "test",
    }


def test_runtime_can_freeze_memory_on_train_cases() -> None:
    runtime = WebShopRuntimeSpec(
        prompt_contract="plain_thought_action_v1",
        memory_access="read_only",
    )
    assert runtime.memory_access == "read_only"
    assert runtime.train_temperature == 0.4


def test_webshop_c_uses_continuous_credit_and_optional_memory_selection() -> None:
    arm_c = webshop_memory_config(PROFILE_C_ID)
    assert arm_c["credit"]["reward_source"] == "task_score_linear"  # type: ignore[index]
    assert arm_c["selection"]["min_combined_score"] == 0.0  # type: ignore[index]
    assert arm_c["selection"]["max_per_group"] == 1  # type: ignore[index]
    assert arm_c["recall"]["group_by"] == "provenance_instance"  # type: ignore[index]
