"""Frozen WebShop A/B/C MemRL experiment factors."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, field_validator, model_validator

from memrl.domain.base import JsonValue, StrictModel
from memrl.memory.injector import FixedTemplateInjector
from memrl.memory.learner import (
    MonteCarloUtilityUpdater,
    NoOpCreditPolicy,
    NoOpUtilityUpdater,
    UniformInjectedCreditPolicy,
)
from memrl.memory.profiles import (
    PROFILE_A_ID,
    PROFILE_B_ID,
    PROFILE_C_ID,
    PROFILE_GROUP_B_ID,
    PROFILE_GROUP_C_ID,
)
from memrl.memory.recall import GroupAwareSimilarityRecallPolicy
from memrl.memory.selection import (
    GroupAwareMemRLValueSelectionPolicy,
    SimilarityTopKSelectionPolicy,
)
from memrl.memory.webshop_former import WebShopEvidenceFormer
from memrl.tasks.webshop import WebShopPromptContract

WEBSHOP_TOP_K1 = 5
WEBSHOP_TOP_K2 = 3
WEBSHOP_SELECTION_DELTA = math.nextafter(-1.0, -math.inf)
WEBSHOP_MIN_COMBINED_SCORE = 0.0
WEBSHOP_Q_INIT = 0.0
WEBSHOP_ALPHA = 0.3
WEBSHOP_LAMBDA = 0.5
WEBSHOP_INJECTION_MAX_TOKENS = 8_000
WEBSHOP_SUCCESS_REWARD = 1.0
WEBSHOP_FAILURE_REWARD = -1.0

WEBSHOP_ALLOWED_ARM_DIFFERENCES = [
    "memory.profile_id",
    "memory.recall.*",
    "memory.selection.*",
    "memory.injector.*",
    "memory.credit.*",
    "memory.utility.*",
]


class WebShopExperimentSpec(StrictModel):
    experiment_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    rollout_sampling_seed: int | None = Field(default=None, ge=0)
    epochs: int = Field(gt=0)
    replicates: int = Field(default=1, gt=0)
    arms: list[Literal["A", "B", "C"]] = Field(min_length=1)
    schedule_mode: Literal["interleaved"] = "interleaved"
    random_tape_contract: Literal["case_paired_v1"] = "case_paired_v1"
    episode_batch_size: int = Field(default=1, gt=0)

    @field_validator("arms")
    @classmethod
    def _arms_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("WebShop experiment arms must be unique")
        return value


class WebShopResourceSpec(StrictModel):
    deployment_id: str = Field(min_length=1)
    deployment_pool_ids: list[str] = Field(min_length=1)
    reflection_deployment_id: str | None = None
    replica_capacity: int = Field(default=1, gt=0)
    embedding_deployment_id: str = Field(min_length=1)
    budget_profile_id: str = Field(min_length=1)
    model_artifact_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def _deployment_pool_is_consistent(self) -> WebShopResourceSpec:
        if len(self.deployment_pool_ids) != len(set(self.deployment_pool_ids)):
            raise ValueError("WebShop deployment_pool_ids must be unique")
        if self.deployment_pool_ids[0] != self.deployment_id:
            raise ValueError("WebShop deployment_id must be the first pool deployment")
        return self


class WebShopDatasetSpec(StrictModel):
    """Explicit canonical catalog indices for train, valid and test."""

    train_case_indices: list[int]
    valid_case_indices: list[int] = Field(default_factory=list)
    test_case_indices: list[int] = Field(default_factory=list)
    test_count: Literal[500] = 500

    @model_validator(mode="after")
    def _indices_match_the_split(self) -> WebShopDatasetSpec:
        groups = (self.train_case_indices, self.valid_case_indices, self.test_case_indices)
        if not any(groups):
            raise ValueError("WebShop dataset must select at least one case")
        if any(len(group) != len(set(group)) for group in groups):
            raise ValueError("WebShop case indices must be unique within each split")
        if any(
            set(groups[left]) & set(groups[right]) for left in range(3) for right in range(left)
        ):
            raise ValueError("WebShop train, valid and test indices must be disjoint")
        if any(index < 0 for group in groups for index in group):
            raise ValueError("WebShop case indices must be non-negative")
        return self

    def ordered_indices(self) -> list[int]:
        return [*self.train_case_indices, *self.valid_case_indices, *self.test_case_indices]

    def case_splits(self) -> dict[int, Literal["train", "valid", "test"]]:
        return {
            **dict.fromkeys(self.train_case_indices, "train"),
            **dict.fromkeys(self.valid_case_indices, "valid"),
            **dict.fromkeys(self.test_case_indices, "test"),
        }


class WebShopRuntimeSpec(StrictModel):
    max_steps: int = Field(default=15, gt=0)
    history_turns: int = Field(default=2, ge=0)
    action_max_output_tokens: int = Field(default=512, gt=0)
    train_temperature: float = Field(default=0.4, ge=0.0, le=2.0, allow_inf_nan=False)
    test_temperature: float = Field(default=0.4, ge=0.0, le=2.0, allow_inf_nan=False)
    thinking_enabled: bool = False
    reflection_thinking_enabled: bool = False
    prompt_contract: WebShopPromptContract
    memory_access: Literal["split", "none", "read_only", "read_write"] = "split"


class WebShopMemorySpec(StrictModel):
    top_k1: int = Field(default=WEBSHOP_TOP_K1, gt=0)
    top_k2: int = Field(default=WEBSHOP_TOP_K2, gt=0)
    recall_min_similarity: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    q_init: float = Field(default=WEBSHOP_Q_INIT, allow_inf_nan=False)
    alpha: float = Field(default=WEBSHOP_ALPHA, ge=0.0, le=1.0, allow_inf_nan=False)
    lambda_weight: float = Field(default=WEBSHOP_LAMBDA, ge=0.0, le=1.0, allow_inf_nan=False)
    injection_max_tokens: int = Field(default=WEBSHOP_INJECTION_MAX_TOKENS, gt=0)
    success_reward: float = Field(default=WEBSHOP_SUCCESS_REWARD, allow_inf_nan=False)
    failure_reward: float = Field(default=WEBSHOP_FAILURE_REWARD, allow_inf_nan=False)

    @model_validator(mode="after")
    def _coherent(self) -> WebShopMemorySpec:
        if self.top_k2 > self.top_k1:
            raise ValueError("WebShop memory top_k2 must not exceed top_k1")
        if self.success_reward <= self.failure_reward:
            raise ValueError("WebShop success_reward must exceed failure_reward")
        return self


class WebShopExperimentYaml(StrictModel):
    config_schema: Literal["webshop_memrl_experiment/v1"]
    experiment: WebShopExperimentSpec
    resources: WebShopResourceSpec
    dataset: WebShopDatasetSpec
    runtime: WebShopRuntimeSpec
    memory: WebShopMemorySpec


DEFAULT_WEBSHOP_MEMORY = WebShopMemorySpec()


def _former(
    prompt_contract: str, *, reflection_thinking_enabled: bool = False
) -> dict[str, JsonValue]:
    return {
        "component_id": WebShopEvidenceFormer.component_id,
        "prompt_contract": prompt_contract,
        "reflection": {
            "mode": "llm",
            "model_source": WebShopEvidenceFormer.reflection_model_source,
            "prompt_id": WebShopEvidenceFormer.reflection_prompt_id,
            "thinking_enabled": reflection_thinking_enabled,
        },
    }


def _recall_threshold(params: WebShopMemorySpec) -> float | None:
    threshold = params.recall_min_similarity
    return None if threshold is None else math.nextafter(threshold, math.inf)


def _selection_delta(params: WebShopMemorySpec) -> float:
    threshold = params.recall_min_similarity
    return WEBSHOP_SELECTION_DELTA if threshold is None else threshold


def webshop_memory_config(
    profile_id: str,
    params: WebShopMemorySpec = DEFAULT_WEBSHOP_MEMORY,
    *,
    prompt_contract: str = "plain_thought_action_v1",
    reflection_thinking_enabled: bool = False,
) -> dict[str, JsonValue]:
    """Return the complete frozen WebShop Memory config for arm A, B or C."""
    if profile_id == PROFILE_A_ID:
        return {
            "profile_id": PROFILE_A_ID,
            "former": _former(
                prompt_contract,
                reflection_thinking_enabled=reflection_thinking_enabled,
            ),
        }
    common: dict[str, JsonValue] = {
        "recall": {
            "component_id": GroupAwareSimilarityRecallPolicy.component_id,
            "top_k_groups": params.top_k1,
            "min_similarity": _recall_threshold(params),
            "group_by": "provenance_instance",
        },
        "injector": {
            "component_id": FixedTemplateInjector.component_id,
            "max_tokens": params.injection_max_tokens,
            "require_all_selected": True,
        },
        "former": _former(
            prompt_contract,
            reflection_thinking_enabled=reflection_thinking_enabled,
        ),
    }
    if profile_id == PROFILE_B_ID:
        return {
            "profile_id": PROFILE_GROUP_B_ID,
            **common,
            "selection": {
                "component_id": SimilarityTopKSelectionPolicy.component_id,
                "top_k": params.top_k2,
            },
            "credit": {"component_id": NoOpCreditPolicy.component_id},
            "utility": {"component_id": NoOpUtilityUpdater.component_id},
        }
    if profile_id == PROFILE_C_ID:
        return {
            "profile_id": PROFILE_GROUP_C_ID,
            **common,
            "selection": {
                "component_id": GroupAwareMemRLValueSelectionPolicy.component_id,
                "delta": _selection_delta(params),
                "top_k1": params.top_k1,
                "top_k2": params.top_k2,
                "lambda_": params.lambda_weight,
                "default_utility": params.q_init,
                "min_combined_score": WEBSHOP_MIN_COMBINED_SCORE,
                "max_per_group": 1,
            },
            "credit": {
                "component_id": UniformInjectedCreditPolicy.component_id,
                "success_reward": params.success_reward,
                "failure_reward": params.failure_reward,
                "reward_source": "task_score_linear",
            },
            "utility": {
                "component_id": MonteCarloUtilityUpdater.component_id,
                "alpha": params.alpha,
                "initial_value": params.q_init,
            },
        }
    raise ValueError(f"unsupported WebShop memory profile: {profile_id!r}")
