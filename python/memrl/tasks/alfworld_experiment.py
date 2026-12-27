"""Frozen ALFWorld MemRL A/B/C experiment factors."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, field_validator, model_validator

from memrl.domain.base import JsonValue, StrictModel
from memrl.memory.alfworld_former import ALFWorldEvidenceFormer, ALFWorldHybridEvidenceFormer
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
from memrl.memory.recall import GroupAwareSimilarityRecallPolicy, SimilarityRecallPolicy
from memrl.memory.selection import (
    GroupAwareMemRLValueSelectionPolicy,
    MemRLValueSelectionPolicy,
    SimilarityTopKSelectionPolicy,
)
from memrl.tasks.alfworld import ALFWorldTaskFamily

ALFWORLD_TOP_K1 = 5
ALFWORLD_TOP_K2 = 3
ALFWORLD_RECALL_MIN_SIMILARITY: float | None = None
# Selection uses a strict ``similarity > delta`` comparison. Put the disabled
# sentinel one representable float below cosine's mathematical minimum so an
# exact -1.0 score is still retained.
ALFWORLD_SELECTION_DELTA = math.nextafter(-1.0, -math.inf)
ALFWORLD_Q_INIT = 0.0
ALFWORLD_ALPHA = 0.3
ALFWORLD_LAMBDA = 0.5
ALFWORLD_INJECTION_MAX_TOKENS = 6_000
ALFWORLD_SUCCESS_REWARD = 1.0
ALFWORLD_FAILURE_REWARD = -1.0

ALFWORLD_ALLOWED_ARM_DIFFERENCES = [
    "memory.profile_id",
    "memory.recall.*",
    "memory.selection.*",
    "memory.injector.*",
    "memory.credit.*",
    "memory.utility.*",
]


class ALFWorldExperimentSpec(StrictModel):
    experiment_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    epochs: int = Field(gt=0)
    replicates: int = Field(default=1, gt=0)
    arms: list[Literal["A", "B", "C"]] = Field(min_length=1)
    schedule_mode: Literal["interleaved", "arm_major"] = "interleaved"
    episode_batch_size: int = Field(default=1, gt=0)

    @field_validator("arms")
    @classmethod
    def _arms_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("ALFWorld experiment arms must be unique")
        return value


class ALFWorldResourceSpec(StrictModel):
    deployment_id: str = Field(min_length=1)
    deployment_pool_ids: list[str] = Field(default_factory=list)
    replica_capacity: int = Field(default=10, gt=0)
    embedding_deployment_id: str = Field(min_length=1)
    budget_profile_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def _deployment_pool_is_consistent(self) -> ALFWorldResourceSpec:
        if len(self.deployment_pool_ids) != len(set(self.deployment_pool_ids)):
            raise ValueError("ALFWorld deployment_pool_ids must be unique")
        if self.deployment_pool_ids and self.deployment_pool_ids[0] != self.deployment_id:
            raise ValueError("ALFWorld deployment_id must be the first pool deployment")
        return self


class ALFWorldDatasetSpec(StrictModel):
    split: Literal["train", "valid_seen", "valid_unseen", "train_valid_seen", "all"] = "train"
    case_ids: list[str] = Field(default_factory=list)
    task_families: list[ALFWorldTaskFamily] = Field(default_factory=list)
    limit: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def _explicit_cases_are_not_truncated(self) -> ALFWorldDatasetSpec:
        if len(self.case_ids) != len(set(self.case_ids)):
            raise ValueError("ALFWorld case_ids must be unique")
        if len(self.task_families) != len(set(self.task_families)):
            raise ValueError("ALFWorld dataset.task_families must be unique")
        if self.case_ids and self.limit != 0:
            raise ValueError("ALFWorld dataset.limit must be 0 when case_ids are explicit")
        return self


class ALFWorldRuntimeSpec(StrictModel):
    max_steps: int = Field(default=50, gt=0)
    max_invalid_actions: int = Field(default=0, ge=0)
    history_turns: int = Field(default=5, gt=0)
    action_max_output_tokens: int = Field(default=512, gt=0)
    temperature: float = Field(default=1.0, ge=0.0, le=2.0, allow_inf_nan=False)
    validation_temperature: float = Field(default=0.4, ge=0.0, le=2.0, allow_inf_nan=False)
    thinking_enabled: bool = True
    include_few_shot: Literal[False] = False


class ALFWorldMemorySpec(StrictModel):
    top_k1: int = Field(default=ALFWORLD_TOP_K1, gt=0)
    top_k2: int = Field(default=ALFWORLD_TOP_K2, gt=0)
    recall_min_similarity: float | None = Field(
        default=ALFWORLD_RECALL_MIN_SIMILARITY,
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
    )
    q_init: float = Field(default=ALFWORLD_Q_INIT, allow_inf_nan=False)
    q_init_strategy: Literal["lazy_fixed", "bank_mean"] = "lazy_fixed"
    alpha: float = Field(default=ALFWORLD_ALPHA, ge=0.0, le=1.0, allow_inf_nan=False)
    lambda_weight: float = Field(
        default=ALFWORLD_LAMBDA,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    injection_max_tokens: int = Field(default=ALFWORLD_INJECTION_MAX_TOKENS, gt=0)
    success_reward: float = Field(default=ALFWORLD_SUCCESS_REWARD, allow_inf_nan=False)
    failure_reward: float = Field(default=ALFWORLD_FAILURE_REWARD, allow_inf_nan=False)
    reflection_thinking_enabled: bool = False

    @model_validator(mode="after")
    def _selection_and_rewards_are_coherent(self) -> ALFWorldMemorySpec:
        if self.top_k2 > self.top_k1:
            raise ValueError("ALFWorld memory top_k2 must not exceed top_k1")
        if self.success_reward <= self.failure_reward:
            raise ValueError("ALFWorld success_reward must exceed failure_reward")
        return self


class ALFWorldExperimentYaml(StrictModel):
    config_schema: Literal["alfworld_memrl_experiment/v1"]
    experiment: ALFWorldExperimentSpec
    resources: ALFWorldResourceSpec
    dataset: ALFWorldDatasetSpec
    runtime: ALFWorldRuntimeSpec
    memory: ALFWorldMemorySpec


class ALFWorldHybridRuntimeSpec(ALFWorldRuntimeSpec):
    """Frozen policy factors for the formal hybrid prompt contract."""

    max_invalid_actions: Literal[0] = 0
    history_turns: Literal[5] = 5
    action_max_output_tokens: Literal[512] = 512
    temperature: Literal[1.0] = 1.0
    validation_temperature: Literal[0.4] = 0.4
    thinking_enabled: Literal[False] = False
    prompt_contract: Literal["hybrid_seed_system_memory_v1"]


class ALFWorldHybridExperimentSpec(ALFWorldExperimentSpec):
    """Require one paired random tape across formal A/C and student audits."""

    random_tape_contract: Literal["case_paired_v1"] = "case_paired_v1"


class ALFWorldHybridMemorySpec(ALFWorldMemorySpec):
    """Old-v6 Memory scale with the formal top-3 hybrid treatment."""

    top_k1: Literal[5] = 5
    top_k2: Literal[3] = 3
    injection_max_tokens: Literal[6000] = 6000
    reflection_thinking_enabled: Literal[False] = False


class ALFWorldHybridExperimentYaml(StrictModel):
    """Versioned formal hybrid schema; v1 configs retain byte-identical semantics."""

    config_schema: Literal["alfworld_memrl_experiment/v2"]
    experiment: ALFWorldHybridExperimentSpec
    resources: ALFWorldResourceSpec
    dataset: ALFWorldDatasetSpec
    runtime: ALFWorldHybridRuntimeSpec
    memory: ALFWorldHybridMemorySpec


DEFAULT_ALFWORLD_MEMORY = ALFWorldMemorySpec()


def _former(params: ALFWorldMemorySpec) -> dict[str, JsonValue]:
    return {
        "component_id": ALFWorldEvidenceFormer.component_id,
        "reflection": {
            "mode": "llm",
            "model_source": ALFWorldEvidenceFormer.reflection_model_source,
            "prompt_id": ALFWorldEvidenceFormer.reflection_prompt_id,
            "thinking_enabled": params.reflection_thinking_enabled,
        },
    }


def _recall_threshold(params: ALFWorldMemorySpec) -> float | None:
    threshold = params.recall_min_similarity
    return None if threshold is None else math.nextafter(threshold, math.inf)


def _selection_delta(params: ALFWorldMemorySpec) -> float:
    threshold = params.recall_min_similarity
    return ALFWORLD_SELECTION_DELTA if threshold is None else threshold


def _utility_config(params: ALFWorldMemorySpec) -> dict[str, JsonValue]:
    config: dict[str, JsonValue] = {
        "component_id": MonteCarloUtilityUpdater.component_id,
        "alpha": params.alpha,
        "initial_value": params.q_init,
    }
    if params.q_init_strategy != "lazy_fixed":
        config["new_memory_initialization"] = params.q_init_strategy
    return config


def alfworld_memory_config(
    profile_id: str, params: ALFWorldMemorySpec = DEFAULT_ALFWORLD_MEMORY
) -> dict[str, JsonValue]:
    """Return the complete frozen ALFWorld Memory config for arm A, B or C."""
    if profile_id == PROFILE_A_ID:
        return {"profile_id": PROFILE_A_ID, "former": _former(params)}
    common: dict[str, JsonValue] = {
        "recall": {
            "component_id": SimilarityRecallPolicy.component_id,
            "top_k": params.top_k1,
            # Recall uses >= while accepted MemRL gating is strict sim > delta.
            "min_similarity": _recall_threshold(params),
        },
        "injector": {
            "component_id": FixedTemplateInjector.component_id,
            "max_tokens": params.injection_max_tokens,
            "require_all_selected": True,
        },
        "former": _former(params),
    }
    if profile_id == PROFILE_B_ID:
        return {
            "profile_id": PROFILE_B_ID,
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
            "profile_id": PROFILE_C_ID,
            **common,
            "selection": {
                "component_id": MemRLValueSelectionPolicy.component_id,
                "delta": _selection_delta(params),
                "top_k1": params.top_k1,
                "top_k2": params.top_k2,
                "lambda_": params.lambda_weight,
                "default_utility": params.q_init,
            },
            "credit": {
                "component_id": UniformInjectedCreditPolicy.component_id,
                "success_reward": params.success_reward,
                "failure_reward": params.failure_reward,
            },
            "utility": _utility_config(params),
        }
    if profile_id in (PROFILE_GROUP_B_ID, PROFILE_GROUP_C_ID):
        group_common: dict[str, JsonValue] = {
            "recall": {
                "component_id": GroupAwareSimilarityRecallPolicy.component_id,
                "top_k_groups": params.top_k1,
                "min_similarity": _recall_threshold(params),
                # Legacy MemRL first retrieves task-description buckets, then
                # flattens every Memory in those buckets for item-level Q rank.
                "group_by": "searchable_view",
            },
            "injector": {
                "component_id": FixedTemplateInjector.component_id,
                "max_tokens": params.injection_max_tokens,
                "require_all_selected": True,
            },
            "former": _former(params),
        }
        if profile_id == PROFILE_GROUP_B_ID:
            return {
                "profile_id": PROFILE_GROUP_B_ID,
                **group_common,
                "selection": {
                    "component_id": SimilarityTopKSelectionPolicy.component_id,
                    "top_k": params.top_k2,
                },
                "credit": {"component_id": NoOpCreditPolicy.component_id},
                "utility": {"component_id": NoOpUtilityUpdater.component_id},
            }
        return {
            "profile_id": PROFILE_GROUP_C_ID,
            **group_common,
            "selection": {
                "component_id": GroupAwareMemRLValueSelectionPolicy.component_id,
                "delta": _selection_delta(params),
                "top_k1": params.top_k1,
                "top_k2": params.top_k2,
                "lambda_": params.lambda_weight,
                "default_utility": params.q_init,
            },
            "credit": {
                "component_id": UniformInjectedCreditPolicy.component_id,
                "success_reward": params.success_reward,
                "failure_reward": params.failure_reward,
            },
            "utility": _utility_config(params),
        }
    raise ValueError(f"unsupported ALFWorld memory profile: {profile_id!r}")


def alfworld_hybrid_memory_config(
    profile_id: str,
    params: ALFWorldHybridMemorySpec,
) -> dict[str, JsonValue]:
    """Bind the hybrid Former while preserving the established A/B/C policy."""
    config = alfworld_memory_config(profile_id, params)
    config["former"] = {
        "component_id": ALFWorldHybridEvidenceFormer.component_id,
        "reflection": {
            "mode": "llm",
            "model_source": ALFWorldHybridEvidenceFormer.reflection_model_source,
            "prompt_id": ALFWorldHybridEvidenceFormer.reflection_prompt_id,
            "thinking_enabled": False,
        },
    }
    return config
