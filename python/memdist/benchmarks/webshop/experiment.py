"""Build one formal WebShop MemRL batch for the campaign."""

from __future__ import annotations

from dataclasses import dataclass

from memdist.benchmarks.evaluation import EVALUATION_REPLICATES
from memdist.contracts import MemoryAccess, RolloutPurpose
from memdist.contracts.base import RECORD_NAMESPACE
from memrl.tasks.webshop import WebShopPromptContract


@dataclass(frozen=True)
class WebshopInfrastructure:
    deployment_id: str
    deployment_pool_ids: tuple[str, ...]
    embedding_deployment_id: str
    budget_profile_id: str
    replica_capacity: int = 8
    episode_batch_size: int = 64


@dataclass(frozen=True)
class WebshopDynamicMemory:
    """Opt-in confidence thresholds for variable 0--5 Memory injection."""

    max_count: int = 5
    min_similarity: float | None = 0.90
    score_margin: float = 1.0
    min_selected_count: int = 1

    def __post_init__(self) -> None:
        if not 1 <= self.max_count <= 5:
            raise ValueError("max_count must be between 1 and 5")
        if self.min_similarity is not None and not -1.0 <= self.min_similarity <= 1.0:
            raise ValueError("min_similarity must be between -1 and 1")
        if self.score_margin < 0.0:
            raise ValueError("score_margin must be non-negative")
        if not 1 <= self.min_selected_count <= self.max_count:
            raise ValueError("min_selected_count must be between 1 and max_count")


def _case(case_id: str) -> tuple[str, int]:
    suite, split, index = case_id.split(":")
    if suite != "webshop" or split not in {"train", "valid", "test"}:
        raise ValueError(f"malformed WebShop case ID: {case_id}")
    return split, int(index)


@dataclass(frozen=True)
class WebshopExperimentBuilder:
    infrastructure: WebshopInfrastructure
    max_steps: int = 30
    dynamic_memory: WebshopDynamicMemory | None = None
    prompt_contract: WebShopPromptContract = "plain_thought_action_v1"
    thinking_enabled: bool = False
    reflection_thinking_enabled: bool = False
    action_max_output_tokens: int = 512
    evaluation_replicates: int = EVALUATION_REPLICATES

    def __post_init__(self) -> None:
        if self.evaluation_replicates <= 0:
            raise ValueError("evaluation_replicates must be positive")
        if self.action_max_output_tokens <= 0:
            raise ValueError("action_max_output_tokens must be positive")

    def __call__(
        self,
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
        batch_id: str,
    ) -> dict[str, object]:
        grouped: dict[str, list[int]] = {"train": [], "valid": [], "test": []}
        for case_id in case_ids:
            split, index = _case(case_id)
            grouped[split].append(index)
        arm = "A" if memory_access == "none" else "C"
        infra = self.infrastructure
        document: dict[str, object] = {
            "config_schema": "webshop_memrl_experiment/v1",
            "experiment": {
                "experiment_id": f"{RECORD_NAMESPACE}-webshop-{batch_id}",
                "seed": 42,
                "epochs": 1,
                "replicates": (
                    self.evaluation_replicates if purpose in ("teacher", "student", "test") else 1
                ),
                "arms": [arm],
                "schedule_mode": "interleaved",
                "random_tape_contract": "case_paired_v1",
                "episode_batch_size": infra.episode_batch_size,
            },
            "resources": {
                "deployment_id": infra.deployment_id,
                "deployment_pool_ids": list(infra.deployment_pool_ids),
                "replica_capacity": infra.replica_capacity,
                "embedding_deployment_id": infra.embedding_deployment_id,
                "budget_profile_id": infra.budget_profile_id,
                "model_artifact_id": model_id,
            },
            "dataset": {
                "train_case_indices": grouped["train"],
                "valid_case_indices": grouped["valid"],
                "test_case_indices": grouped["test"],
                "test_count": 500,
            },
            "runtime": {
                "max_steps": self.max_steps,
                "history_turns": 2,
                "action_max_output_tokens": self.action_max_output_tokens,
                "train_temperature": 0.4,
                "test_temperature": 0.4,
                "thinking_enabled": self.thinking_enabled,
                "reflection_thinking_enabled": self.reflection_thinking_enabled,
                "prompt_contract": self.prompt_contract,
                "memory_access": memory_access,
            },
            "memory": {
                "top_k1": 5,
                "top_k2": 3,
                "recall_min_similarity": None,
                "q_init": 0.0,
                "alpha": 0.3,
                "lambda_weight": 0.5,
                "injection_max_tokens": 8000,
                "success_reward": 1.0,
                "failure_reward": -1.0,
            },
        }
        if self.dynamic_memory is not None:
            memory = document["memory"]
            assert isinstance(memory, dict)
            memory["top_k2"] = self.dynamic_memory.max_count
            memory["recall_min_similarity"] = self.dynamic_memory.min_similarity
        return document
