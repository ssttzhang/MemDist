"""Build one formal ALFWorld MemRL batch for the campaign."""

from __future__ import annotations

from dataclasses import dataclass

from memdist.benchmarks.evaluation import EVALUATION_REPLICATES
from memdist.contracts import MemoryAccess, RolloutPurpose
from memdist.contracts.base import RECORD_NAMESPACE


@dataclass(frozen=True)
class AlfworldInfrastructure:
    deployment_id: str
    deployment_pool_ids: tuple[str, ...]
    embedding_deployment_id: str
    budget_profile_id: str = "alfworld_smoke_v1"
    replica_capacity: int = 8
    episode_batch_size: int = 64


@dataclass(frozen=True)
class AlfworldDynamicMemory:
    """Experimental confidence thresholds for variable 0--5 Memory injection."""

    min_similarity: float
    score_margin: float

    def __post_init__(self) -> None:
        if not -1.0 <= self.min_similarity <= 1.0:
            raise ValueError("min_similarity must be between -1 and 1")
        if self.score_margin < 0.0:
            raise ValueError("score_margin must be non-negative")


@dataclass(frozen=True)
class AlfworldExperimentBuilder:
    infrastructure: AlfworldInfrastructure
    dynamic_memory: AlfworldDynamicMemory | None = None
    experiment_prefix: str = f"{RECORD_NAMESPACE}-alfworld"

    def __call__(
        self,
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
        batch_id: str,
    ) -> dict[str, object]:
        del model_id
        arm = "A" if memory_access == "none" else "C"
        infra = self.infrastructure
        document: dict[str, object] = {
            "config_schema": "alfworld_memrl_experiment/v2",
            "experiment": {
                "experiment_id": f"{self.experiment_prefix}-{batch_id}",
                "seed": 42,
                "epochs": 1,
                "replicates": (
                    EVALUATION_REPLICATES if purpose in ("teacher", "student", "test") else 1
                ),
                "arms": [arm],
                "schedule_mode": "interleaved",
                "episode_batch_size": infra.episode_batch_size,
                "random_tape_contract": "case_paired_v1",
            },
            "resources": {
                "deployment_id": infra.deployment_id,
                "deployment_pool_ids": list(infra.deployment_pool_ids),
                "replica_capacity": infra.replica_capacity,
                "embedding_deployment_id": infra.embedding_deployment_id,
                "budget_profile_id": infra.budget_profile_id,
            },
            "dataset": {
                "split": "all",
                "case_ids": list(case_ids),
                "task_families": [],
                "limit": 0,
            },
            "runtime": {
                "max_steps": 30,
                "max_invalid_actions": 0,
                "history_turns": 5,
                "action_max_output_tokens": 512,
                "temperature": 1.0,
                "validation_temperature": 0.4,
                "thinking_enabled": False,
                "include_few_shot": False,
                "prompt_contract": "hybrid_seed_system_memory_v1",
            },
            "memory": {
                "top_k1": 5,
                "top_k2": 3,
                "recall_min_similarity": None,
                "q_init": 0.0,
                "q_init_strategy": "lazy_fixed",
                "alpha": 0.3,
                "lambda_weight": 0.5,
                "injection_max_tokens": 6000,
                "success_reward": 1.0,
                "failure_reward": -1.0,
                "reflection_thinking_enabled": False,
            },
        }
        if self.dynamic_memory is not None:
            memory = document["memory"]
            assert isinstance(memory, dict)
            memory["top_k2"] = 5
            memory["recall_min_similarity"] = self.dynamic_memory.min_similarity
        return document
