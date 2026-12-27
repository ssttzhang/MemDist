"""One stock MemRL pass requested by the shared MemDist outer loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from memdist.config import MemoryConfig
from memdist.contracts import MemoryAccess, RolloutPurpose


@dataclass(frozen=True)
class ScienceWorldMemoryConfig:
    """Explicit ScienceWorld mapping for the stock MemRL value profile.

    The current ScienceWorld profile uses the ordinary
    ``MemRLValueSelectionPolicy``.  Consequently ``score_margin`` and
    ``min_selected_count`` from the portable config are recorded for audit but
    deliberately do not select a different, adaptive policy.
    """

    top_k1: int
    top_k2: int
    recall_min_similarity: float | None
    selection_delta: float
    q_init: float = 0.5
    alpha: float = 0.1
    lambda_weight: float = 0.5
    requested_score_margin: float = 1.0
    requested_min_selected_count: int = 0

    @classmethod
    def from_run_config(cls, config: MemoryConfig) -> ScienceWorldMemoryConfig:
        # Preserve ScienceWorld's historical MemRL candidate-pool size.  The
        # portable max_count controls only the number finally selected.
        top_k1 = 4
        if config.max_count > top_k1:
            raise ValueError(
                "ScienceWorld memory.max_count cannot exceed the historical "
                f"MemRL top_k1={top_k1}"
            )
        threshold = config.min_similarity
        return cls(
            top_k1=top_k1,
            top_k2=config.max_count,
            recall_min_similarity=threshold,
            selection_delta=0.0,
            requested_score_margin=config.score_margin,
            requested_min_selected_count=config.min_selected_count,
        )

    def resolved_settings(self) -> dict[str, Any]:
        return {
            "mode": "explicit_memrl_value",
            "recall": {
                "top_k": None,
                "min_similarity": self.recall_min_similarity,
            },
            "selection": {
                "policy": "memrl_value_v1",
                "top_k1": self.top_k1,
                "top_k2": self.top_k2,
                "delta": self.selection_delta,
                "lambda": self.lambda_weight,
                "default_utility": self.q_init,
            },
            "utility": {"alpha": self.alpha, "initial_value": self.q_init},
            "injector": {"max_tokens": None},
            "inactive_portable_fields": {
                "score_margin": self.requested_score_margin,
                "min_selected_count": self.requested_min_selected_count,
                "reason": (
                    "ScienceWorld keeps MemRLValueSelectionPolicy; these fields "
                    "belong to the adaptive selector and do not affect this run"
                ),
            },
        }


@dataclass(frozen=True)
class ScienceWorldExperimentBuilder:
    episode_batch_size: int = 64
    experiment_prefix: str = "memdist-scienceworld"
    memory: MemoryConfig | None = None
    action_max_output_tokens: int = 512
    training_seed: int = 42
    evaluation_seed: int = 42

    @property
    def resolved_memory_settings(self) -> dict[str, Any]:
        if self.memory is None:
            return {
                "mode": "legacy_profile_defaults",
                "note": "no ScienceWorld memory mapping was requested",
            }
        return ScienceWorldMemoryConfig.from_run_config(self.memory).resolved_settings()

    def __call__(
        self,
        model_id: str,
        case_ids: tuple[str, ...],
        memory_access: MemoryAccess,
        purpose: RolloutPurpose,
        batch_id: str,
    ) -> dict[str, object]:
        del model_id
        config: dict[str, object] = {
            "experiment": {
                "experiment_id": f"{self.experiment_prefix}-{batch_id}",
                "seed": (
                    self.evaluation_seed
                    if purpose in {"teacher", "student", "test"}
                    else self.training_seed
                ),
                "epochs": 1,
                "replicates": 3 if purpose in {"teacher", "student", "test"} else 1,
                "arms": ["A" if memory_access == "none" else "C"],
            },
            "dataset": {"case_ids": list(case_ids)},
            "runtime": {
                "episode_batch_size": self.episode_batch_size,
                "action_max_output_tokens": self.action_max_output_tokens,
            },
        }
        if self.memory is not None:
            config["scienceworld_memory"] = self.resolved_memory_settings
        return config
