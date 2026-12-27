from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from memdist.benchmarks.webshop.dynamic_memory import enable_dynamic_memory
from memdist.benchmarks.webshop.experiment import (
    WebshopDynamicMemory,
    WebshopExperimentBuilder,
    WebshopInfrastructure,
)


def _selection_fixture():
    from memrl.contracts.memory import GroupedCandidate, GroupedCandidateSet, PipelineContext
    from memrl.domain.memory import MemoryId
    from memrl.memory.selection import (
        GroupAwareMemRLValueSelectionConfig,
        GroupAwareMemRLValueSelectionPolicy,
    )

    policy = GroupAwareMemRLValueSelectionPolicy(
        GroupAwareMemRLValueSelectionConfig(
            delta=0.90,
            top_k1=5,
            top_k2=5,
            lambda_=0.0,
        )
    )
    candidates = GroupedCandidateSet(
        query_text="q",
        candidates=[
            GroupedCandidate(
                memory_id=MemoryId(f"m{index}"),
                recall_group_id=f"g{index}",
                similarity=0.99 - index * 0.01,
                rank=index,
            )
            for index in range(5)
        ],
        group_scores={f"g{index}": 0.99 - index * 0.01 for index in range(5)},
        selected_group_ids=[f"g{index}" for index in range(5)],
    )
    context = PipelineContext(run_id="run", episode_id="episode", namespace="test")
    return policy, candidates, context


def test_loaded_webshop_runner_accepts_top_five_and_applies_score_margin() -> None:
    from memrl.tasks.webshop_experiment import WebShopExperimentYaml

    policy, candidates, context = _selection_fixture()

    @dataclass(frozen=True)
    class Retriever:
        selection: object

    @dataclass(frozen=True)
    class Profile:
        retriever: Retriever

        def validate(self) -> None:
            return None

    runner = SimpleNamespace(
        WebShopExperimentYaml=WebShopExperimentYaml,
        abc_profile_factory=lambda: Profile(Retriever(policy)),
    )
    # Explicit min1 must remain compatible with historical shared helpers,
    # whose signature only accepted experiment type and score margin.
    enable_dynamic_memory(
        runner, score_margin=1.0, min_selected_count=1
    )  # type: ignore[arg-type]
    document = WebshopExperimentBuilder(
        WebshopInfrastructure("policy", ("policy",), "embedding", "budget"),
        dynamic_memory=WebshopDynamicMemory(),
    )("model", ("webshop:valid:0001",), "read_only", "teacher", "dynamic")

    config = runner.WebShopExperimentYaml.model_validate(document)
    assert config.memory.top_k2 == 5
    assert config.memory.recall_min_similarity == 0.90
    selected = runner.abc_profile_factory().retriever.selection.select(candidates, context)
    assert [str(memory_id) for memory_id in selected.selected] == ["m0", "m1"]
    assert max(selected.scores.values()) - min(selected.scores.values()) <= 1.0


def test_webshop_dynamic_selection_can_return_zero_after_similarity_floor() -> None:
    policy, candidates, context = _selection_fixture()
    runner_candidates = candidates.model_copy(
        update={
            "candidates": [
                candidate.model_copy(update={"similarity": 0.90})
                for candidate in candidates.candidates
            ],
            "group_scores": dict.fromkeys(candidates.group_scores, 0.90),
        }
    )

    from memdist.benchmarks.dynamic_memory import dynamic_selection_policy

    selected = dynamic_selection_policy(policy, score_margin=1.0).select(
        runner_candidates, context
    )
    assert selected.selected == []
    assert selected.null_action is True
