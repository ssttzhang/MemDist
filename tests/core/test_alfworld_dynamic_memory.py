from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from memdist.benchmarks.alfworld.dynamic_memory import (
    dynamic_selection_policy,
    enable_dynamic_memory,
)
from memdist.benchmarks.alfworld.experiment import (
    AlfworldDynamicMemory,
    AlfworldExperimentBuilder,
    AlfworldInfrastructure,
)


def _infrastructure() -> AlfworldInfrastructure:
    return AlfworldInfrastructure(
        deployment_id="policy",
        deployment_pool_ids=("policy",),
        embedding_deployment_id="embedding",
    )


def test_dynamic_builder_is_explicit_and_leaves_formal_top_three_unchanged() -> None:
    formal = AlfworldExperimentBuilder(_infrastructure())(
        "model", ("case",), "read_only", "teacher", "formal"
    )
    dynamic = AlfworldExperimentBuilder(
        _infrastructure(),
        dynamic_memory=AlfworldDynamicMemory(min_similarity=0.4, score_margin=0.5),
    )("model", ("case",), "read_only", "teacher", "dynamic")

    assert formal["memory"]["top_k2"] == 3  # type: ignore[index]
    assert formal["memory"]["recall_min_similarity"] is None  # type: ignore[index]
    assert dynamic["memory"]["top_k2"] == 5  # type: ignore[index]
    assert dynamic["memory"]["recall_min_similarity"] == 0.4  # type: ignore[index]


def _real_dynamic_fixture():
    from memrl.contracts.memory import GroupedCandidate, GroupedCandidateSet, PipelineContext
    from memrl.domain.memory import MemoryId
    from memrl.memory.selection import (
        GroupAwareMemRLValueSelectionConfig,
        GroupAwareMemRLValueSelectionPolicy,
    )

    policy = GroupAwareMemRLValueSelectionPolicy(
        GroupAwareMemRLValueSelectionConfig(
            delta=0.4,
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
                similarity=0.9 - index * 0.1,
                rank=index,
            )
            for index in range(5)
        ],
        group_scores={f"g{index}": 0.9 - index * 0.1 for index in range(5)},
        selected_group_ids=[f"g{index}" for index in range(5)],
    )
    context = PipelineContext(run_id="run", episode_id="episode", namespace="test")
    return policy, candidates, context


def test_real_dynamic_selector_returns_zero_through_five_from_candidates() -> None:
    policy, candidates, context = _real_dynamic_fixture()
    ranked = policy.select(candidates, context)
    ranked_scores = sorted(ranked.scores.values(), reverse=True)

    empty = candidates.model_copy(
        update={
            "candidates": [
                candidate.model_copy(update={"similarity": 0.4})
                for candidate in candidates.candidates
            ],
            "group_scores": dict.fromkeys(candidates.group_scores, 0.4),
        }
    )
    assert dynamic_selection_policy(policy, score_margin=10.0).select(empty, context).null_action

    for expected_count in range(1, 6):
        margin = (
            10.0
            if expected_count == 5
            else (
                (ranked_scores[0] - ranked_scores[expected_count - 1])
                + (ranked_scores[0] - ranked_scores[expected_count])
            )
            / 2.0
        )
        selected = dynamic_selection_policy(policy, score_margin=margin).select(
            candidates, context
        )
        assert len(selected.selected) == expected_count
        assert selected.null_action is False


def test_real_dynamic_selector_keeps_a_single_zero_z_score_candidate() -> None:
    policy, candidates, context = _real_dynamic_fixture()
    singleton = candidates.model_copy(
        update={
            "candidates": candidates.candidates[:1],
            "group_scores": {"g0": 0.9},
            "selected_group_ids": ["g0"],
        }
    )
    selected = dynamic_selection_policy(policy, score_margin=0.0).select(singleton, context)
    assert [str(memory_id) for memory_id in selected.selected] == ["m0"]
    assert selected.scores == {"m0": pytest.approx(0.0)}


def test_loaded_runner_profile_uses_real_dynamic_selector_and_accepts_top_five() -> None:
    from memrl.tasks.alfworld_experiment import ALFWorldHybridExperimentYaml

    policy, candidates, context = _real_dynamic_fixture()

    @dataclass(frozen=True)
    class Retriever:
        selection: object

    @dataclass(frozen=True)
    class Profile:
        retriever: Retriever

        def validate(self) -> None:
            return None

    runner = SimpleNamespace(
        ALFWorldHybridExperimentYaml=ALFWorldHybridExperimentYaml,
        abc_profile_factory=lambda: Profile(Retriever(policy)),
    )
    enable_dynamic_memory(runner, score_margin=10.0)  # type: ignore[arg-type]
    document = AlfworldExperimentBuilder(
        _infrastructure(),
        dynamic_memory=AlfworldDynamicMemory(min_similarity=0.4, score_margin=10.0),
    )("model", ("case",), "read_only", "teacher", "dynamic")

    assert runner.ALFWorldHybridExperimentYaml.model_validate(document).memory.top_k2 == 5
    profile = runner.abc_profile_factory()
    selection = profile.retriever.selection.select(candidates, context)
    assert len(selection.selected) == 5
