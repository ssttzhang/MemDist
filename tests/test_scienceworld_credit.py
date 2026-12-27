"""Exercise only the ScienceWorld score adapter, with the real stock learner."""

from __future__ import annotations

from pathlib import Path

import pytest

from memdist.benchmarks.scienceworld.credit import ScienceWorldScoreCreditPolicy
from memdist.benchmarks.scienceworld.runtime import ScienceWorldScoreRewardMapper, _profile_factory
from memrl.contracts.memory import MemorySelection, PipelineContext
from memrl.domain.memory import MemoryId
from memrl.domain.outcome import FailureClass, OutcomeObservation, TaskStatus
from memrl.experiment.config import ResolvedArm
from memrl.memory.errors import MemoryPipelineError
from memrl.memory.index import ExactIndexConfig
from memrl.memory.learner import (
    MonteCarloUtilityUpdater,
    NoOpCreditPolicy,
    NoOpUtilityUpdater,
    UniformCreditConfig,
    UniformInjectedCreditPolicy,
)
from memrl.memory.profiles import PROFILE_A_ID, PROFILE_B_ID, PROFILE_C_ID
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.sqlite_store import SQLiteEventStore

CONTEXT = PipelineContext(run_id="run", episode_id="episode", namespace="scienceworld-test")
SELECTION = MemorySelection(selected=[MemoryId("memory-1"), MemoryId("memory-2")])


def outcome(score: float, *, infrastructure: bool = False) -> OutcomeObservation:
    return OutcomeObservation(
        outcome_ref="observed-outcome",
        episode_id="episode",
        task_status=TaskStatus.PASS if score == 100 else TaskStatus.FAIL,
        failure_class=(
            FailureClass.INFRASTRUCTURE_ERROR
            if infrastructure
            else FailureClass.SUCCESS if score == 100 else FailureClass.EFFECTIVE_FAILURE
        ),
        task_metrics={"task_score": score, "normalized_score": score / 100},
    )


@pytest.mark.parametrize("score", [-100, -25, 0, 1, 17, 55, 60, 83, 100])
def test_credit_is_signed_continuous_and_does_not_mutate_outcome(score: float) -> None:
    original = outcome(score)
    before = original.model_dump(mode="json")
    credits = ScienceWorldScoreCreditPolicy().assign(SELECTION, (), original, CONTEXT)
    assert [credit.memory_id for credit in credits] == SELECTION.selected
    assert [credit.credit_weight for credit in credits] == [1.0, 1.0]
    assert [credit.reason for credit in credits] == ["injected_uniform"] * 2
    assert [credit.reward_component for credit in credits] == pytest.approx([score / 100] * 2)
    assert credits[0].reward_component == pytest.approx(
        ScienceWorldScoreRewardMapper().reward(original)
    )
    assert original.model_dump(mode="json") == before


@pytest.mark.parametrize("score", [-100, 0, 55, 100])
def test_infrastructure_never_updates_memory_even_if_metrics_missing(score: float) -> None:
    original = outcome(score, infrastructure=True).model_copy(update={"task_metrics": {}})
    assert ScienceWorldScoreCreditPolicy().assign(SELECTION, (), original, CONTEXT) == []


@pytest.mark.parametrize("score", [-101, 101, float("nan"), float("inf"), -float("inf"), None])
def test_invalid_native_score_is_not_clipped_or_replaced(score: float | None) -> None:
    original = outcome(0).model_copy(
        update={"task_metrics": {} if score is None else {"task_score": score}}
    )
    with pytest.raises(MemoryPipelineError, match=r"\[-100, 100\]"):
        ScienceWorldScoreCreditPolicy().assign(SELECTION, (), original, CONTEXT)


def test_no_injected_memory_gets_no_credit() -> None:
    assert ScienceWorldScoreCreditPolicy().assign(MemorySelection(), (), outcome(55), CONTEXT) == []


def test_stock_mc_update_and_duplicate_protection_are_unchanged() -> None:
    credit = ScienceWorldScoreCreditPolicy().assign(SELECTION, (), outcome(60), CONTEXT)
    learner = MonteCarloUtilityUpdater()
    commands = learner.update(credit, (), CONTEXT)
    # Stock Q_init=0.5 and alpha=0.1: 0.5 + 0.1 * (0.6 - 0.5) = 0.51.
    assert [command.new_value for command in commands] == pytest.approx([0.51, 0.51])
    assert [command.increment_visits for command in commands] == [1, 1]
    with pytest.raises(MemoryPipelineError, match="duplicate credit"):
        learner.update([credit[0], credit[0]], (), CONTEXT)


def test_declared_linear_endpoints_are_not_silently_overridden() -> None:
    config = UniformCreditConfig(
        reward_source="task_score_linear", failure_reward=0, success_reward=2
    )
    credit = ScienceWorldScoreCreditPolicy(config).assign(SELECTION, (), outcome(60), CONTEXT)
    assert credit[0].reward_component == pytest.approx(1.6)
    with pytest.raises(MemoryPipelineError, match="task_score_linear"):
        ScienceWorldScoreCreditPolicy(UniformCreditConfig())


class ConstantEmbedder:
    """Construction-only fixture; no model, network or hashing is involved."""

    component_id = "constant-test-embedding"
    model_id = "constant-test-embedding"
    model_version = "v1"
    dimension = 2
    dtype = "f4"
    normalized = True

    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0]


def build_profile(tmp_path: Path, profile_id: str, *, linear: bool = False):
    memory = {"profile_id": profile_id}
    if linear:
        memory["credit"] = {"reward_source": "task_score_linear"}
    arm = ResolvedArm(arm_id="arm", resolved_config={"memory": memory}, resolved_hash="0" * 64)
    index = ExactIndexConfig(
        namespace=CONTEXT.namespace,
        index_version="exact_v1",
        model_id=ConstantEmbedder.model_id,
        model_version=ConstantEmbedder.model_version,
        dimension=2,
        dtype="f4",
    )
    store = SQLiteEventStore(tmp_path / "events.sqlite")
    try:
        return _profile_factory(
            arm, store, FilesystemArtifactStore(tmp_path / "artifacts"), ConstantEmbedder(), index
        )
    finally:
        store.close()


def test_resolved_linear_profile_binds_adapter_and_real_stock_mc(tmp_path: Path) -> None:
    profile = build_profile(tmp_path, PROFILE_C_ID, linear=True)
    assert isinstance(profile.credit, ScienceWorldScoreCreditPolicy)
    assert type(profile.utility) is MonteCarloUtilityUpdater
    profile.validate()
    credits = profile.credit.assign(SELECTION, (), outcome(55), CONTEXT)
    assert credits[0].reward_component == pytest.approx(0.55)
    assert profile.utility.update(credits, (), CONTEXT)[0].new_value == pytest.approx(0.505)


@pytest.mark.parametrize("profile_id", [PROFILE_A_ID, PROFILE_B_ID])
def test_no_learning_profiles_keep_stock_noops(tmp_path: Path, profile_id: str) -> None:
    profile = build_profile(tmp_path, profile_id)
    assert type(profile.credit) is NoOpCreditPolicy
    assert type(profile.utility) is NoOpUtilityUpdater
    profile.validate()


def test_legacy_binary_profile_is_not_reinterpreted(tmp_path: Path) -> None:
    profile = build_profile(tmp_path, PROFILE_C_ID)
    assert type(profile.credit) is UniformInjectedCreditPolicy
    credit = profile.credit.assign(SELECTION, (), outcome(55), CONTEXT)
    assert credit[0].reward_component == -1
