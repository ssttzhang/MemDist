"""Focused coverage for optional ScienceWorld portable-memory wiring."""

from pathlib import Path

import pytest

from memdist.benchmarks.memrl_batch_runner import _load_runner
from memdist.benchmarks.scienceworld.experiment import ScienceWorldExperimentBuilder
from memdist.benchmarks.scienceworld.runtime import _profile_factory
from memdist.config import MemoryConfig
from memrl.experiment.config import ResolvedArm
from memrl.memory.index import ExactIndexConfig
from memrl.memory.learner import MonteCarloUtilityUpdater
from memrl.memory.profiles import PROFILE_A_ID, PROFILE_C_ID
from memrl.memory.recall import SimilarityRecallConfig, SimilarityRecallPolicy
from memrl.memory.selection import MemRLValueSelectionConfig, MemRLValueSelectionPolicy
from memrl.storage.artifact_store import FilesystemArtifactStore
from memrl.storage.sqlite_store import SQLiteEventStore
from tests.conftest import (
    DictVectorSource,
    FakeEmbedder,
    make_context,
    make_embedding_payload,
    make_memory_entry,
    make_memory_view,
    make_retrieval_key,
)

RUNNER = Path(__file__).resolve().parents[1] / "scripts/scienceworld/run_memrl_batch.py"


def test_omitted_memory_mapping_preserves_legacy_batch_config() -> None:
    document = ScienceWorldExperimentBuilder()(
        "model", ("sciworld_1",), "read_only", "teacher", "batch"
    )
    assert "scienceworld_memory" not in document
    assert document["runtime"]["action_max_output_tokens"] == 512
    module = _load_runner(RUNNER)
    resolved = module._resolved_memory_config("C", None)
    assert resolved["profile_id"] == PROFILE_C_ID
    assert "recall" not in resolved
    assert "selection" not in resolved
    assert "utility" not in resolved


def test_nondefault_action_cap_preserves_memory_mapping_and_three_replicates() -> None:
    requested = MemoryConfig(max_count=2, min_similarity=0.8)
    builder = ScienceWorldExperimentBuilder(
        episode_batch_size=32,
        memory=requested,
        action_max_output_tokens=1280,
    )
    document = builder(
        "model", ("sciworld_1",), "read_only", "student", "batch"
    )
    assert document["runtime"] == {
        "episode_batch_size": 32,
        "action_max_output_tokens": 1280,
    }
    assert document["experiment"]["replicates"] == 3
    assert document["scienceworld_memory"] == builder.resolved_memory_settings


def test_explicit_mapping_preserves_top4_q_defaults_and_maps_top2_threshold() -> None:
    requested = MemoryConfig(
        max_count=2,
        min_similarity=None,
        score_margin=1.0,
        min_selected_count=0,
    )
    builder = ScienceWorldExperimentBuilder(memory=requested)
    document = builder("model", ("sciworld_1",), "read_only", "teacher", "batch")
    declared = document["scienceworld_memory"]
    assert declared == builder.resolved_memory_settings
    assert declared["recall"] == {"top_k": None, "min_similarity": None}
    assert declared["selection"] == {
        "policy": "memrl_value_v1",
        "top_k1": 4,
        "top_k2": 2,
        "delta": 0.0,
        "lambda": 0.5,
        "default_utility": 0.5,
    }
    assert declared["utility"] == {"alpha": 0.1, "initial_value": 0.5}
    assert declared["injector"] == {"max_tokens": None}
    assert declared["inactive_portable_fields"]["score_margin"] == 1.0
    assert declared["inactive_portable_fields"]["min_selected_count"] == 0

    module = _load_runner(RUNNER)
    resolved = module._resolved_memory_config("C", declared)
    assert resolved["recall"] == {
        "component_id": SimilarityRecallPolicy.component_id,
        "top_k": None,
        "min_similarity": None,
    }
    assert resolved["selection"]["component_id"] == MemRLValueSelectionPolicy.component_id
    assert resolved["selection"]["top_k1"] == 4
    assert resolved["selection"]["top_k2"] == 2
    assert resolved["selection"]["default_utility"] == 0.5
    assert resolved["utility"] == {
        "component_id": MonteCarloUtilityUpdater.component_id,
        "alpha": 0.1,
        "initial_value": 0.5,
    }


def test_similarity_threshold_changes_recall_only_not_legacy_selector_delta() -> None:
    declared = ScienceWorldExperimentBuilder(
        memory=MemoryConfig(max_count=2, min_similarity=0.9)
    ).resolved_memory_settings
    assert declared["recall"] == {"top_k": None, "min_similarity": 0.9}
    assert declared["selection"]["delta"] == 0.0


def test_explicit_mapping_rejects_selected_count_above_fixed_candidate_pool() -> None:
    builder = ScienceWorldExperimentBuilder(memory=MemoryConfig(max_count=5))
    with pytest.raises(ValueError, match=r"cannot exceed.*top_k1=4"):
        _ = builder.resolved_memory_settings


def test_no_memory_arm_does_not_bind_value_profile_leaves() -> None:
    module = _load_runner(RUNNER)
    declared = ScienceWorldExperimentBuilder(
        memory=MemoryConfig(max_count=2, min_similarity=None)
    ).resolved_memory_settings
    resolved = module._resolved_memory_config("A", declared)
    assert resolved["profile_id"] == PROFILE_A_ID
    assert "recall" not in resolved
    assert "selection" not in resolved
    assert "utility" not in resolved


def test_real_scienceworld_profile_factory_binds_explicit_values(tmp_path: Path) -> None:
    module = _load_runner(RUNNER)
    declared = ScienceWorldExperimentBuilder(
        memory=MemoryConfig(max_count=2, min_similarity=None)
    ).resolved_memory_settings
    memory = module._resolved_memory_config("C", declared)
    arm = ResolvedArm(
        arm_id="C",
        resolved_config={"memory": memory},
        resolved_hash="0" * 64,
    )
    store = SQLiteEventStore(tmp_path / "events.sqlite")
    try:
        artifacts = FilesystemArtifactStore(tmp_path / "artifacts")
        embedder = FakeEmbedder()
        index = ExactIndexConfig(
            namespace="scienceworld-test",
            index_version="exact_v1",
            model_id=embedder.model_id,
            model_version=embedder.model_version,
            dimension=embedder.dimension,
            dtype=embedder.dtype,
        )
        profile = _profile_factory(arm, store, artifacts, embedder, index)
    finally:
        store.close()

    recall = profile.retriever.recall.config
    assert isinstance(recall, SimilarityRecallConfig)
    assert recall.top_k is None
    assert recall.min_similarity is None
    selection = profile.retriever.selection.config
    assert isinstance(selection, MemRLValueSelectionConfig)
    assert (selection.top_k1, selection.top_k2) == (4, 2)
    assert selection.delta == 0.0
    assert selection.default_utility == 0.5
    assert profile.utility.config.alpha == 0.1
    assert profile.utility.config.initial_value == 0.5
    assert profile.injector.config.max_tokens is None


def test_real_profile_recall_keeps_equal_cutoff_and_rejects_below(tmp_path: Path) -> None:
    tau = 0.8
    module = _load_runner(RUNNER)
    declared = ScienceWorldExperimentBuilder(
        memory=MemoryConfig(max_count=2, min_similarity=tau)
    ).resolved_memory_settings
    memory = module._resolved_memory_config("C", declared)
    arm = ResolvedArm(
        arm_id="C", resolved_config={"memory": memory}, resolved_hash="0" * 64
    )
    # Integer 3-4-5 vectors survive persisted F32 quantization exactly; using
    # [0.8, 0.6] would not be a true equal-cutoff fixture after quantization.
    equal = make_embedding_payload("equal", vector=[4.0, 3.0])
    above = make_embedding_payload("above", vector=[1.0, 0.0])
    below = make_embedding_payload("below", vector=[3.0, 4.0])
    vectors = DictVectorSource(
        {
            equal.ref.embedding_ref: (equal.ref, equal.vector),
            above.ref.embedding_ref: (above.ref, above.vector),
            below.ref.embedding_ref: (below.ref, below.vector),
        }
    )
    entries = tuple(make_memory_entry(name) for name in ("equal", "above", "below"))
    payloads = (equal, above, below)
    keys = tuple(
        make_retrieval_key(
            f"key-{entry.memory_id}",
            str(entry.memory_id),
            embedding_ref=payload.ref.embedding_ref,
        )
        for entry, payload in zip(entries, payloads, strict=True)
    )
    view = make_memory_view(entries, keys)
    embedder = FakeEmbedder(vectors={"query": [1.0, 0.0]})
    index = ExactIndexConfig(
        namespace="run-1",
        index_version="exact_v1",
        model_id=embedder.model_id,
        model_version=embedder.model_version,
        dimension=embedder.dimension,
        dtype=embedder.dtype,
    )
    profile = _profile_factory(
        arm,
        vectors,
        FilesystemArtifactStore(tmp_path / "artifacts"),
        embedder,
        index,
    )
    candidates = profile.retriever.recall.recall(
        "query", view, make_context(query_text="query")
    )
    assert [str(item.memory_id) for item in candidates.candidates] == ["above", "equal"]
    selected = profile.retriever.selection.select(candidates, make_context(query_text="query"))
    assert [str(item) for item in selected.selected] == ["above", "equal"]
