"""Built-in RecallPolicies: all memories -> candidate set (architecture 9.3).

``SimilarityRecallPolicy`` delegates scoring to the exact reference index
(persisted keys/embeddings, hard filters, deterministic tie-break) and
optionally binds the utility estimate of one declared learner onto each
candidate so value-based selection can consume it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Literal

from pydantic import Field

from memrl.contracts.memory import (
    Candidate,
    CandidateSet,
    GroupedCandidate,
    GroupedCandidateSet,
    MemoryView,
    PipelineContext,
)
from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.memory import RetrievalKey, UtilityEstimate
from memrl.memory.embeddings import QueryEmbedder
from memrl.memory.index import (
    BatchProjectionProvider,
    ExactIndexConfig,
    ExactIndexProvider,
    ExactReferenceIndex,
    RecallGroupProjectionProvider,
    VectorSource,
)

UtilityIdentity = tuple[str, str, str, str]


def _utility_lookup(
    vector_source: VectorSource,
    memory_view: MemoryView,
) -> Mapping[UtilityIdentity, UtilityEstimate]:
    if isinstance(vector_source, BatchProjectionProvider):
        return vector_source.utility_lookup(memory_view.utilities)
    return {
        (
            str(item.memory_id),
            item.learner_id,
            item.learner_version,
            item.context_key,
        ): item
        for item in memory_view.utilities
    }


def _recall_group_lookup(
    vector_source: VectorSource,
    memory_view: MemoryView,
    strategy: Literal["provenance_instance", "searchable_view"],
) -> Mapping[str, str]:
    if isinstance(vector_source, RecallGroupProjectionProvider):
        return vector_source.recall_group_lookup_for(memory_view.entries, strategy)
    if strategy == "searchable_view":
        return {
            str(entry.memory_id): canonical_json(["searchable_view", entry.searchable_view_ref])
            for entry in memory_view.entries
        }
    if isinstance(vector_source, BatchProjectionProvider):
        return vector_source.recall_group_lookup(memory_view.entries)
    return {
        str(entry.memory_id): canonical_json(
            [str(entry.provenance.suite_id), str(entry.provenance.instance_id)]
        )
        for entry in memory_view.entries
    }


def _exact_index(
    *,
    keys: Sequence[RetrievalKey],
    active_ids: Collection[str],
    vector_source: VectorSource,
    config: ExactIndexConfig,
) -> ExactReferenceIndex:
    if isinstance(vector_source, ExactIndexProvider):
        return vector_source.exact_index(keys=keys, active_ids=active_ids, config=config)
    return ExactReferenceIndex(
        keys=keys,
        active_ids=active_ids,
        vector_source=vector_source,
        config=config,
    )


class NullRecallPolicy:
    """Recall nothing (profile A)."""

    component_id = "null_recall_v1"

    def recall(
        self, query_text: str, memory_view: MemoryView, context: PipelineContext
    ) -> CandidateSet:
        return CandidateSet(query_text=query_text, candidates=[])


class SimilarityRecallConfig(StrictModel):
    """Threshold + top-k1 recall over the exact index.

    ``min_similarity`` keeps candidates with ``similarity >= threshold``
    (None = no threshold); ``top_k`` bounds the candidate pool (None = all
    eligible). The optional learner binding selects which
    ``UtilityEstimate`` is attached to each candidate for downstream
    value-based selection; None attaches no utility (profile B).
    """

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    min_similarity: float | None = None
    top_k: int | None = Field(default=None, gt=0)
    utility_learner_id: str | None = None
    utility_learner_version: str | None = None
    utility_context_key: str = "global"


class SimilarityRecallPolicy:
    """Cosine threshold + top-k1 recall via the exact reference index."""

    component_id = "similarity_recall_v1"

    def __init__(
        self,
        *,
        embedder: QueryEmbedder,
        vector_source: VectorSource,
        index_config: ExactIndexConfig,
        config: SimilarityRecallConfig | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_source = vector_source
        self._index_config = index_config
        self._config = config if config is not None else SimilarityRecallConfig()

    @property
    def config(self) -> SimilarityRecallConfig:
        return self._config

    def _bind_utility(
        self,
        utilities: Mapping[UtilityIdentity, UtilityEstimate],
        memory_id: str,
    ) -> UtilityEstimate | None:
        cfg = self._config
        if cfg.utility_learner_id is None or cfg.utility_learner_version is None:
            return None
        return utilities.get(
            (
                memory_id,
                cfg.utility_learner_id,
                cfg.utility_learner_version,
                cfg.utility_context_key,
            )
        )

    def recall(
        self, query_text: str, memory_view: MemoryView, context: PipelineContext
    ) -> CandidateSet:
        query_vector = self._embedder.embed(query_text)
        index = _exact_index(
            keys=memory_view.retrieval_keys,
            active_ids=memory_view.active_ids,
            vector_source=self._vector_source,
            config=self._index_config,
        )
        hits = index.search(query_vector, k=self._config.top_k or index.num_eligible)
        utilities = _utility_lookup(self._vector_source, memory_view)
        candidates: list[Candidate] = []
        for hit in hits:
            if self._config.min_similarity is not None and hit.score < self._config.min_similarity:
                continue
            candidates.append(
                Candidate(
                    memory_id=hit.memory_id,  # type: ignore[arg-type]
                    similarity=hit.score,
                    utility=self._bind_utility(utilities, hit.memory_id),
                    rank=len(candidates),
                )
            )
        return CandidateSet(query_text=query_text, candidates=candidates)


class GroupAwareRecallConfig(StrictModel):
    """Recall declared Memory groups by their best member similarity."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    min_similarity: float | None = None
    top_k_groups: int | None = Field(default=None, gt=0)
    group_by: Literal["provenance_instance", "searchable_view"] = "provenance_instance"
    utility_learner_id: str | None = None
    utility_learner_version: str | None = None
    utility_context_key: str = "global"


class GroupAwareSimilarityRecallPolicy:
    """Rank configured groups, then expand every memory in selected groups.

    ``provenance_instance`` uses the collision-safe canonical JSON pair
    ``[suite_id, instance_id]``. ``searchable_view`` groups every Memory with
    byte-identical searchable task text, which reproduces ALFWorld's legacy
    task-description bucket before item-level Q ranking. A group's score is
    the maximum exact cosine similarity among eligible member memories.
    """

    component_id = "group_aware_similarity_recall_v2"

    def __init__(
        self,
        *,
        embedder: QueryEmbedder,
        vector_source: VectorSource,
        index_config: ExactIndexConfig,
        config: GroupAwareRecallConfig | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_source = vector_source
        self._index_config = index_config
        self._config = config if config is not None else GroupAwareRecallConfig()

    @property
    def config(self) -> GroupAwareRecallConfig:
        return self._config

    def _bind_utility(
        self,
        utilities: Mapping[UtilityIdentity, UtilityEstimate],
        memory_id: str,
    ) -> UtilityEstimate | None:
        cfg = self._config
        if cfg.utility_learner_id is None or cfg.utility_learner_version is None:
            return None
        return utilities.get(
            (
                memory_id,
                cfg.utility_learner_id,
                cfg.utility_learner_version,
                cfg.utility_context_key,
            )
        )

    def recall(
        self, query_text: str, memory_view: MemoryView, context: PipelineContext
    ) -> GroupedCandidateSet:
        query_vector = self._embedder.embed(query_text)
        index = _exact_index(
            keys=memory_view.retrieval_keys,
            active_ids=memory_view.active_ids,
            vector_source=self._vector_source,
            config=self._index_config,
        )
        group_lookup = _recall_group_lookup(self._vector_source, memory_view, self._config.group_by)
        group_hits, members = index.search_groups(query_vector, group_lookup, None)
        group_scores = {hit.group_id: hit.score for hit in group_hits}

        eligible_groups = [
            group_id
            for group_id, score in group_scores.items()
            if self._config.min_similarity is None or score >= self._config.min_similarity
        ]
        eligible_groups.sort(key=lambda group_id: (-group_scores[group_id], group_id))
        selected_group_ids = eligible_groups[: self._config.top_k_groups]
        if self._config.top_k_groups is None:
            selected_group_ids = eligible_groups

        candidates: list[GroupedCandidate] = []
        selected_scores = {group_id: group_scores[group_id] for group_id in selected_group_ids}
        utilities = _utility_lookup(self._vector_source, memory_view)
        for group_id in selected_group_ids:
            for memory_id in members[group_id]:
                candidates.append(
                    GroupedCandidate(
                        memory_id=memory_id,  # type: ignore[arg-type]
                        recall_group_id=group_id,
                        similarity=group_scores[group_id],
                        utility=self._bind_utility(utilities, memory_id),
                        rank=len(candidates),
                    )
                )
        return GroupedCandidateSet(
            query_text=query_text,
            candidates=candidates,
            group_scores=selected_scores,
            selected_group_ids=selected_group_ids,
        )
