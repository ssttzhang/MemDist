"""Exact reference vector index over persisted RetrievalKeys/embeddings.

This is the canonical, brute-force exact index used by formal small runs
(architecture section 15). It is a *rebuildable projection*: memory content
and utility live in the canonical store; this index only re-scores persisted
retrieval keys against their persisted embeddings.

Hard filters (a key is silently eligible only when all hold):

- ``key.namespace == config.namespace`` (namespace isolation);
- ``key.memory_id`` is active (present in ``active_ids``);
- ``key.index_version == config.index_version``;
- the referenced embedding exists and its ``model_id`` / ``model_version`` /
  ``dimension`` / ``dtype`` match the config (embedding version mismatch).

Filter decisions are counted in ``filtered_counts`` for audit. A key whose
``embedding_ref`` is missing from the vector source is a canonical-store
inconsistency and raises (fail-closed), it is never silently skipped.

Float behavior: persisted vectors are little-endian IEEE-754 in the
configured dtype (``f4`` by default). Cosine similarity is vectorized in
NumPy float64 over the stored (float32-quantized) values. The deployment
manifest must therefore pin the NumPy/runtime build alongside the model.

Ranking is deterministic: keys sort by ``(-score, memory_id, key_id)``,
then results are deduplicated by ``memory_id`` (best key per memory wins),
then truncated to top-k.
"""

from __future__ import annotations

import threading
from collections.abc import Collection, Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import Field

from memrl.domain.base import DOMAIN_SCHEMA_VERSION, StrictModel, canonical_json
from memrl.domain.memory import EmbeddingRef, MemoryEntry, RetrievalKey, UtilityEstimate
from memrl.memory.errors import MemoryPipelineError
from memrl.storage.vectors import VectorDtype, decode_vector, encode_vector


class ExactIndexConfig(StrictModel):
    """Hard-filter and reproducibility contract of the exact index."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    namespace: str = Field(min_length=1)
    index_version: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    dimension: int = Field(gt=0)
    dtype: VectorDtype = "f4"


@runtime_checkable
class VectorSource(Protocol):
    """Read access to persisted embeddings (satisfied by SQLiteEventStore)."""

    def get_embedding(self, embedding_ref: str) -> tuple[EmbeddingRef, list[float]] | None: ...


@runtime_checkable
class ExactIndexProvider(VectorSource, Protocol):
    """A source that can reuse one immutable exact index across callers."""

    def exact_index(
        self,
        *,
        keys: Sequence[RetrievalKey],
        active_ids: Collection[str],
        config: ExactIndexConfig,
    ) -> ExactReferenceIndex: ...


@runtime_checkable
class BatchProjectionProvider(Protocol):
    """Shared batch-start Memory lookups for concurrent recall policies."""

    def memory_entry_lookup(self, entries: Sequence[MemoryEntry]) -> Mapping[str, MemoryEntry]: ...

    def utility_lookup(
        self, utilities: Sequence[UtilityEstimate]
    ) -> Mapping[tuple[str, str, str, str], UtilityEstimate]: ...

    def recall_group_lookup(self, entries: Sequence[MemoryEntry]) -> Mapping[str, str]: ...


@runtime_checkable
class RecallGroupProjectionProvider(Protocol):
    """Shared batch-start recall groups for one declared grouping strategy."""

    def recall_group_lookup_for(
        self, entries: Sequence[MemoryEntry], strategy: str
    ) -> Mapping[str, str]: ...


class ScoredKey(StrictModel):
    """One exact-search hit at retrieval-key granularity."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    retrieval_key_id: str = Field(min_length=1)
    memory_id: str = Field(min_length=1)
    score: float


class ScoredGroup(StrictModel):
    """One provenance group ranked by its best distinct task key."""

    schema_version: Literal[1] = DOMAIN_SCHEMA_VERSION
    group_id: str = Field(min_length=1)
    score: float


class ExactReferenceIndex:
    """Brute-force exact cosine index built from persisted projections."""

    def __init__(
        self,
        *,
        keys: Sequence[RetrievalKey],
        active_ids: Collection[str],
        vector_source: VectorSource,
        config: ExactIndexConfig,
    ) -> None:
        self._config = config
        self._eligible: list[tuple[RetrievalKey, list[float]]] = []
        self._filtered: dict[str, int] = {}
        self._group_lock = threading.Lock()
        self._group_source: Mapping[str, str] | None = None
        self._group_vectors: dict[str, tuple[list[float], ...]] = {}
        self._group_members: dict[str, tuple[str, ...]] = {}
        self._group_row_ids: tuple[str, ...] = ()
        self._group_matrix = np.empty((0, config.dimension), dtype=np.float64)
        self._group_matrix_norms = np.empty(0, dtype=np.float64)
        for key in keys:
            reason, got = self._filter_reason(key, active_ids, vector_source)
            if reason is not None:
                self._filtered[reason] = self._filtered.get(reason, 0) + 1
                continue
            assert got is not None  # guaranteed by _filter_reason
            # Quantize to the declared storage dtype so scoring always uses
            # the persisted (dtype-quantized) values, regardless of whether
            # the vector source returned raw or already-stored floats. The
            # canonical store decodes stored bytes, so this is idempotent.
            quantized = decode_vector(encode_vector(got[1], config.dtype), config.dtype)
            self._eligible.append((key, quantized))
        self._matrix = np.asarray(
            [vector for _key, vector in self._eligible],
            dtype=np.float64,
        ).reshape((len(self._eligible), config.dimension))
        self._matrix_norms = np.sqrt(
            np.einsum("ij,ij->i", self._matrix, self._matrix, optimize=False)
        )

    @staticmethod
    def _matrix_cosine_scores(
        matrix: np.ndarray,
        matrix_norms: np.ndarray,
        query_vector: Sequence[float],
    ) -> np.ndarray:
        """Vectorized float64 cosine; NumPy releases the GIL for batch recall."""
        if matrix.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        query = np.asarray(query_vector, dtype=np.float64)
        query_norm = float(np.sqrt(np.einsum("i,i->", query, query, optimize=False)))
        if query_norm == 0.0:
            return np.zeros(matrix.shape[0], dtype=np.float64)
        denominator = matrix_norms * query_norm
        scores = np.zeros(matrix.shape[0], dtype=np.float64)
        nonzero = denominator != 0.0
        scores[nonzero] = (
            np.einsum("ij,j->i", matrix[nonzero], query, optimize=False) / denominator[nonzero]
        )
        return np.clip(scores, -1.0, 1.0)

    def _filter_reason(
        self,
        key: RetrievalKey,
        active_ids: Collection[str],
        vector_source: VectorSource,
    ) -> tuple[str | None, tuple[EmbeddingRef, list[float]] | None]:
        config = self._config
        if key.namespace != config.namespace:
            return "namespace", None
        if key.memory_id not in active_ids:
            return "inactive", None
        if key.index_version != config.index_version:
            return "index_version", None
        if key.embedding_ref is None:
            return "no_embedding", None
        got = vector_source.get_embedding(key.embedding_ref)
        if got is None:
            raise MemoryPipelineError(
                f"retrieval key {key.retrieval_key_id} references missing embedding "
                f"{key.embedding_ref}"
            )
        ref = got[0]
        if (
            ref.model_id != config.model_id
            or ref.model_version != config.model_version
            or ref.dimension != config.dimension
            or ref.dtype != config.dtype
        ):
            return "embedding_mismatch", None
        return None, got

    @property
    def config(self) -> ExactIndexConfig:
        return self._config

    @property
    def filtered_counts(self) -> dict[str, int]:
        """Number of keys excluded per hard-filter reason."""
        return dict(self._filtered)

    @property
    def num_eligible(self) -> int:
        return len(self._eligible)

    def search(self, query_vector: Sequence[float], k: int) -> list[ScoredKey]:
        """Exact top-k cosine search, deduplicated by ``memory_id``.

        Tie-break is the fixed ``(-score, memory_id, retrieval_key_id)`` key;
        dedupe keeps the first occurrence per memory (its best key).
        """
        if k < 0:
            raise ValueError("k must be non-negative")
        if len(query_vector) != self._config.dimension:
            raise MemoryPipelineError(
                f"query dimension {len(query_vector)} does not match index "
                f"dimension {self._config.dimension}"
            )
        scores = self._matrix_cosine_scores(self._matrix, self._matrix_norms, query_vector)
        scored = [
            ScoredKey(
                retrieval_key_id=key.retrieval_key_id,
                memory_id=key.memory_id,
                score=float(score),
            )
            for (key, _vector), score in zip(self._eligible, scores, strict=True)
        ]
        scored.sort(key=lambda p: (-p.score, p.memory_id, p.retrieval_key_id))
        seen: set[str] = set()
        results: list[ScoredKey] = []
        for point in scored:
            if point.memory_id in seen:
                continue
            seen.add(point.memory_id)
            results.append(point)
            if len(results) >= k:
                break
        return results

    def search_groups(
        self,
        query_vector: Sequence[float],
        group_by_memory_id: Mapping[str, str],
        k: int | None,
    ) -> tuple[list[ScoredGroup], Mapping[str, tuple[str, ...]]]:
        """Score distinct task keys once, then rank provenance groups.

        Repeated epochs normally attach the same task-description embedding
        to multiple Memories.  Deduping by ``(group, embedding_ref)`` keeps
        the exact previous max-score semantics without rescoring duplicates.
        The immutable projection is cached once for the shared batch index.
        """
        if len(query_vector) != self._config.dimension:
            raise MemoryPipelineError(
                f"query dimension {len(query_vector)} does not match index "
                f"dimension {self._config.dimension}"
            )
        with self._group_lock:
            if self._group_source is not group_by_memory_id:
                vectors: dict[str, dict[str, list[float]]] = {}
                members: dict[str, set[str]] = {}
                for key, vector in self._eligible:
                    memory_id = str(key.memory_id)
                    group_id = group_by_memory_id.get(memory_id)
                    if group_id is None:
                        raise MemoryPipelineError(
                            f"eligible memory {memory_id!r} is missing MemoryEntry recall metadata"
                        )
                    vector_identity = key.embedding_ref or str(key.retrieval_key_id)
                    vectors.setdefault(group_id, {}).setdefault(vector_identity, vector)
                    members.setdefault(group_id, set()).add(memory_id)
                self._group_vectors = {
                    group_id: tuple(group_vectors.values())
                    for group_id, group_vectors in vectors.items()
                }
                self._group_members = {
                    group_id: tuple(sorted(group_members))
                    for group_id, group_members in members.items()
                }
                self._group_source = group_by_memory_id
                group_rows = [
                    (group_id, vector)
                    for group_id, vectors in self._group_vectors.items()
                    for vector in vectors
                ]
                self._group_row_ids = tuple(group_id for group_id, _vector in group_rows)
                self._group_matrix = np.asarray(
                    [vector for _group_id, vector in group_rows],
                    dtype=np.float64,
                ).reshape((len(group_rows), self._config.dimension))
                self._group_matrix_norms = np.sqrt(
                    np.einsum(
                        "ij,ij->i",
                        self._group_matrix,
                        self._group_matrix,
                        optimize=False,
                    )
                )

        group_vector_scores = self._matrix_cosine_scores(
            self._group_matrix,
            self._group_matrix_norms,
            query_vector,
        )
        group_scores: dict[str, float] = {}
        for group_id, score in zip(self._group_row_ids, group_vector_scores, strict=True):
            group_scores[group_id] = max(group_scores.get(group_id, -1.0), float(score))
        scored = [
            ScoredGroup(
                group_id=group_id,
                score=score,
            )
            for group_id, score in group_scores.items()
        ]
        scored.sort(key=lambda item: (-item.score, item.group_id))
        return (scored if k is None else scored[:k]), self._group_members


class FrozenExactIndexProvider:
    """Preload one batch-start exact index for concurrent Episode recall.

    The provider is immutable after construction.  Every Episode in a
    synchronous batch receives the same keys/active ids/config and can safely
    share the pre-quantized vectors without repeated SQLite reads.
    """

    def __init__(
        self,
        *,
        keys: Sequence[RetrievalKey],
        active_ids: Collection[str],
        vector_source: VectorSource,
        config: ExactIndexConfig,
        entries: Sequence[MemoryEntry] | None = None,
        utilities: Sequence[UtilityEstimate] | None = None,
    ) -> None:
        self._source_keys = keys
        self._source_active_ids = active_ids
        self._keys = tuple(keys)
        self._active_ids = frozenset(active_ids)
        self._config = config
        self._vector_source = vector_source
        self._projection_lock = threading.Lock()
        self._entries: tuple[MemoryEntry, ...] | None = None if entries is None else tuple(entries)
        self._utilities: tuple[UtilityEstimate, ...] | None = (
            None if utilities is None else tuple(utilities)
        )
        self._entry_lookup: dict[str, MemoryEntry] | None = None
        self._utility_lookup: dict[tuple[str, str, str, str], UtilityEstimate] | None = None
        self._group_lookups: dict[str, dict[str, str]] = {}
        self._index = ExactReferenceIndex(
            keys=self._keys,
            active_ids=self._active_ids,
            vector_source=vector_source,
            config=config,
        )

    def _bind_entries(self, entries: Sequence[MemoryEntry]) -> None:
        supplied = tuple(entries)
        if self._entries is None:
            self._entries = supplied
        elif entries is not self._entries and supplied != self._entries:
            raise MemoryPipelineError("batch Memory entries differ inside one frozen index")
        if self._entry_lookup is None:
            self._entry_lookup = {str(entry.memory_id): entry for entry in self._entries}

    def memory_entry_lookup(self, entries: Sequence[MemoryEntry]) -> Mapping[str, MemoryEntry]:
        with self._projection_lock:
            self._bind_entries(entries)
            assert self._entry_lookup is not None
            return self._entry_lookup

    def recall_group_lookup(self, entries: Sequence[MemoryEntry]) -> Mapping[str, str]:
        return self.recall_group_lookup_for(entries, "provenance_instance")

    def recall_group_lookup_for(
        self, entries: Sequence[MemoryEntry], strategy: str
    ) -> Mapping[str, str]:
        with self._projection_lock:
            self._bind_entries(entries)
            assert self._entry_lookup is not None
            cached = self._group_lookups.get(strategy)
            if cached is not None:
                return cached
            if strategy == "provenance_instance":
                lookup = {
                    memory_id: canonical_json(
                        [str(entry.provenance.suite_id), str(entry.provenance.instance_id)]
                    )
                    for memory_id, entry in self._entry_lookup.items()
                }
            elif strategy == "searchable_view":
                lookup = {
                    memory_id: canonical_json(["searchable_view", entry.searchable_view_ref])
                    for memory_id, entry in self._entry_lookup.items()
                }
            else:
                raise MemoryPipelineError(f"unsupported recall group strategy: {strategy!r}")
            self._group_lookups[strategy] = lookup
            return lookup

    def utility_lookup(
        self, utilities: Sequence[UtilityEstimate]
    ) -> Mapping[tuple[str, str, str, str], UtilityEstimate]:
        with self._projection_lock:
            supplied = tuple(utilities)
            if self._utilities is None:
                self._utilities = supplied
            elif utilities is not self._utilities and supplied != self._utilities:
                raise MemoryPipelineError("batch utilities differ inside one frozen index")
            if self._utility_lookup is None:
                self._utility_lookup = {
                    (
                        str(item.memory_id),
                        item.learner_id,
                        item.learner_version,
                        item.context_key,
                    ): item
                    for item in self._utilities
                }
            return self._utility_lookup

    def get_embedding(self, embedding_ref: str) -> tuple[EmbeddingRef, list[float]] | None:
        return self._vector_source.get_embedding(embedding_ref)

    def exact_index(
        self,
        *,
        keys: Sequence[RetrievalKey],
        active_ids: Collection[str],
        config: ExactIndexConfig,
    ) -> ExactReferenceIndex:
        if keys is not self._source_keys and tuple(keys) != self._keys:
            raise MemoryPipelineError("frozen exact index keys differ from the batch Memory view")
        if active_ids is not self._source_active_ids and frozenset(active_ids) != self._active_ids:
            raise MemoryPipelineError(
                "frozen exact index active ids differ from the batch Memory view"
            )
        if config != self._config:
            raise MemoryPipelineError("frozen exact index config differs inside one batch")
        return self._index
