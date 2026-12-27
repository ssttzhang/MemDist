"""Query embedding provider contract for memory recall.

Model/embedding providers are internal infrastructure (architecture section
18). Recall policies embed the query text through this narrow protocol; the
provider's identity metadata must match the persisted embedding projection
or the candidate is hard-filtered (see ``index.ExactReferenceIndex``).
"""

from __future__ import annotations

import threading
from concurrent.futures import Future
from typing import Protocol, runtime_checkable

from memrl.storage.vectors import VectorDtype


@runtime_checkable
class QueryEmbedder(Protocol):
    """Embeds query text into a vector with reproducibility metadata."""

    @property
    def model_id(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def dtype(self) -> VectorDtype: ...

    def embed(self, text: str) -> list[float]:
        """Embed one text. Must be deterministic for a fixed model version."""
        ...


class BatchCachingEmbedder:
    """Share exact query vectors across recall and materialization in one batch.

    The cache is intentionally batch-scoped: it removes duplicate provider
    calls without changing cross-batch replay or growing with a long Run.
    Concurrent requests for the same text coalesce onto one provider call.
    """

    def __init__(self, delegate: QueryEmbedder) -> None:
        self._delegate = delegate
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, ...]] = {}
        self._inflight: dict[str, Future[tuple[float, ...]]] = {}

    @property
    def model_id(self) -> str:
        return self._delegate.model_id

    @property
    def model_version(self) -> str:
        return self._delegate.model_version

    @property
    def dimension(self) -> int:
        return self._delegate.dimension

    @property
    def dtype(self) -> VectorDtype:
        return self._delegate.dtype

    @property
    def normalized(self) -> bool | None:
        """Preserve the delegate's optional materialization declaration."""
        value = getattr(self._delegate, "normalized", None)
        return value if isinstance(value, bool) else None

    def embed(self, text: str) -> list[float]:
        with self._lock:
            cached = self._cache.get(text)
            if cached is not None:
                return list(cached)
            future = self._inflight.get(text)
            owner = future is None
            if future is None:
                future = Future()
                self._inflight[text] = future

        if not owner:
            return list(future.result())

        try:
            vector = tuple(self._delegate.embed(text))
            if len(vector) != self.dimension:
                raise ValueError(
                    f"embedder returned dimension {len(vector)}, expected {self.dimension}"
                )
        except BaseException as error:
            with self._lock:
                self._inflight.pop(text, None)
                future.set_exception(error)
            raise

        with self._lock:
            self._cache[text] = vector
            self._inflight.pop(text, None)
            future.set_result(vector)
        return list(vector)
