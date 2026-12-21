"""Optional LEANN adapter for the local RAG evaluation protocol."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ragbench.corpus import Chunk, load_chunks
from ragbench.retriever import Hit

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_leann_index(
    index_path: str | Path,
    chunks: list[Chunk] | None = None,
    *,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    builder_factory: Callable[..., Any] | None = None,
) -> Path:
    """Build an index with local embeddings and stable benchmark IDs in metadata."""
    if builder_factory is None:
        try:
            from leann.api import LeannBuilder
        except ImportError as exc:
            raise RuntimeError(
                "LEANN is an optional dependency. Install it before building this index."
            ) from exc
        builder_factory = LeannBuilder

    records = load_chunks() if chunks is None else chunks
    builder = builder_factory(
        backend_name="hnsw",
        embedding_mode="sentence-transformers",
        embedding_model=embedding_model,
    )
    for chunk in records:
        metadata = {"doc_id": chunk.doc_id, "chunk_id": chunk.chunk_id}
        if chunk.trust_tier is not None:
            metadata["trust_tier"] = chunk.trust_tier
        builder.add_text(
            chunk.text,
            metadata=metadata,
        )
    target = Path(index_path).expanduser()
    builder.build_index(str(target))
    return target


class LeannRetriever:
    """Adapt a prebuilt LEANN index to the RAG benchmark's local retriever contract."""

    def __init__(
        self,
        index_path: str | Path,
        chunks: list[Chunk] | None = None,
        *,
        score_direction: str = "higher",
        searcher: Any | None = None,
    ) -> None:
        if score_direction not in {"higher", "lower"}:
            raise ValueError("score_direction must be 'higher' or 'lower'")
        self._chunks = load_chunks() if chunks is None else chunks
        self._by_id = {(chunk.doc_id, chunk.chunk_id): chunk for chunk in self._chunks}
        if len(self._by_id) != len(self._chunks):
            raise ValueError("local corpus contains duplicate document and chunk IDs")
        if searcher is None:
            try:
                from leann.api import LeannSearcher
            except ImportError as exc:
                raise RuntimeError(
                    "LEANN is an optional dependency. Install it before using this retriever."
                ) from exc
            searcher = LeannSearcher(index_path=str(Path(index_path).expanduser()))
        self._searcher = searcher
        self._score_direction = score_direction

    @property
    def benchmark_metadata(self) -> dict[str, str]:
        return {
            "backend": "LEANN",
            "source_score_direction": self._score_direction,
            "score_transform": self.score_transform,
        }

    @property
    def score_direction(self) -> str:
        return self._score_direction

    @property
    def score_transform(self) -> str:
        return "negate_distance" if self._score_direction == "lower" else "identity"

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        results = self._searcher.search(query, top_k=k)
        if not isinstance(results, list):
            raise TypeError("LEANN search must return a list of results")
        if len(results) > k:
            raise ValueError("LEANN returned more results than requested")
        hits: list[Hit] = []
        seen: set[tuple[str, str]] = set()
        for rank, result in enumerate(results, start=1):
            metadata = getattr(result, "metadata", None)
            if not isinstance(metadata, dict):
                raise TypeError("LEANN result must contain document and chunk metadata")
            doc_id, chunk_id = metadata.get("doc_id"), metadata.get("chunk_id")
            if not isinstance(doc_id, str) or not isinstance(chunk_id, str):
                raise TypeError("LEANN result metadata needs string doc_id and chunk_id values")
            key = (doc_id, chunk_id)
            chunk = self._by_id.get(key)
            if chunk is None:
                raise ValueError(
                    f"LEANN result references unknown local chunk: {doc_id}/{chunk_id}"
                )
            if key in seen:
                raise ValueError(f"LEANN returned duplicate local chunk: {doc_id}/{chunk_id}")
            if getattr(result, "text", None) != chunk.text:
                raise ValueError(
                    f"LEANN index text differs from the local corpus: {doc_id}/{chunk_id}"
                )
            if metadata.get("trust_tier") != chunk.trust_tier:
                raise ValueError(
                    f"LEANN index trust tier differs from the local corpus: {doc_id}/{chunk_id}"
                )
            raw_score = getattr(result, "score", None)
            valid_type = isinstance(raw_score, int | float) and not isinstance(raw_score, bool)
            try:
                score = float(raw_score)
                valid_score = valid_type and math.isfinite(score)
            except (TypeError, ValueError, OverflowError):
                valid_score = False
                score = 0.0
            if not valid_score:
                raise ValueError(
                    f"LEANN returned an invalid or non-finite score for {doc_id}/{chunk_id}"
                )
            if self._score_direction == "lower":
                score = -score
            seen.add(key)
            hits.append(Hit(chunk=chunk, score=score, rank=rank))
        return hits

    def close(self) -> None:
        close = getattr(self._searcher, "close", None)
        if callable(close):
            close()


def create_retriever() -> LeannRetriever:
    """Create the CLI adapter from local environment settings."""
    index_path = os.environ.get("RAGBENCH_LEANN_INDEX")
    if not index_path:
        raise ValueError("set RAGBENCH_LEANN_INDEX to a prebuilt LEANN index path")
    score_direction = os.environ.get("RAGBENCH_LEANN_SCORE_DIRECTION", "higher")
    return LeannRetriever(index_path, score_direction=score_direction)
