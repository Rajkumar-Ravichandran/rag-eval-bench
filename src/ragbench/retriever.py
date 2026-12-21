"""BM25 retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from rank_bm25 import BM25Okapi

from ragbench.corpus import Chunk, load_chunks, tokenize_for_bm25


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


@runtime_checkable
class Retriever(Protocol):
    """Minimal local interface required by the answer and evaluation pipeline."""

    @property
    def chunks(self) -> list[Chunk]: ...

    def search(self, query: str, k: int = 5) -> list[Hit]: ...


class BM25Retriever:
    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self._chunks = load_chunks() if chunks is None else chunks
        corpus_tokens = [tokenize_for_bm25(c.text) for c in self._chunks]
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        if not self._chunks or self._bm25 is None:
            return []
        tokens = tokenize_for_bm25(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        return [
            Hit(chunk=self._chunks[i], score=float(s), rank=r + 1)
            for r, (i, s) in enumerate(ranked)
            if s > 0
        ]
