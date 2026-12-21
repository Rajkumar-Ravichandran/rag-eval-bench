"""Extractive RAG with citations and abstain."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ragbench.corpus import tokenize_for_bm25
from ragbench.retriever import Hit, Retriever

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "what",
        "how",
        "when",
        "much",
        "does",
        "do",
        "per",
        "on",
        "in",
        "for",
        "to",
        "of",
        "and",
        "or",
    }
)


def _content_tokens(query: str) -> list[str]:
    return [t for t in tokenize_for_bm25(query) if t not in _STOPWORDS and len(t) > 2]


def _enough_overlap(query: str, chunk_text: str) -> bool:
    content = set(_content_tokens(query))
    if not content:
        return False
    chunk_tokens = set(tokenize_for_bm25(chunk_text))
    hits = len(content & chunk_tokens)
    need = max(1, (len(content) + 1) // 2)
    return hits >= need


@dataclass(frozen=True)
class Citation:
    doc_id: str
    chunk_id: str
    score: float


@dataclass(frozen=True)
class Answer:
    question: str
    text: str | None
    citations: list[Citation]
    abstain: bool
    reason: str | None = None


def answer_question(
    retriever: Retriever,
    question: str,
    *,
    k: int = 3,
    abstain_threshold: float = 1.2,
    hits: list[Hit] | None = None,
) -> Answer:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    if (
        isinstance(abstain_threshold, bool)
        or not isinstance(abstain_threshold, (int, float))
        or not math.isfinite(abstain_threshold)
        or abstain_threshold < 0
    ):
        raise ValueError("abstain_threshold must be a finite non-negative number")
    selected_hits = retriever.search(question, k=k) if hits is None else hits
    if not selected_hits:
        return Answer(
            question=question,
            text=None,
            citations=[],
            abstain=True,
            reason="no_hits",
        )
    top = selected_hits[0]
    if top.score < abstain_threshold or not _enough_overlap(question, top.chunk.text):
        return Answer(
            question=question,
            text=None,
            citations=[],
            abstain=True,
            reason="low_retrieval_confidence",
        )
    citations = [
        Citation(doc_id=h.chunk.doc_id, chunk_id=h.chunk.chunk_id, score=h.score)
        for h in selected_hits
    ]
    return Answer(
        question=question,
        text=top.chunk.text,
        citations=citations,
        abstain=False,
    )


def keyword_overlap_baseline(chunks: list, query: str, *, k: int = 5) -> list[str]:
    """Return the top-k documents ranked by normalized keyword overlap."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    query_tokens = set(_content_tokens(query))
    if not query_tokens:
        return []

    document_tokens: dict[str, set[str]] = {}
    for c in chunks:
        document_tokens.setdefault(c.doc_id, set()).update(tokenize_for_bm25(c.text))
    ranked = sorted(
        ((doc_id, len(query_tokens & tokens)) for doc_id, tokens in document_tokens.items()),
        key=lambda item: (-item[1], item[0]),
    )
    return [doc_id for doc_id, overlap in ranked[:k] if overlap]
