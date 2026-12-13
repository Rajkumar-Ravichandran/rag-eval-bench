# RAG Eval Bench — Implementation Plan

> Opus reviews scope; Composer 2.5 implements; Composer runs `ds-breadth-portfolio/docs/CODE_REVIEW.md`.

**Goal:** Fixed corpus + BM25 retrieval + extractive answers with **citation doc ids**; golden eval for recall@k, citation accuracy, and abstain behavior.

**Architecture:** Package `ragbench` loads `data/corpus/*.md` into chunks, indexes with BM25, answers via top chunk. `eval/golden.jsonl` drives `ragbench eval`. Optional compare to a top-k keyword-overlap baseline.

**Tech Stack:** Python 3.11+, rank-bm25, pydantic, pyyaml, pytest, ruff.

## Global Constraints

- No LLM API required for wave 1 (extractive RAG only).
- Every answer includes `citations: [{doc_id, chunk_id}]` or `abstain: true`.
- `make check` = ruff + pytest + eval must hit thresholds.

---

## Task 1 — Corpus + chunker

- [x] Fictional Acme product docs (8–10 files)
- [x] Chunk by paragraph with stable `chunk_id`

## Task 2 — Retriever + RAG

- [x] BM25 index, top-k
- [x] Abstain when best score &lt; threshold

## Task 3 — Eval harness

- [x] golden.jsonl: question, gold_doc_ids, expect_abstain
- [x] Metrics: recall@k, citation_hit, abstain accuracy
- [x] CLI `ragbench eval` and `ragbench ask`

## Task 4 — Docs

- [x] README, CASE_STUDY with BM25 and keyword-overlap evaluation results
- [ ] Wave 1.1: LLM backend behind same eval interface
