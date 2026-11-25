"""Golden-set evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ragbench.rag import answer_question, grep_baseline
from ragbench.retriever import BM25Retriever

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "eval" / "golden.jsonl"


@dataclass
class EvalRow:
    id: str
    question: str
    gold_doc_ids: list[str]
    expect_abstain: bool = False


@dataclass
class EvalReport:
    n: int
    recall_at_k: float
    citation_hit_rate: float
    abstain_accuracy: float
    grep_recall: float


def load_golden(path: Path | None = None) -> list[EvalRow]:
    p = path or GOLDEN
    rows: list[EvalRow] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rows.append(
            EvalRow(
                id=obj["id"],
                question=obj["question"],
                gold_doc_ids=obj["gold_doc_ids"],
                expect_abstain=bool(obj.get("expect_abstain", False)),
            )
        )
    return rows


def run_eval(k: int = 5, abstain_threshold: float = 1.2) -> EvalReport:
    retriever = BM25Retriever()
    rows = load_golden()
    recall_hits = 0
    citation_hits = 0
    abstain_ok = 0
    grep_hits = 0

    for row in rows:
        ans = answer_question(retriever, row.question, k=k, abstain_threshold=abstain_threshold)
        if row.expect_abstain:
            abstain_ok += int(ans.abstain)
            continue
        retrieved_docs = {h.chunk.doc_id for h in retriever.search(row.question, k=k)}
        if any(g in retrieved_docs for g in row.gold_doc_ids):
            recall_hits += 1
        if ans.citations and ans.citations[0].doc_id in row.gold_doc_ids:
            citation_hits += 1
        grep_docs = grep_baseline(retriever.chunks, row.question)
        if any(g in grep_docs for g in row.gold_doc_ids):
            grep_hits += 1

    n = len(rows)
    n_answerable = sum(1 for r in rows if not r.expect_abstain)
    n_abstain = n - n_answerable
    return EvalReport(
        n=n,
        recall_at_k=recall_hits / n_answerable if n_answerable else 1.0,
        citation_hit_rate=citation_hits / n_answerable if n_answerable else 1.0,
        abstain_accuracy=abstain_ok / n_abstain if n_abstain else 1.0,
        grep_recall=grep_hits / n_answerable if n_answerable else 1.0,
    )
