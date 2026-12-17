"""Golden-set evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ragbench.rag import answer_question, keyword_overlap_baseline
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
    recall_at_k: float | None
    citation_hit_rate: float | None
    abstain_accuracy: float
    keyword_overlap_recall: float | None


def load_golden(path: Path | None = None) -> list[EvalRow]:
    p = path or GOLDEN
    rows: list[EvalRow] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in golden set line {line_number}") from exc
        if not isinstance(obj, dict):
            raise TypeError(f"golden set line {line_number} must contain a JSON object")

        row_id = obj.get("id")
        question = obj.get("question")
        gold_doc_ids = obj.get("gold_doc_ids")
        expect_abstain = obj.get("expect_abstain", False)
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(f"golden set line {line_number} needs a non-empty string id")
        row_id = row_id.strip()
        if row_id in seen_ids:
            raise ValueError(f"duplicate golden set id {row_id!r} on line {line_number}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"golden set line {line_number} needs a non-empty string question")
        if not isinstance(gold_doc_ids, list) or any(
            not isinstance(doc_id, str) or not doc_id.strip() for doc_id in gold_doc_ids
        ):
            raise ValueError(
                f"gold_doc_ids on line {line_number} must be a list of non-empty strings"
            )
        gold_doc_ids = [doc_id.strip() for doc_id in gold_doc_ids]
        if len(gold_doc_ids) != len(set(gold_doc_ids)):
            raise ValueError(f"gold_doc_ids on line {line_number} must not contain duplicates")
        if not isinstance(expect_abstain, bool):
            raise TypeError(f"expect_abstain on line {line_number} must be a boolean")
        if not expect_abstain and not gold_doc_ids:
            raise ValueError(
                f"answerable golden set row {row_id!r} needs at least one gold document"
            )

        seen_ids.add(row_id)
        rows.append(
            EvalRow(
                id=row_id,
                question=question.strip(),
                gold_doc_ids=gold_doc_ids,
                expect_abstain=expect_abstain,
            )
        )
    if not rows:
        raise ValueError("golden set must contain at least one row")
    return rows


def run_eval(k: int = 5, abstain_threshold: float = 1.2) -> EvalReport:
    retriever = BM25Retriever()
    rows = load_golden()
    corpus_doc_ids = {chunk.doc_id for chunk in retriever.chunks}
    for row in rows:
        unknown_doc_ids = sorted(set(row.gold_doc_ids) - corpus_doc_ids)
        if unknown_doc_ids:
            raise ValueError(
                f"golden set row {row.id!r} references unknown corpus document IDs: "
                f"{', '.join(unknown_doc_ids)}"
            )

    recall_scores: list[float] = []
    citation_hits = 0
    abstain_correct = 0
    keyword_overlap_scores: list[float] = []

    for row in rows:
        ans = answer_question(retriever, row.question, k=k, abstain_threshold=abstain_threshold)
        abstain_correct += int(ans.abstain == row.expect_abstain)
        if row.expect_abstain:
            continue
        retrieved_docs = {h.chunk.doc_id for h in retriever.search(row.question, k=k)}
        recall_scores.append(
            sum(gold_id in retrieved_docs for gold_id in row.gold_doc_ids) / len(row.gold_doc_ids)
        )
        if ans.citations and ans.citations[0].doc_id in row.gold_doc_ids:
            citation_hits += 1
        keyword_docs = keyword_overlap_baseline(retriever.chunks, row.question, k=k)
        keyword_overlap_scores.append(
            sum(gold_id in keyword_docs for gold_id in row.gold_doc_ids) / len(row.gold_doc_ids)
        )

    n = len(rows)
    n_answerable = sum(1 for r in rows if not r.expect_abstain)
    return EvalReport(
        n=n,
        recall_at_k=sum(recall_scores) / n_answerable if n_answerable else None,
        citation_hit_rate=citation_hits / n_answerable if n_answerable else None,
        abstain_accuracy=abstain_correct / n if n else 1.0,
        keyword_overlap_recall=(
            sum(keyword_overlap_scores) / n_answerable if n_answerable else None
        ),
    )
