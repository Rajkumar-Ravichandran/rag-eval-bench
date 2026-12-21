"""Golden-set evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ragbench.corpus import TRUST_TIER_RANK, TRUST_TIERS
from ragbench.rag import answer_question, keyword_overlap_baseline
from ragbench.retriever import BM25Retriever, Retriever

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "eval" / "golden.jsonl"


@dataclass
class EvalRow:
    id: str
    question: str
    gold_doc_ids: list[str]
    expect_abstain: bool = False
    min_trust_tier: str | None = None


@dataclass
class EvalCase:
    id: str
    expected_abstain: bool
    abstained: bool
    abstain_correct: bool
    gold_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    citation_doc_id: str | None
    recall_at_k: float | None
    citation_hit: bool | None
    keyword_overlap_recall: float | None
    min_trust_tier: str | None = None
    raw_recall_at_k: float | None = None
    raw_retrieved_chunk_ids: list[str] = field(default_factory=list)
    rejected_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    n: int
    recall_at_k: float | None
    citation_hit_rate: float | None
    abstain_accuracy: float
    keyword_overlap_recall: float | None
    cases: list[EvalCase] = field(default_factory=list)
    retriever: str = "BM25Retriever"
    k: int = 5
    abstain_threshold: float = 1.2
    retriever_score_direction: str | None = None
    retriever_score_transform: str | None = None
    min_trust_tier: str | None = None
    raw_recall_at_k: float | None = None
    trust_filter_rejection_rate: float | None = None
    trust_filter_rejected_hits: int = 0
    trust_filter_enabled: bool = False
    trust_filter_tiers: list[str] = field(default_factory=list)
    trust_filtered_case_count: int = 0


class _DuplicateJSONKeyError(ValueError):
    pass


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONKeyError(f"duplicate key {key!r}")
        result[key] = value
    return result


def load_golden(path: Path | None = None) -> list[EvalRow]:
    p = path or GOLDEN
    rows: list[EvalRow] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line, object_pairs_hook=_reject_duplicate_json_keys)
        except _DuplicateJSONKeyError as exc:
            raise ValueError(f"invalid JSON in golden set line {line_number}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in golden set line {line_number}") from exc
        if not isinstance(obj, dict):
            raise TypeError(f"golden set line {line_number} must contain a JSON object")

        row_id = obj.get("id")
        question = obj.get("question")
        gold_doc_ids = obj.get("gold_doc_ids")
        expect_abstain = obj.get("expect_abstain", False)
        min_trust_tier = obj.get("min_trust_tier")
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
        if len(gold_doc_ids) != len(set(gold_doc_ids)):
            raise ValueError(f"gold_doc_ids on line {line_number} must not contain duplicates")
        if not isinstance(expect_abstain, bool):
            raise TypeError(f"expect_abstain on line {line_number} must be a boolean")
        if min_trust_tier is not None and min_trust_tier not in TRUST_TIERS:
            raise ValueError(
                f"min_trust_tier on line {line_number} must be one of {', '.join(TRUST_TIERS)}"
            )
        if not expect_abstain and not gold_doc_ids:
            raise ValueError(
                f"answerable golden set row {row_id!r} needs at least one gold document"
            )

        seen_ids.add(row_id)
        rows.append(
            EvalRow(
                id=row_id,
                question=question,
                gold_doc_ids=gold_doc_ids,
                expect_abstain=expect_abstain,
                min_trust_tier=min_trust_tier,
            )
        )
    if not rows:
        raise ValueError("golden set must contain at least one row")
    return rows


def run_eval(
    k: int = 5,
    abstain_threshold: float = 1.2,
    *,
    retriever: Retriever | None = None,
    golden_path: Path | None = None,
    min_trust_tier: str | None = None,
) -> EvalReport:
    if min_trust_tier is not None and min_trust_tier not in TRUST_TIERS:
        raise ValueError(f"min_trust_tier must be one of {', '.join(TRUST_TIERS)}")
    retriever = BM25Retriever() if retriever is None else retriever
    rows = load_golden() if golden_path is None else load_golden(golden_path)
    corpus_doc_ids = {chunk.doc_id for chunk in retriever.chunks}
    for row in rows:
        unknown_doc_ids = sorted(set(row.gold_doc_ids) - corpus_doc_ids)
        if unknown_doc_ids:
            raise ValueError(
                f"golden set row {row.id!r} references unknown corpus document IDs: "
                f"{', '.join(unknown_doc_ids)}"
            )

    recall_scores: list[float] = []
    raw_recall_scores: list[float] = []
    citation_hits = 0
    abstain_correct = 0
    keyword_overlap_scores: list[float] = []
    cases: list[EvalCase] = []
    trust_filter_rejected_hits = 0
    trust_filter_input_hits = 0
    trust_filter_enabled = min_trust_tier is not None or any(
        row.min_trust_tier is not None for row in rows
    )

    for row in rows:
        raw_hits = retriever.search(row.question, k=k)
        required_tier = min_trust_tier if min_trust_tier is not None else row.min_trust_tier
        if required_tier is None:
            hits = raw_hits
            rejected_hits = []
        else:
            required_rank = TRUST_TIER_RANK[required_tier]
            hits = [
                hit
                for hit in raw_hits
                if hit.chunk.trust_tier is not None
                and TRUST_TIER_RANK[hit.chunk.trust_tier] >= required_rank
            ]
            rejected_hits = [hit for hit in raw_hits if hit not in hits]
            trust_filter_input_hits += len(raw_hits)
            trust_filter_rejected_hits += len(rejected_hits)
        ans = answer_question(
            retriever,
            row.question,
            k=k,
            abstain_threshold=abstain_threshold,
            hits=hits,
        )
        retrieved_docs = {hit.chunk.doc_id for hit in hits}
        raw_retrieved_docs = {hit.chunk.doc_id for hit in raw_hits}
        abstain_is_correct = ans.abstain == row.expect_abstain
        abstain_correct += int(abstain_is_correct)
        citation_doc_id = ans.citations[0].doc_id if ans.citations else None
        recall = None
        raw_recall = None
        citation_hit = None
        keyword_recall = None
        if not row.expect_abstain:
            recall = sum(gold_id in retrieved_docs for gold_id in row.gold_doc_ids) / len(
                row.gold_doc_ids
            )
            raw_recall = sum(gold_id in raw_retrieved_docs for gold_id in row.gold_doc_ids) / len(
                row.gold_doc_ids
            )
            citation_hit = citation_doc_id in row.gold_doc_ids
            citation_hits += int(citation_hit)
            keyword_docs = keyword_overlap_baseline(retriever.chunks, row.question, k=k)
            keyword_recall = sum(gold_id in keyword_docs for gold_id in row.gold_doc_ids) / len(
                row.gold_doc_ids
            )
            recall_scores.append(recall)
            raw_recall_scores.append(raw_recall)
            keyword_overlap_scores.append(keyword_recall)
        cases.append(
            EvalCase(
                id=row.id,
                expected_abstain=row.expect_abstain,
                abstained=ans.abstain,
                abstain_correct=abstain_is_correct,
                gold_doc_ids=row.gold_doc_ids,
                retrieved_doc_ids=sorted(retrieved_docs),
                citation_doc_id=citation_doc_id,
                recall_at_k=recall,
                citation_hit=citation_hit,
                keyword_overlap_recall=keyword_recall,
                min_trust_tier=required_tier,
                raw_recall_at_k=raw_recall,
                raw_retrieved_chunk_ids=[
                    getattr(hit.chunk, "chunk_id", hit.chunk.doc_id) for hit in raw_hits
                ],
                rejected_chunk_ids=[
                    getattr(hit.chunk, "chunk_id", hit.chunk.doc_id) for hit in rejected_hits
                ],
            )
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
        cases=cases,
        retriever=f"{type(retriever).__module__}.{type(retriever).__qualname__}",
        k=k,
        abstain_threshold=abstain_threshold,
        retriever_score_direction=getattr(retriever, "score_direction", None),
        retriever_score_transform=getattr(retriever, "score_transform", None),
        min_trust_tier=min_trust_tier,
        raw_recall_at_k=sum(raw_recall_scores) / n_answerable if n_answerable else None,
        trust_filter_rejection_rate=(
            trust_filter_rejected_hits / trust_filter_input_hits
            if trust_filter_enabled and trust_filter_input_hits
            else None
        ),
        trust_filter_rejected_hits=trust_filter_rejected_hits,
        trust_filter_enabled=trust_filter_enabled,
        trust_filter_tiers=sorted(
            {
                min_trust_tier if min_trust_tier is not None else row.min_trust_tier
                for row in rows
                if min_trust_tier is not None or row.min_trust_tier is not None
            },
            key=TRUST_TIER_RANK.__getitem__,
        ),
        trust_filtered_case_count=sum(
            1 for row in rows if min_trust_tier is not None or row.min_trust_tier is not None
        ),
    )
