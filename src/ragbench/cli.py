"""CLI."""

from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path

from ragbench.corpus import TRUST_TIERS
from ragbench.eval_runner import run_eval
from ragbench.rag import answer_question
from ragbench.retriever import BM25Retriever, Retriever


def _load_retriever(spec: str | None) -> Retriever | None:
    if spec is None:
        return None
    module_name, separator, factory_name = spec.partition(":")
    if not separator or not module_name or not factory_name:
        raise ValueError("--retriever must use the form module:factory")
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name, None)
    if not callable(factory):
        raise TypeError(f"retriever factory is not callable: {spec}")
    retriever = factory()
    if not isinstance(retriever, Retriever):
        raise TypeError("retriever factory must return an object with chunks and search()")
    return retriever


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _probability(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite number between 0 and 1") from exc
    if not math.isfinite(parsed) or not 0 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be a finite number between 0 and 1")
    return parsed


def _finite_number(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite number") from exc
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be a finite number")
    return parsed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAG eval bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="Answer one question")
    ask.add_argument("question")

    ev = sub.add_parser("eval", help="Run golden eval")
    ev.add_argument("--k", type=_positive_int, default=5)
    ev.add_argument("--fail-below", type=_probability, default=0.75, help="Min citation_hit_rate")
    ev.add_argument(
        "--abstain-threshold",
        type=_finite_number,
        default=1.2,
        help="minimum retrieval score for an answer (calibrate per retriever)",
    )
    ev.add_argument("--golden", type=Path, help="golden JSONL file (default: bundled set)")
    ev.add_argument(
        "--min-trust-tier",
        choices=TRUST_TIERS,
        help="exclude retrieved chunks below this trust tier, including ungraded chunks",
    )
    ev.add_argument(
        "--retriever",
        help="local factory as module:callable; default: built-in BM25",
    )

    args = parser.parse_args(argv)
    if args.cmd == "ask":
        retriever = BM25Retriever()
        ans = answer_question(retriever, args.question)
        print(json.dumps(ans.__dict__, default=lambda o: o.__dict__, indent=2))
        return

    retriever = _load_retriever(args.retriever)
    try:
        report = run_eval(
            k=args.k,
            abstain_threshold=args.abstain_threshold,
            retriever=retriever,
            golden_path=args.golden,
            min_trust_tier=args.min_trust_tier,
        )
    finally:
        close = getattr(retriever, "close", None)
        if callable(close):
            close()
    print(
        json.dumps(
            {
                "n": report.n,
                "retriever": report.retriever,
                "retriever_score_direction": report.retriever_score_direction,
                "retriever_score_transform": report.retriever_score_transform,
                "k": report.k,
                "abstain_threshold": report.abstain_threshold,
                "min_trust_tier": report.min_trust_tier,
                "raw_recall_at_k": round(report.raw_recall_at_k, 4)
                if report.raw_recall_at_k is not None
                else None,
                "trust_filter_rejection_rate": round(report.trust_filter_rejection_rate, 4)
                if report.trust_filter_rejection_rate is not None
                else None,
                "trust_filter_rejected_hits": report.trust_filter_rejected_hits,
                "trust_filter_enabled": report.trust_filter_enabled,
                "trust_filter_tiers": report.trust_filter_tiers,
                "trust_filtered_case_count": report.trust_filtered_case_count,
                "recall_at_k": round(report.recall_at_k, 4)
                if report.recall_at_k is not None
                else None,
                "citation_hit_rate": round(report.citation_hit_rate, 4)
                if report.citation_hit_rate is not None
                else None,
                "abstain_accuracy": round(report.abstain_accuracy, 4),
                "keyword_overlap_recall": round(report.keyword_overlap_recall, 4)
                if report.keyword_overlap_recall is not None
                else None,
                "cases": [
                    {
                        **case.__dict__,
                        "recall_at_k": round(case.recall_at_k, 4)
                        if case.recall_at_k is not None
                        else None,
                        "keyword_overlap_recall": round(case.keyword_overlap_recall, 4)
                        if case.keyword_overlap_recall is not None
                        else None,
                    }
                    for case in report.cases
                ],
            },
            indent=2,
        )
    )
    if report.citation_hit_rate is None:
        raise SystemExit("citation_hit_rate is undefined: golden set has no answerable questions")
    if report.citation_hit_rate < args.fail_below:
        raise SystemExit(f"citation_hit_rate {report.citation_hit_rate} < {args.fail_below}")


if __name__ == "__main__":
    main()
