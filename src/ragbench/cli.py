"""CLI."""

from __future__ import annotations

import argparse
import json
import math

from ragbench.eval_runner import run_eval
from ragbench.rag import answer_question
from ragbench.retriever import BM25Retriever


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RAG eval bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="Answer one question")
    ask.add_argument("question")

    ev = sub.add_parser("eval", help="Run golden eval")
    ev.add_argument("--k", type=_positive_int, default=5)
    ev.add_argument("--fail-below", type=_probability, default=0.75, help="Min citation_hit_rate")

    args = parser.parse_args(argv)
    if args.cmd == "ask":
        retriever = BM25Retriever()
        ans = answer_question(retriever, args.question)
        print(json.dumps(ans.__dict__, default=lambda o: o.__dict__, indent=2))
        return

    report = run_eval(k=args.k)
    print(
        json.dumps(
            {
                "n": report.n,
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
