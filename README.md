# rag-eval-bench

Fixed corpus **RAG** with **BM25**, extractive answers, citation doc ids, and a golden eval harness.

Requires Python 3.13 or newer. The current test environment uses Python 3.15.3.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check
make demo
```

## Decision enabled

You ship RAG only when **recall@k**, **citation hit rate**, and **abstain** behavior are measured on gold questions. The evaluation report includes per-question retrieval, citation, and abstention results so you can locate each failure. Recall averages the fraction of each answerable question's gold documents retrieved in the top *k*.

## Failure mode

Synonym drift hurts BM25. Eval will fail if corpus and gold set diverge.

## Critic

**Skeptic:** “BM25 is not RAG in 2026.”  
**Response:** Wave 1 tests **eval discipline and citations** without an LLM bill. Swap retriever; keep `eval/golden.jsonl`.

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).

## Related repos

- **[agent-evals-lab](https://github.com/Rajkumar-Ravichandran/agent-evals-lab)** — full twelve-stage agent eval curriculum (this repo = **Stage 1 RAG**).
- **[TraceBench](https://github.com/Rajkumar-Ravichandran/TraceBench)** — OTLP trace regression gates (**stages 2 & 6**).

Hub: [PORTFOLIO.md](https://github.com/Rajkumar-Ravichandran/agent-evals-lab/blob/main/PORTFOLIO.md).

MIT License.
